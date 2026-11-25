"""PaperTrail 论文工具的 MCP 服务（stdio 传输）。

把 tools.py 里的 5 个只读工具原样暴露给支持 MCP 的 Agent（当前用于 CodeBuddy Code CLI），
让 CLI 背后的模型在与小埋相同的工具环境里行动，用来采集教师轨迹。

MCP 的分工：
- 服务端（本文件）只做两件事：回答 tools/list（有哪些工具、参数 schema 是什么），
  执行 tools/call（按工具名和参数调用，返回文本结果）。
- 客户端（CodeBuddy CLI）负责启动本进程、把工具 schema 交给模型，
  模型发出工具调用时转发 tools/call，再把结果交回模型。

stdio 传输下，stdin/stdout 专门承载 JSON-RPC 消息。服务端不能向 stdout 打印任何内容，
诊断信息写到 stderr 或日志文件。

通常由 CLI 按 --mcp-config 自动拉起，不需要手动运行。生成给 CLI 用的配置：

    agent/.venv/bin/python -m paper_trail.codebuddy.mcp_server \
      --print-config --log /tmp/cb_probe/mcp_tools.jsonl > /tmp/cb_probe/mcp.json

相对路径都按仓库根目录解析，与执行目录无关。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from ..cache import ResponseCache
from ..tools import PaperTools

ROOT = Path(__file__).resolve().parents[3]
SERVER_NAME = "papers"
# CLI 里的工具全名是 mcp__<服务名>__<工具名>；转换轨迹时要去掉这个前缀。
CLI_TOOL_PREFIX = f"mcp__{SERVER_NAME}__"
# 与 runtime.PaperSession 的注册顺序一致，模型看到的工具顺序也保持不变。
TOOL_NAMES = (
    "search_papers",
    "daily_papers",
    "paper_metadata",
    "read_paper",
    "linked_resources",
)
SECRET_ENV = (
    "DEEPSEEK_API_KEY",
    "LLM_API_KEY",
    "HF_TOKEN",
    "CODEBUDDY_API_KEY",
    "CODEBUDDY_AUTH_TOKEN",
)
# Tokens that may appear in CLI stderr or error text even when no env var holds them.
SECRET_PATTERNS = (
    re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)(\"(?:authorization|api[_-]?key|access[_-]?token|auth[_-]?token)\"\s*:\s*\")[^\"]{8,}"),
)
DEFAULT_CONFIG = ROOT / "configs" / "paper_trail" / "agent.toml"
DEFAULT_CACHE = ROOT / "data" / "paper_trail" / "cache"


def repo_path(path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def tool_schemas(tools: PaperTools) -> list[dict]:
    """Return the OpenAI function schemas that the AgentScope 小埋 sends to its model.

    AgentScope derives them from the signatures and docstrings in tools.py. Reusing
    that path keeps names, descriptions and parameters identical across the original
    agent, this MCP server and the converted SFT samples.
    """
    from agentscope.tool import Toolkit

    toolkit = Toolkit()
    for name in TOOL_NAMES:
        toolkit.register_tool_function(getattr(tools, name))
    by_name = {item["function"]["name"]: item for item in toolkit.get_json_schemas()}
    return [by_name[name] for name in TOOL_NAMES]


def redact(text: str) -> str:
    for variable in SECRET_ENV:
        secret = os.getenv(variable)
        if secret and len(secret) >= 8:
            text = text.replace(secret, "[REDACTED]")
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(r"\1[REDACTED]", text)
    return text


def tool_text(result) -> str:
    """Flatten an AgentScope ToolResponse into the text the model receives."""
    blocks = getattr(result, "content", None) or []
    return "".join(
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    )


def result_ok(text: str) -> bool | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data.get("ok") if isinstance(data, dict) else None


class ToolCallLog:
    """Append one JSON line per tool call, for cross-checking the CLI transcript."""

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self.count = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def next_seq(self) -> int:
        self.count += 1
        return self.count

    def write(self, record: dict) -> None:
        if self.path is None:
            return
        line = redact(json.dumps(record, ensure_ascii=False))
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def build_server(tools: PaperTools, log: ToolCallLog | None = None) -> Server:
    """Expose PaperTools through the two MCP requests: tools/list and tools/call."""
    log = log or ToolCallLog(None)
    server = Server(SERVER_NAME)
    listed = [
        types.Tool(
            name=schema["function"]["name"],
            description=schema["function"]["description"],
            inputSchema=schema["function"]["parameters"],
            # 只读且访问外部网站。CLI 只让 readOnlyHint=True 的工具在同一轮并发执行，
            # 对应原小埋的 parallel_tool_calls=True。
            annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=True),
        )
        for schema in tool_schemas(tools)
    ]

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return listed

    # validate_input=False：参数检查交给 tools.py 自己做，越界或格式错误时
    # 返回与原小埋相同的 {"ok": false, ...} 文本，而不是 MCP 层的校验报错。
    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        if name not in TOOL_NAMES:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"Error: unknown tool {name!r}")],
                isError=True,
            )
        seq = log.next_seq()
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        error = None
        try:
            text = tool_text(await getattr(tools, name)(**arguments))
        except Exception as exc:  # noqa: BLE001 - mirror AgentScope's tool error text
            # 与 AgentScope Toolkit 一致：异常以普通文本 "Error: ..." 交回模型。
            error = f"{type(exc).__name__}: {exc}"
            text = f"Error: {exc}"
        log.write(
            {
                "seq": seq,
                "server_pid": os.getpid(),
                "started_at": started_at,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "tool": name,
                "arguments": arguments,
                "ok": result_ok(text),
                "error": error,
                "output": text,
            }
        )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)], isError=False
        )

    return server


def cache_ttls(config_path: Path) -> tuple[int, int]:
    """Read only the cache TTLs from the teacher config; no API key is needed here."""
    config = tomllib.loads(repo_path(config_path).read_text())
    return int(config.get("cache_feed_ttl", 900)), int(config.get("cache_paper_ttl", 86400))


async def serve(
    log_path: Path | None = None,
    config_path: Path = DEFAULT_CONFIG,
    cache_dir: Path = DEFAULT_CACHE,
) -> None:
    load_dotenv(ROOT / "configs" / "paper_trail" / ".env", override=False)
    token = os.getenv("HF_TOKEN", "")
    feed_ttl, paper_ttl = cache_ttls(config_path)
    headers = {"Authorization": "Bearer " + token} if token else {}
    async with httpx.AsyncClient(timeout=30, headers=headers) as client:
        tools = PaperTools(
            client, ResponseCache(repo_path(cache_dir)), token, feed_ttl, paper_ttl
        )
        server = build_server(tools, ToolCallLog(repo_path(log_path) if log_path else None))
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream, write_stream, server.create_initialization_options()
            )


def mcp_config(
    log_path: Path | None = None,
    *,
    config_path: Path | None = None,
    cache_dir: Path | None = None,
    python: str | None = None,
) -> dict:
    """Build the --mcp-config JSON that lets CodeBuddy CLI spawn this server.

    The CLI starts the server from its own working directory, so every path is
    made absolute here and the module is launched with this environment's Python.
    """
    args = ["-m", "paper_trail.codebuddy.mcp_server"]
    for flag, value in (("--log", log_path), ("--config", config_path), ("--cache-dir", cache_dir)):
        if value is not None:
            args += [flag, str(repo_path(value))]
    return {
        "mcpServers": {
            SERVER_NAME: {
                "type": "stdio",
                "command": python or sys.executable,
                "args": args,
                # 5 个工具直接放进模型上下文，不走 ToolSearch 延迟加载。
                "defer_loading": False,
            }
        }
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PaperTrail 论文工具 MCP 服务（stdio）")
    parser.add_argument("--log", type=Path, default=None, help="追加写入工具调用记录的 JSONL 路径")
    parser.add_argument("--config", type=Path, default=None, help="读取缓存 TTL 的配置，默认 agent.toml")
    parser.add_argument("--cache-dir", type=Path, default=None, help="HF 响应缓存目录，默认 data/paper_trail/cache")
    parser.add_argument("--print-config", action="store_true", help="只打印 CLI 用的 MCP 配置后退出")
    args = parser.parse_args(argv)
    if args.print_config:
        config = mcp_config(args.log, config_path=args.config, cache_dir=args.cache_dir)
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0
    asyncio.run(
        serve(
            args.log,
            args.config or DEFAULT_CONFIG,
            args.cache_dir or DEFAULT_CACHE,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
