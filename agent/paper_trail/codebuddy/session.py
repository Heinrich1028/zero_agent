"""Drive 小埋 on CodeBuddy Code CLI: one `codebuddy -p` invocation per user turn.

Turn 1 starts a CLI session; later turns pass ``--resume <cli session id>`` so the
model sees the whole conversation. Each invocation gets:

- ``--system-prompt-file``: 小埋's prompt replaces the CLI's default prompt
- ``--tools ""`` + ``--mcp-config`` + ``--strict-mcp-config``: only the 5 paper tools
- ``--model`` + ``--settings``: teacher model and reasoning effort pinned per run

The CLI runs in a throw-away directory outside the repository; inside the repo it
would load AGENTS.md as project memory. Session files follow the AgentScope
collector layout (manifest / trajectory / llm_calls / conversation /
dialogue_chain), and every raw CLI output is kept under ``raw/`` so conversion can
be redone without new model calls (see rebuild_from_raw).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from ..dialogue import MAX_CHAIN_TURNS, build_dialogue_chain
from ..runtime import (
    ROOT,
    conversation_title,
    conversation_view,
    data_root,
    system_prompt,
)
from ..tools import PaperTools
from .convert import (
    TranscriptBuilder,
    cli_result,
    content_text,
    parse_cli_output,
    usage_view,
)
from .mcp_server import SERVER_NAME, mcp_config, redact, tool_schemas

CONFIG_PATH = ROOT / "configs" / "paper_trail" / "agent_codebuddy.toml"
WORKDIR_PREFIX = "paper_trail_cb_"
CLI_PROJECTS = Path.home() / ".codebuddy" / "projects"
CLI_ENV = {
    # Without these the CLI injects its long-term memory guide into user messages,
    # may hide MCP tools behind ToolSearch, and may move work to background tasks.
    "CODEBUDDY_DISABLE_AUTO_MEMORY": "1",
    "CODEBUDDY_DEFER_TOOL_LOADING": "0",
    "CODEBUDDY_CODE_DISABLE_BACKGROUND_TASKS": "1",
}
DEFAULTS = {
    "cli": "codebuddy",
    "model": "deepseek-v4.1-flash",
    "reasoning_effort": "high",
    "user_model": "deepseek-v4.1-flash",
    "user_reasoning_effort": "low",
    "turn_timeout": 900,
    "user_timeout": 180,
    "max_turns": 0,
    "tool_result_threshold_kb": 1024,
    "keep_cli_projects": False,
    "cache_feed_ttl": 900,
    "cache_paper_ttl": 86400,
}
QUOTA_HINTS = ("积分", "额度", "余额", "quota", "insufficient", "credit")
LOGIN_HINTS = ("Authentication required", "/login")


def codebuddy_root() -> Path:
    """Virtual-user sessions collected on CodeBuddy CLI, kept apart from constructed/."""
    return data_root() / "constructed_codebuddy"


def load_codebuddy_settings(path: Path | str | None = None) -> dict:
    load_dotenv(ROOT / "configs" / "paper_trail" / ".env", override=False)
    path = Path(path) if path else CONFIG_PATH
    path = path if path.is_absolute() else ROOT / path
    if not path.is_file():
        raise ValueError(f"找不到 CodeBuddy 采集配置：{path}")
    config = {**DEFAULTS, **tomllib.loads(path.read_text())}
    config["config_path"] = str(path)
    return config


def cli_settings(model: str, effort: str) -> str:
    # The user's global settings may route "reasoning"/"lite" variants to another
    # model; pin every variant to the chosen model.
    return json.dumps(
        {
            "model": model,
            "reasoningEffort": effort,
            "variantModels": {"reasoning": model, "lite": model},
        },
        ensure_ascii=False,
    )


def cli_env(config: dict) -> dict:
    env = os.environ.copy()
    env.update(CLI_ENV)
    env["CODEBUDDY_TOOL_RESULT_THRESHOLD_KB"] = str(config["tool_result_threshold_kb"])
    return env


def teacher_command(
    config: dict, *, prompt_file: Path, mcp_file: Path, resume: str | None = None
) -> list[str]:
    command = [
        config["cli"],
        "-p",
        "--output-format",
        "json",
        "--model",
        config["model"],
        "--settings",
        cli_settings(config["model"], config["reasoning_effort"]),
        "--system-prompt-file",
        str(prompt_file),
        "--tools",
        "",
        "--mcp-config",
        str(mcp_file),
        "--strict-mcp-config",
        "--allowedTools",
        f"mcp__{SERVER_NAME}",
    ]
    if int(config.get("max_turns") or 0) > 0:
        command += ["--max-turns", str(config["max_turns"])]
    if resume:
        command += ["--resume", resume]
    return command


def user_command(config: dict, *, prompt_file: Path) -> list[str]:
    return [
        config["cli"],
        "-p",
        "--output-format",
        "json",
        "--model",
        config["user_model"],
        "--settings",
        cli_settings(config["user_model"], config["user_reasoning_effort"]),
        "--system-prompt-file",
        str(prompt_file),
        "--tools",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
    ]


@dataclass
class CliRun:
    returncode: int | None
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False


KILL_GRACE_SECONDS = 10


def kill_process_group(process) -> None:
    """Kill the CLI and everything it started (MCP server, helpers).

    The CLI runs as the leader of its own process group, so the group id equals its
    pid; killing the group also reaches children that outlive the CLI itself.
    """
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        if process.returncode is None:
            process.kill()


async def _feed_and_wait(process, stdin_text: str) -> int:
    if process.stdin is not None:
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            process.stdin.write(stdin_text.encode("utf-8"))
            await process.stdin.drain()
        process.stdin.close()
    return await process.wait()


async def _wait_after_kill(process) -> None:
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), KILL_GRACE_SECONDS)


async def run_cli(
    command: list[str], *, stdin_text: str, cwd: Path, env: dict, timeout: float
) -> CliRun:
    """Run one `codebuddy -p` invocation; the prompt goes through stdin.

    stdout/stderr go to temporary files, not pipes. On macOS Node writes to a pipe
    asynchronously, and the CLI's process.exit() drops whatever the pipe has not
    taken yet: a turn's JSON was cut at exactly 64 KiB (one pipe buffer) once the
    --resume output grew to hundreds of KB. Writes to a file are synchronous.
    """
    started = time.monotonic()
    timed_out = False
    with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=out_file,
            stderr=err_file,
            cwd=str(cwd),
            env=env,
            start_new_session=True,
        )
        try:
            await asyncio.wait_for(_feed_and_wait(process, stdin_text), timeout)
        except asyncio.TimeoutError:
            timed_out = True
            kill_process_group(process)
            await _wait_after_kill(process)
        except asyncio.CancelledError:
            kill_process_group(process)
            await _wait_after_kill(process)
            raise
        finally:
            # Reap stragglers even after a normal exit (the group outlives its leader).
            kill_process_group(process)
        out_file.seek(0)
        err_file.seek(0)
        out, err = out_file.read(), err_file.read()
    return CliRun(
        returncode=process.returncode,
        stdout=out.decode("utf-8", "replace"),
        stderr=err.decode("utf-8", "replace"),
        elapsed_seconds=round(time.monotonic() - started, 2),
        timed_out=timed_out,
    )


class CodeBuddyError(RuntimeError):
    pass


def assistant_texts(items: list[dict]) -> str:
    return "\n".join(
        content_text(item.get("content"))
        for item in items
        if item.get("type") == "message" and item.get("role") == "assistant"
    )


def parse_run(run: CliRun) -> tuple[list[dict], str | None]:
    """Parse the CLI's JSON output; on failure return no items and the reason."""
    if not run.stdout.strip():
        return [], None
    try:
        return parse_cli_output(run.stdout), None
    except ValueError as exc:
        size = len(run.stdout.encode("utf-8"))
        return [], f"CodeBuddy CLI 输出不完整，无法解析为 JSON（{size} 字节，退出码 {run.returncode}）：{exc}"


def check_run(
    run: CliRun, items: list[dict], timeout: float, parse_error: str | None = None
) -> dict:
    """Return the CLI `result` item or raise a readable error."""
    if run.timed_out:
        raise CodeBuddyError(f"CodeBuddy CLI 超时（{timeout}s）。")
    result = cli_result(items)
    detail = " ".join(
        part
        for part in (
            assistant_texts(items),
            str((result or {}).get("result") or ""),
            run.stderr[-800:],
        )
        if part
    ).strip()
    if any(hint in detail for hint in LOGIN_HINTS):
        raise CodeBuddyError("CodeBuddy CLI 未登录：请先在终端运行 codebuddy 并完成登录。")
    if result is None:
        if parse_error:
            raise CodeBuddyError(parse_error)
        if not run.stdout.strip():
            raise CodeBuddyError(
                f"CodeBuddy CLI 没有输出（退出码 {run.returncode}）：{detail[:400]}"
            )
        raise CodeBuddyError(
            f"CodeBuddy CLI 没有返回 result（退出码 {run.returncode}）：{detail[:400]}"
        )
    if result.get("is_error"):
        message = detail[:400] or str(result.get("subtype"))
        if any(hint in message.lower() for hint in QUOTA_HINTS):
            # collect.py stops the batch on quota errors.
            message = "quota exhausted: " + message
        raise CodeBuddyError(f"CodeBuddy CLI 执行失败（{result.get('subtype')}）：{message}")
    return result


def check_session_id(result: dict, expected: str | None) -> str:
    """Return the CLI session id; a missing or changed id means the model lost context."""
    session_id = result.get("session_id")
    if not session_id:
        raise CodeBuddyError("CodeBuddy CLI 没有返回 session_id，无法续接对话。")
    if expected and session_id != expected:
        raise CodeBuddyError(
            f"续聊失败：CLI 返回了新会话 {session_id}，与 {expected} 不一致，模型看不到前文。"
        )
    return session_id


def accept_turn(run: CliRun, timeout: float, expected_session: str | None) -> tuple[list[dict], str]:
    """Parse one CLI run and apply every check a turn must pass before it is recorded."""
    items, parse_error = parse_run(run)
    result = check_run(run, items, timeout, parse_error)
    return items, check_session_id(result, expected_session)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(redact(json.dumps(record, ensure_ascii=False)) + "\n")


def write_json(directory: Path, name: str, value) -> None:
    text = redact(json.dumps(value, ensure_ascii=False, indent=2))
    temporary = directory / (name + ".tmp")
    temporary.write_text(text)
    temporary.replace(directory / name)


def cli_version(config: dict) -> str | None:
    try:
        result = subprocess.run(
            [config["cli"], "--version"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def code_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def sum_usage(entries: list[dict]) -> dict:
    known = [e for e in entries if e.get("total_tokens") is not None]
    usage = {
        key: sum(e[key] or 0 for e in known) if known else None
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    usage["credit"] = round(sum(e.get("credit") or 0 for e in entries), 4)
    return usage


class CodeBuddySession:
    """Same surface as runtime.PaperSession for collect.py: chat / stream_chat / close."""

    def __init__(self, config: dict, session_id: str | None = None, directory: Path | None = None):
        self.id = session_id or uuid4().hex
        self.config = config
        self.directory = Path(directory) if directory else codebuddy_root() / self.id
        self.raw_dir = self.directory / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.workdir = Path(tempfile.mkdtemp(prefix=WORKDIR_PREFIX))
        self.today = datetime.now(timezone.utc).date().isoformat()
        self.prompt = system_prompt(self.today)
        self.prompt_file = self.workdir / "system_prompt.txt"
        self.prompt_file.write_text(self.prompt)
        self.mcp_file = self.workdir / "mcp.json"
        self.mcp_file.write_text(
            json.dumps(
                mcp_config(self.raw_dir / "mcp_tools.jsonl", config_path=config.get("config_path")),
                ensure_ascii=False,
                indent=2,
            )
        )
        self.builder = TranscriptBuilder(
            self.prompt, tool_schemas(PaperTools(None)), expected_model=config["model"]
        )
        self.cli_session_id: str | None = None
        self.status = {"state": "idle", "stage": "等待输入"}
        self.turn_usage = None
        self.session_usage = None
        self.persona = None
        self.moves: list = []
        try:
            storage_dir = str(self.directory.relative_to(ROOT))
        except ValueError:
            storage_dir = str(self.directory)
        self.manifest = {
            "session_id": self.id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "code_commit": code_commit(),
            "backend": "codebuddy-cli",
            "teacher_model": config["model"],
            "cli_version": config.get("cli_version"),
            "system_prompt_date": self.today,
            "config": config,
            "status": "created",
            "trace": "trajectory.json",
            "conversation": "conversation.json",
            "llm_calls": "llm_calls.json",
            "dialogue_chain": "dialogue_chain.json",
            "raw": {
                "teacher_calls": "raw/teacher_calls.jsonl",
                "virtual_user_calls": "raw/virtual_user_calls.jsonl",
                "mcp_tools": "raw/mcp_tools.jsonl",
            },
            "storage_kind": "constructed_codebuddy",
            "storage_dir": storage_dir,
            "cli_session_id": None,
            "model_mismatch_steps": 0,
            "missing_tool_results": 0,
            "training": None,
            "dataset": None,
            "evaluation": None,
        }
        self.save_json("manifest.json", self.manifest)

    def save_json(self, name: str, value) -> None:
        write_json(self.directory, name, value)

    def attach_persona(self, persona: dict | None, moves: list | None = None):
        self.persona = persona
        self.moves = list(moves or (persona or {}).get("jump_plan") or [])
        if persona is not None:
            self.manifest["persona"] = persona
            self.manifest["moves"] = self.moves
            self.manifest["collection"] = "virtual_user"
            self.save_json("manifest.json", self.manifest)
            self.save_json("persona.json", persona)

    def virtual_user(self, persona: dict):
        from .virtual_user import CodeBuddyVirtualUser

        return CodeBuddyVirtualUser(
            persona, self.config, self.workdir, self.raw_dir / "virtual_user_calls.jsonl"
        )

    async def chat(self, text: str) -> str:
        started = time.monotonic()
        turn_index = len(self.manifest.get("turn_usage") or [])
        if turn_index >= MAX_CHAIN_TURNS:
            raise ValueError(f"对话链路已达上限 {MAX_CHAIN_TURNS} 轮。")
        self.status = {"state": "running", "stage": "正在思考"}
        self.manifest["status"] = "running"
        self.manifest.setdefault("title", conversation_title(text))
        self.manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.save_json("manifest.json", self.manifest)
        command = teacher_command(
            self.config,
            prompt_file=self.prompt_file,
            mcp_file=self.mcp_file,
            resume=self.cli_session_id,
        )
        summary = None
        raw_record = {
            "turn_index": turn_index,
            "user_text": text,
            # Fallback id/time for the user message, so a rebuild matches the live record.
            "user_message_id": uuid4().hex,
            "started_ms": int(time.time() * 1000),
            "command": command,
        }
        user_ref = {"user_id": raw_record["user_message_id"], "user_ms": raw_record["started_ms"]}
        try:
            try:
                run = await run_cli(
                    command,
                    stdin_text=text,
                    cwd=self.workdir,
                    env=cli_env(self.config),
                    timeout=float(self.config["turn_timeout"]),
                )
            except Exception as exc:
                # Still log the turn, so rebuild_from_raw sees the same failed turn.
                append_jsonl(
                    self.raw_dir / "teacher_calls.jsonl",
                    {**raw_record, "returncode": None, "stdout": "", "stderr": "", "error": repr(exc)},
                )
                raise
            append_jsonl(
                self.raw_dir / "teacher_calls.jsonl",
                {
                    **raw_record,
                    "returncode": run.returncode,
                    "timed_out": run.timed_out,
                    "elapsed_seconds": run.elapsed_seconds,
                    "stdout": run.stdout,
                    "stderr": run.stderr,
                },
            )
            items, self.cli_session_id = accept_turn(
                run, self.config["turn_timeout"], self.cli_session_id
            )
            self.manifest["cli_session_id"] = self.cli_session_id
            summary = self.builder.add_turn(text, items, turn_index=turn_index, **user_ref)
            self.status = {"state": "completed", "stage": "回复完成"}
            self.manifest["status"] = "completed"
            return summary["answer"]
        except BaseException:
            self.status = {"state": "failed", "stage": "执行失败或连接中断"}
            self.manifest["status"] = "failed"
            # Keep the user turn for the record, but never a failed reply as a target.
            self.builder.add_turn(text, [], turn_index=turn_index, **user_ref)
            raise
        finally:
            self.record_turn(summary, started)
            self.save_all()

    def record_turn(self, summary: dict | None, started: float) -> None:
        usages = (summary or {}).get("usage") or []
        turn = sum_usage(usages)
        turn.update(
            model_calls=len(usages),
            complete=bool(usages) and all(u.get("total_tokens") is not None for u in usages),
            elapsed_seconds=round(time.monotonic() - started, 2),
            tool_calls=(summary or {}).get("tool_calls", 0),
            model_mismatch_steps=(summary or {}).get("model_mismatch_steps", 0),
            missing_tool_results=(summary or {}).get("missing_tool_results", 0),
            quota_percent=next(
                (u["quota_percent"] for u in reversed(usages) if u.get("quota_percent") is not None),
                None,
            ),
            calls=usages,
        )
        self.turn_usage = turn
        turns = self.manifest.setdefault("turn_usage", [])
        turns.append(turn)
        session = {
            key: sum(t[key] for t in turns if t[key] is not None)
            if any(t[key] is not None for t in turns)
            else None
            for key in ("input_tokens", "output_tokens", "total_tokens")
        }
        session.update(
            credit=round(sum(t.get("credit") or 0 for t in turns), 4),
            model_calls=sum(t["model_calls"] for t in turns),
            turns=len(turns),
            complete=all(t["complete"] for t in turns),
            elapsed_seconds=round(sum(t["elapsed_seconds"] for t in turns), 2),
        )
        self.session_usage = session
        self.manifest["session_usage"] = session
        self.manifest["model_mismatch_steps"] = sum(t["model_mismatch_steps"] for t in turns)
        self.manifest["missing_tool_results"] = sum(t["missing_tool_results"] for t in turns)

    def save_all(self) -> None:
        trajectory = self.builder.trajectory
        llm_calls = self.builder.llm_calls
        self.save_json("trajectory.json", trajectory)
        self.save_json("llm_calls.json", llm_calls)
        self.save_json("conversation.json", conversation_view(self.manifest, trajectory))
        self.save_json(
            "dialogue_chain.json",
            build_dialogue_chain(
                session_id=self.id,
                trajectory=trajectory,
                llm_calls=llm_calls,
                persona=self.persona,
                moves=self.moves,
                manifest=self.manifest,
            ),
        )
        self.save_json("manifest.json", self.manifest)

    async def stream_chat(self, text: str):
        """Event interface used by collect.py: one done or error event per turn."""
        try:
            answer = await self.chat(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported to the collector
            message = redact(str(exc) or exc.__class__.__name__)
            yield {"type": "error", "message": f"模型调用失败：{message}"}
            return
        yield {
            "type": "done",
            "answer": answer,
            "usage": self.turn_usage,
            "session_usage": self.session_usage,
        }

    async def close(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)
        if self.config.get("keep_cli_projects"):
            return
        # The CLI keys its transcripts and large tool results by working directory.
        if CLI_PROJECTS.is_dir():
            for path in CLI_PROJECTS.iterdir():
                if path.is_dir() and path.name.endswith(self.workdir.name):
                    shutil.rmtree(path, ignore_errors=True)


def rebuild_from_raw(
    raw_path: Path,
    system_prompt: str,
    tools: list[dict],
    expected_model: str | None = None,
) -> TranscriptBuilder:
    """Redo the conversion from raw/teacher_calls.jsonl without calling the CLI again.

    Every record goes through the same checks as a live turn (accept_turn): a failed
    or out-of-session turn keeps only the user text, never the CLI's error reply.
    """
    builder = TranscriptBuilder(system_prompt, tools, expected_model)
    session_id = None
    for line in Path(raw_path).read_text().splitlines():
        record = json.loads(line)
        run = CliRun(
            returncode=record.get("returncode"),
            stdout=record.get("stdout") or "",
            stderr=record.get("stderr") or "",
            elapsed_seconds=record.get("elapsed_seconds") or 0,
            timed_out=bool(record.get("timed_out")),
        )
        user_ref = {
            "turn_index": record["turn_index"],
            "user_id": record.get("user_message_id"),
            "user_ms": record.get("started_ms"),
        }
        try:
            items, session_id = accept_turn(run, run.elapsed_seconds, session_id)
        except CodeBuddyError:
            builder.add_turn(record["user_text"], [], **user_ref)
            continue
        builder.add_turn(record["user_text"], items, **user_ref)
    return builder


def usage_from_items(items: list[dict]) -> dict:
    entries = [
        usage_view((item.get("providerData") or {}).get("rawUsage"))
        for item in items
        if (item.get("providerData") or {}).get("rawUsage")
    ]
    return sum_usage(entries)
