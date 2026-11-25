"""Virtual user whose model calls go through CodeBuddy CLI instead of the DeepSeek API."""

from __future__ import annotations

from pathlib import Path

from .. import collect as collect_mod
from ..collect import VirtualUser
from .session import (
    append_jsonl,
    check_run,
    cli_env,
    parse_run,
    run_cli,
    usage_from_items,
    user_command,
)


def flatten_messages(messages: list[dict]) -> str:
    """Turn VirtualUser's chat messages (after the system prompt) into one CLI prompt.

    A first draft and its rewrite request become one message, since a one-shot CLI
    call cannot replay an assistant turn. Only the virtual user sees this text;
    its reply is recorded as the user turn, never as a training target.
    """
    parts = []
    for message in messages:
        role, content = message.get("role"), str(message.get("content") or "")
        if role == "system":
            continue
        if role == "assistant":
            parts.append(f"（你上一版写的是：{content}）")
        else:
            parts.append(content)
    return "\n\n".join(parts)


class CodeBuddyVirtualUser(VirtualUser):
    """Reuse VirtualUser's prompts, move plan and rewrite rules; swap only the model call."""

    def __init__(self, persona: dict, config: dict, workdir: Path, raw_path: Path):
        self.config = config
        self.persona = persona
        self.system = collect_mod.personas_mod.persona_system_prompt(persona)
        self.calls: list[dict] = []
        self.dialogue_history: list[dict[str, str]] = []
        self.workdir = Path(workdir)
        self.raw_path = Path(raw_path)
        self.prompt_file = self.workdir / "virtual_user_prompt.txt"
        self.prompt_file.write_text(self.system)

    async def _generate(self, messages: list, *, max_tokens: int = 110) -> str:
        # The CLI has no max_tokens; VirtualUser's rewrite and hard-length rules still apply.
        prompt = flatten_messages(messages)
        command = user_command(self.config, prompt_file=self.prompt_file)
        timeout = float(self.config["user_timeout"])
        run = await run_cli(
            command, stdin_text=prompt, cwd=self.workdir, env=cli_env(self.config), timeout=timeout
        )
        append_jsonl(
            self.raw_path,
            {
                "call_index": len(self.calls),
                "prompt": prompt,
                "command": command,
                "returncode": run.returncode,
                "timed_out": run.timed_out,
                "elapsed_seconds": run.elapsed_seconds,
                "stdout": run.stdout,
                "stderr": run.stderr,
            },
        )
        items, parse_error = parse_run(run)
        result = check_run(run, items, timeout, parse_error)
        text = str(result.get("result") or "").strip()
        usage = usage_from_items(items)
        self.calls.append(
            {
                "request_messages": messages,
                "cli_prompt": prompt,
                "response_text": text,
                "usage": {
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "credit": usage["credit"],
                },
                "backend": "codebuddy-cli",
                "model": self.config["user_model"],
                "elapsed_seconds": run.elapsed_seconds,
            }
        )
        return text

    async def close(self):
        return None
