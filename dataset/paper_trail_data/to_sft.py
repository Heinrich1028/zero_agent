"""Convert paper_trail constructed llm_calls into Qwen-style SFT JSONL.

Design notes
------------
- One sample = one teacher llm_call: full request.messages history + this call's
  assistant output. Only that output is supervised: the default output format is
  TRL prompt/completion (prompt = history, completion = this output). History
  assistant turns are supervised in their own samples, not again here.
- Strip DeepSeek-Flash thinking fields (response.thinking / message.reasoning_content /
  content blocks type=thinking / reason / reasoning). Default: no thinking in SFT.
- Assistant messages that call tools keep only the structured calls; their short
  narration is cleared in history and target alike (--keep-tool-call-text keeps it).
- Fit every sample under --max-tokens (= training max_length) so training never
  truncates. The current turn (last user message .. target) is never modified.
  Over budget: fold old turns oldest-first (keep the user message and the final
  reply, drop the tool steps), then drop the oldest folded turns. A sample whose
  current turn alone is over budget is dropped.
- Length is measured with the real tokenizer when --model is given (rendered like
  training: tools, enable_thinking); otherwise estimated at 1.6 chars/token.
- Skip calls the collector flagged (status running/failed/incomplete, model_mismatch,
  exclude_reason) unless --include-flagged; older records without these fields are kept.
- Skip sessions superseded by a re-collected session unless --include-superseded.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

SESSION_ID = re.compile(r"^[0-9a-f]{32}$")
CONSTRUCTED_DIR = re.compile(
    r"^constructed__(?P<persona>[a-zA-Z0-9_-]+)__(?P<session>[0-9a-f]{32})$"
)

# Teacher (deepseek-v4-flash) thinking / reason fields to drop by default.
THINKING_MESSAGE_KEYS = (
    "reasoning_content",
    "thinking",
    "reason",
    "reasoning",
    "reasoning_details",
)
THINKING_RESPONSE_KEYS = (
    "thinking",
    "reasoning_content",
    "reason",
    "reasoning",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def constructed_root(root: Path | None = None) -> Path:
    return (root or repo_root()) / "data" / "paper_trail" / "constructed"


def content_to_text(content: Any, *, keep_thinking_blocks: bool = False) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                kind = item.get("type")
                if kind == "thinking" or "thinking" in item and kind not in {
                    "text",
                    "tool_use",
                    "tool_result",
                }:
                    if keep_thinking_blocks:
                        parts.append(str(item.get("thinking") or ""))
                    continue
                if kind == "text" or "text" in item:
                    parts.append(str(item.get("text") or ""))
                elif kind in {"tool_use", "tool_result"}:
                    parts.append(json.dumps(item, ensure_ascii=False))
                else:
                    # Unknown structured block: keep JSON, but never thinking-only.
                    if any(k in item for k in THINKING_MESSAGE_KEYS) and "text" not in item:
                        continue
                    parts.append(json.dumps(item, ensure_ascii=False))
        return "".join(parts)
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text") or "")
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def parse_arguments(arguments: Any) -> dict:
    if arguments is None:
        return {}
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        text = arguments.strip()
        if not text:
            return {}
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            return {"_raw": arguments}
        return loaded if isinstance(loaded, dict) else {"_value": loaded}
    return {"_value": arguments}


def normalize_tool_calls(tool_calls: list | None) -> list[dict]:
    out: list[dict] = []
    for item in tool_calls or []:
        if not isinstance(item, dict):
            continue
        if "function" in item:
            function = item.get("function") or {}
            name = function.get("name") or item.get("name")
            arguments = parse_arguments(function.get("arguments"))
            call_id = item.get("id") or ""
        else:
            name = item.get("name")
            arguments = parse_arguments(item.get("input") or item.get("arguments"))
            call_id = item.get("id") or ""
        if not name:
            continue
        out.append(
            {
                "id": call_id or f"call_{len(out)}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return out


def strip_thinking_fields(message: dict) -> dict:
    cleaned = {
        key: value
        for key, value in message.items()
        if key not in THINKING_MESSAGE_KEYS
    }
    return cleaned


def normalize_message(
    message: dict,
    *,
    include_thinking: bool,
) -> dict | None:
    role = message.get("role")
    if role not in {"system", "user", "assistant", "tool"}:
        return None
    out: dict[str, Any] = {"role": role}
    if role == "tool":
        out["content"] = content_to_text(
            message.get("content"), keep_thinking_blocks=False
        )
        if message.get("tool_call_id"):
            out["tool_call_id"] = message["tool_call_id"]
        if message.get("name"):
            out["name"] = message["name"]
        return out

    text = content_to_text(
        message.get("content"), keep_thinking_blocks=include_thinking
    )
    tool_calls = normalize_tool_calls(message.get("tool_calls"))

    if role == "assistant":
        out["content"] = text
        if include_thinking:
            reasoning = None
            for key in THINKING_MESSAGE_KEYS:
                value = message.get(key)
                if isinstance(value, str) and value.strip():
                    reasoning = value
                    break
            if reasoning is None and isinstance(message.get("content"), list):
                thoughts = []
                for item in message["content"]:
                    if isinstance(item, dict) and (
                        item.get("type") == "thinking" or "thinking" in item
                    ):
                        thoughts.append(str(item.get("thinking") or ""))
                if thoughts:
                    reasoning = "".join(thoughts)
            if isinstance(reasoning, str) and reasoning.strip():
                out["reasoning_content"] = reasoning
        if tool_calls:
            out["tool_calls"] = tool_calls
        # Drop empty assistant turns with neither text nor tools.
        if not str(out.get("content") or "").strip() and not out.get("tool_calls"):
            return None
        return out

    out["content"] = text
    return out


def assistant_from_response(
    response: dict | None, *, include_thinking: bool
) -> dict | None:
    if not isinstance(response, dict):
        return None
    text = response.get("text") or ""
    tool_calls = normalize_tool_calls(response.get("tool_calls"))
    thinking = ""
    if include_thinking:
        for key in THINKING_RESPONSE_KEYS:
            value = response.get(key)
            if isinstance(value, str) and value.strip():
                thinking = value
                break
    if not str(text).strip() and not tool_calls:
        # Pure-thinking teacher replies are useless once thinking is stripped.
        return None
    out: dict[str, Any] = {"role": "assistant", "content": text or ""}
    if include_thinking and thinking.strip():
        out["reasoning_content"] = thinking
    if tool_calls:
        out["tool_calls"] = tool_calls
    return strip_thinking_fields(out) if not include_thinking else out


def normalize_tools(tools: list | None) -> list[dict]:
    out: list[dict] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            function = dict(tool["function"])
            if function.get("parameters") is None:
                function["parameters"] = {"type": "object", "properties": {}}
            out.append({"type": "function", "function": function})
        elif "name" in tool:
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description") or "",
                        "parameters": tool.get("parameters")
                        or {"type": "object", "properties": {}},
                    },
                }
            )
    return out


def approx_message_chars(messages: list[dict], tools: list[dict] | None = None) -> int:
    total = 0
    if tools:
        total += len(json.dumps(tools, ensure_ascii=False))
    for message in messages:
        total += len(str(message.get("content") or ""))
        if message.get("tool_calls"):
            total += len(json.dumps(message["tool_calls"], ensure_ascii=False))
        for key in THINKING_MESSAGE_KEYS:
            value = message.get(key)
            if isinstance(value, str):
                total += len(value)
    return total


def render_text(
    messages: list[dict],
    tools: list[dict] | None,
    tokenizer,
    *,
    enable_thinking: bool,
    add_generation_prompt: bool = False,
) -> str:
    """Render like training: original template, real tools, thinking switch."""
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
        "tools": tools or None,
    }
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=enable_thinking, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def render_length(
    messages: list[dict],
    tools: list[dict] | None,
    tokenizer,
    *,
    enable_thinking: bool,
) -> int:
    text = render_text(messages, tools, tokenizer, enable_thinking=enable_thinking)
    return len(tokenizer.encode(text, add_special_tokens=False))


DEFAULT_MAX_TOKENS = 16384
FALLBACK_CHARS_PER_TOKEN = 1.6


class LengthMeter:
    """Sample length as training sees it: exact with a tokenizer, else a char estimate.

    1.6 chars/token over-counts English tool payloads (~3.7 measured) but is close
    for Chinese replies (~1.8), so the estimate is a fallback, not a guarantee.
    """

    def __init__(
        self,
        tokenizer=None,
        *,
        enable_thinking: bool = False,
        chars_per_token: float = FALLBACK_CHARS_PER_TOKEN,
    ) -> None:
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.chars_per_token = chars_per_token

    @property
    def method(self) -> str:
        return "tokenizer" if self.tokenizer is not None else "chars"

    def _ids(self, messages, tools, *, add_generation_prompt: bool = False) -> list[int]:
        text = render_text(
            messages,
            tools,
            self.tokenizer,
            enable_thinking=self.enable_thinking,
            add_generation_prompt=add_generation_prompt,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def total(self, messages: list[dict], tools: list[dict] | None) -> int:
        if self.tokenizer is None:
            return math.ceil(approx_message_chars(messages, tools) / self.chars_per_token)
        return len(self._ids(messages, tools))

    def completion_problem(self, messages: list[dict], tools: list[dict] | None) -> str | None:
        """Tokenizer only. TRL masks the completion as "everything after the prompt
        tokens" and merely warns when the prompt is not an exact prefix."""
        if self.tokenizer is None:
            return None
        full = self._ids(messages, tools)
        prompt = self._ids(messages[:-1], tools, add_generation_prompt=True)
        if full[: len(prompt)] != prompt:
            return "prefix_mismatch"
        if len(full) <= len(prompt):
            return "empty_completion"
        return None


def _turn_boundaries(messages: list[dict]) -> list[tuple[int, int]]:
    """Return [start, end) index spans for dialogue turns after the leading system."""
    spans: list[tuple[int, int]] = []
    start = None
    for index, message in enumerate(messages):
        if message.get("role") == "system" and index == 0:
            continue
        if message.get("role") == "user":
            if start is not None:
                spans.append((start, index))
            start = index
    if start is not None:
        spans.append((start, len(messages)))
    return spans


def current_turn_start(messages: list[dict]) -> int | None:
    """Index of the last user message: the current turn runs from it to the target."""
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            return index
    return None


def fold_turn(turn: list[dict]) -> list[dict]:
    """Old turn -> its user message + final reply; tool calls and results removed."""
    replies = [
        message
        for message in turn[1:]
        if message.get("role") == "assistant"
        and not message.get("tool_calls")
        and str(message.get("content") or "").strip()
    ]
    return turn[:1] + replies[-1:]


def fit_messages(
    messages: list[dict],
    tools: list[dict] | None,
    *,
    max_tokens: int,
    meter: LengthMeter,
) -> tuple[list[dict] | None, dict]:
    """Fit one sample under max_tokens without touching the current turn.

    Order: fold old turns oldest-first (fewest folds that fit), then drop the oldest
    folded turns. Returns (messages, fit); messages is None when the current turn
    alone is over budget, with the reason in fit["status"].
    """
    fit = {
        "status": "unchanged",
        "folded_turns": 0,
        "dropped_turns": 0,
        "tokens": meter.total(messages, tools),
        "measured_by": meter.method,
    }
    if max_tokens <= 0 or fit["tokens"] <= max_tokens:
        return messages, fit

    start = current_turn_start(messages)
    if start is None:
        fit["status"] = "current_turn_over_budget"
        return None, fit
    spans = _turn_boundaries(messages[:start])
    first = spans[0][0] if spans else start
    head, current = messages[:first], messages[start:]
    if meter.total(head + current, tools) > max_tokens:
        fit["status"] = "current_turn_over_budget"
        return None, fit

    old = [messages[a:b] for a, b in spans]
    folded = [fold_turn(turn) for turn in old]
    cache: dict[tuple[int, int], int] = {}

    def build(n_folded: int, n_dropped: int) -> list[dict]:
        turns = folded[:n_folded] + old[n_folded:]
        return head + [m for turn in turns[n_dropped:] for m in turn] + current

    def fits(n_folded: int, n_dropped: int) -> bool:
        key = (n_folded, n_dropped)
        if key not in cache:
            cache[key] = meter.total(build(n_folded, n_dropped), tools)
        return cache[key] <= max_tokens

    def smallest(lo: int, hi: int, ok) -> int:
        # Length only shrinks as more turns are folded / dropped, and ok(hi) holds.
        while lo < hi:
            mid = (lo + hi) // 2
            if ok(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo

    n_turns = len(old)
    if fits(n_turns, 0):
        n_folded = smallest(1, n_turns, lambda k: fits(k, 0))
        n_dropped = 0
    else:
        n_folded = n_turns
        n_dropped = smallest(1, n_turns, lambda d: fits(n_turns, d))
    fitted = build(n_folded, n_dropped)
    fit["status"] = "dropped_turns" if n_dropped else "folded"
    fit["folded_turns"] = sum(
        f != o for f, o in zip(folded[n_dropped:n_folded], old[n_dropped:n_folded])
    )
    fit["dropped_turns"] = n_dropped
    fit["tokens"] = cache.get((n_folded, n_dropped)) or meter.total(fitted, tools)
    return fitted, fit


# Collectors mark calls that must not become training targets. Records written
# before these fields existed carry neither, and are kept as before.
UNFINISHED_STATUSES = {"running", "failed", "incomplete"}


def call_skip_reason(call: dict) -> str | None:
    """Why a recorded llm_call should not become an SFT sample (None = keep)."""
    if call.get("exclude_reason"):
        return str(call["exclude_reason"])
    if call.get("model_mismatch"):
        return "model_mismatch"
    status = call.get("status")
    if status in UNFINISHED_STATUSES:
        return f"status_{status}"
    return None


def clear_tool_call_text(messages: list[dict]) -> None:
    """Assistant messages that call tools keep only the structured calls."""
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            message["content"] = ""


def call_to_sample(
    call: dict,
    *,
    session_id: str,
    source: str,
    include_thinking: bool,
    tokenizer=None,
    max_tokens: int = 0,
    keep_tool_call_text: bool = False,
    meter: LengthMeter | None = None,
    dropped: Counter | None = None,
) -> dict | None:
    """One llm_call -> one sample in messages form (history + this output last).

    max_tokens <= 0 keeps the full history. Returns None when the call yields no
    usable sample; the reason is counted in `dropped` when given.
    """

    def drop(reason: str) -> None:
        if dropped is not None:
            dropped[reason] += 1
        return None

    request = call.get("request") or {}
    messages_in = request.get("messages") or []
    if not isinstance(messages_in, list) or not messages_in:
        return drop("no_request_messages")
    messages: list[dict] = []
    for message in messages_in:
        if not isinstance(message, dict):
            continue
        normalized = normalize_message(message, include_thinking=include_thinking)
        if normalized is None:
            continue
        if not include_thinking:
            normalized = strip_thinking_fields(normalized)
        messages.append(normalized)
    target = assistant_from_response(
        call.get("response"), include_thinking=include_thinking
    )
    if target is None:
        return drop("empty_target")
    if not include_thinking:
        target = strip_thinking_fields(target)
    messages.append(target)
    if not keep_tool_call_text:
        clear_tool_call_text(messages)
    tools = normalize_tools(request.get("tools"))

    if meter is None:
        meter = LengthMeter(tokenizer, enable_thinking=include_thinking)
    fitted, fit = fit_messages(messages, tools, max_tokens=max_tokens, meter=meter)
    if fitted is None:
        return drop(fit["status"])
    problem = meter.completion_problem(fitted, tools)
    if problem:
        return drop(problem)

    sample = {
        "session_id": session_id,
        "call_index": call.get("call_index"),
        "turn_index": call.get("turn_index"),
        "source": source,
        "teacher_model": call.get("model"),
        "messages": fitted,
        "tools": tools,
        # Ensure Qwen template does not revive teacher thinking.
        "chat_template_kwargs": {"enable_thinking": bool(include_thinking)},
        "fit": fit,
    }
    return sample


SAMPLE_FORMATS = ("prompt_completion", "messages")


def to_record(sample: dict, fmt: str = "prompt_completion") -> dict:
    """Write form. prompt_completion: TRL supervises only the completion."""
    if fmt == "messages":
        return sample
    record = {key: value for key, value in sample.items() if key != "messages"}
    record["prompt"] = sample["messages"][:-1]
    record["completion"] = sample["messages"][-1:]
    return record


def iter_session_dirs(root: Path):
    if not root.is_dir():
        return
    for path in sorted(root.iterdir()):
        if path.is_dir() and CONSTRUCTED_DIR.fullmatch(path.name):
            yield path


def convert_session(
    directory: Path,
    *,
    include_thinking: bool,
    prompt_versions: set[str] | None,
    tokenizer=None,
    max_tokens: int = 0,
    skipped: Counter | None = None,
    include_flagged: bool = False,
    keep_tool_call_text: bool = False,
    meter: LengthMeter | None = None,
    dropped: Counter | None = None,
) -> list[dict]:
    persona_path = directory / "persona.json"
    calls_path = directory / "llm_calls.json"
    if not calls_path.is_file():
        return []
    session_id = directory.name
    match = CONSTRUCTED_DIR.fullmatch(directory.name)
    if match:
        session_id = match.group("session")
    if persona_path.is_file() and prompt_versions is not None:
        try:
            persona = json.loads(persona_path.read_text())
        except (OSError, ValueError):
            return []
        version = persona.get("prompt_version") or "none"
        if version not in prompt_versions:
            return []
    try:
        calls = json.loads(calls_path.read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(calls, list):
        return []
    try:
        source = str(directory.resolve().relative_to(repo_root()))
    except ValueError:
        source = str(directory.resolve())
    samples = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        reason = call_skip_reason(call)
        if reason and not include_flagged:
            if skipped is not None:
                skipped[reason] += 1
            continue
        sample = call_to_sample(
            call,
            session_id=session_id,
            source=source,
            include_thinking=include_thinking,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            keep_tool_call_text=keep_tool_call_text,
            meter=meter,
            dropped=dropped,
        )
        if sample:
            samples.append(sample)
    return samples


def session_skip_reason(directory: Path) -> str | None:
    """A partial session replaced by a re-collected one duplicates its persona."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
    except (OSError, ValueError):
        return None
    status = manifest.get("collect_status") if isinstance(manifest, dict) else None
    if isinstance(status, dict) and status.get("superseded_by"):
        return "superseded"
    return None


def percentile(values: list[int], q: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--format",
        choices=SAMPLE_FORMATS,
        default="prompt_completion",
        help="prompt_completion (default): TRL supervises only this call's output; "
        "messages: legacy form (with assistant_only_loss it re-trains history)",
    )
    parser.add_argument(
        "--include-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="keep teacher thinking/reasoning (default: strip)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="fit every sample under this many tokens; keep equal to training "
        "max_length (0 = keep full history)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="tokenizer dir; when given, lengths are measured exactly with it "
        f"(otherwise estimated at {FALLBACK_CHARS_PER_TOKEN} chars/token)",
    )
    parser.add_argument("--prompt-version", action="append", default=None)
    parser.add_argument("--limit-sessions", type=int, default=0)
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--preview-template", action="store_true")
    parser.add_argument(
        "--include-flagged",
        action="store_true",
        help="also convert calls marked failed/incomplete/model_mismatch (default: skip)",
    )
    parser.add_argument(
        "--include-superseded",
        action="store_true",
        help="also convert partial sessions superseded by a re-collected one (default: skip)",
    )
    parser.add_argument(
        "--keep-tool-call-text",
        action="store_true",
        help="keep the narration of assistant messages that call tools (default: clear)",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    input_root = (args.input or constructed_root(root)).resolve()
    output = args.output or (
        root / "data" / "paper_trail" / "datasets" / "sft" / "train.jsonl"
    )
    versions = set(args.prompt_version) if args.prompt_version else None
    model_path = args.model or (root / "model" / "Qwen" / "Qwen3.5-4B")

    tokenizer = None
    if args.model is not None or args.preview_template:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    # Only an explicit --model drives length fitting; preview alone keeps the estimate.
    meter = LengthMeter(
        tokenizer if args.model is not None else None,
        enable_thinking=args.include_thinking,
    )
    if meter.method == "chars" and args.max_tokens > 0:
        print(
            f"note: no --model, lengths estimated at {FALLBACK_CHARS_PER_TOKEN} chars/token",
            flush=True,
        )

    rows: list[dict] = []
    sessions = 0
    flagged: Counter = Counter()
    dropped: Counter = Counter()
    skipped_sessions: dict[str, list[str]] = {}
    for directory in iter_session_dirs(input_root):
        reason = None if args.include_superseded else session_skip_reason(directory)
        if reason:
            skipped_sessions.setdefault(reason, []).append(directory.name)
            continue
        samples = convert_session(
            directory,
            include_thinking=args.include_thinking,
            prompt_versions=versions,
            max_tokens=args.max_tokens,
            skipped=flagged,
            include_flagged=args.include_flagged,
            keep_tool_call_text=args.keep_tool_call_text,
            meter=meter,
            dropped=dropped,
        )
        if not samples:
            continue
        sessions += 1
        rows.extend(samples)
        if sessions % 10 == 0:
            print(
                f"progress sessions={sessions} samples={len(rows)} "
                f"dropped={sum(dropped.values())}",
                flush=True,
            )
        if args.limit_sessions and sessions >= args.limit_sessions:
            break
        if args.limit_samples and len(rows) >= args.limit_samples:
            rows = rows[: args.limit_samples]
            break

    write_jsonl(output, [to_record(row, args.format) for row in rows])
    tokens = [row["fit"]["tokens"] for row in rows]
    manifest = {
        "input": str(input_root),
        "output": str(output),
        "format": args.format,
        "sessions": sessions,
        "samples": len(rows),
        "max_tokens": args.max_tokens,
        "length_measured_by": meter.method,
        "tokenizer": str(args.model.resolve()) if args.model is not None else None,
        "fit": dict(Counter(row["fit"]["status"] for row in rows)),
        "tokens": {
            "p50": percentile(tokens, 0.5),
            "p90": percentile(tokens, 0.9),
            "max": max(tokens) if tokens else None,
        },
        "dropped": dict(dropped),
        "skipped_flagged": dict(flagged),
        "skipped_sessions": skipped_sessions,
        "include_flagged": args.include_flagged,
        "include_superseded": args.include_superseded,
        "keep_tool_call_text": args.keep_tool_call_text,
        "include_thinking": args.include_thinking,
        "prompt_versions": sorted(versions) if versions else None,
        "mask_note": (
            "prompt_completion: train with assistant_only_loss=False; TRL supervises "
            "only the completion (this call's output). thinking stripped unless "
            "--include-thinking."
        ),
        "context_note": (
            "Current turn never modified. Over budget: fold old turns oldest-first "
            "(user + final reply), then drop oldest turns; current turn over budget -> "
            "sample dropped."
        ),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

    if args.preview_template and rows:
        sample = rows[0]
        text = render_text(
            sample["messages"],
            sample.get("tools"),
            tokenizer,
            enable_thinking=bool(args.include_thinking),
        )
        preview_path = output.with_suffix(".preview.txt")
        preview_path.write_text(text)
        print(f"preview_chars={len(text)} tokens≈{len(tokenizer.encode(text))} -> {preview_path}")
        for marker in ("<think>", "reasoning_content", "<tools>", "<tool_call>", "<tool_response>"):
            print(f"  contains {marker}: {marker in text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
