"""Convert CodeBuddy CLI transcripts into the records the AgentScope 小埋 writes.

`codebuddy -p --output-format json` prints one JSON array per invocation, made of
OpenAI Responses-style items: ``message`` / ``reasoning`` / ``function_call`` /
``function_call_result`` / ``result``, plus metadata items (``ai-title``,
``summary``, ``file-history-snapshot``) that are ignored here.

Each model call is a *step*, identified by ``providerData.conversationRequestId``
and ``providerData.stepSeq``. One step becomes one ``llm_calls`` entry in the same
shape as ``runtime.MeteredModel`` records, so ``dataset/paper_trail_data/to_sft.py``
consumes it unchanged:

- request.messages: 小埋's system prompt + the OpenAI-format history before the step
- request.tools: the original AgentScope tool schemas (not the CLI's mcp__ names)
- response: {"text", "thinking", "tool_calls": [{"id", "name", "input"}]}
- status / exclude_reason: steps from a model other than the configured teacher, and
  steps whose context holds a missing tool result, get an exclude_reason that
  to_sft.py skips by default

Tool results are unwrapped: the CLI stores an MCP content array serialized as JSON
(``[{"type":"text","text":"<tool text>"}]``); records keep only ``<tool text>``,
which is exactly what the original agent received from tools.py.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4

from .mcp_server import CLI_TOOL_PREFIX

STEP_TYPES = {"reasoning", "message", "function_call", "function_call_result"}
TEXT_TYPES = {"text", "input_text", "output_text"}
MISSING_RESULT = "Error: CodeBuddy CLI 未返回该工具结果。"


def parse_cli_output(stdout: str) -> list[dict]:
    """Parse the JSON array printed by `codebuddy -p --output-format json`."""
    data = json.loads(stdout)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError("CodeBuddy CLI 输出不是 JSON 数组。")
    return [item for item in data if isinstance(item, dict)]


def cli_result(items: list[dict]) -> dict | None:
    return next((item for item in reversed(items) if item.get("type") == "result"), None)


def original_tool_name(name: str) -> str:
    name = name or ""
    return name[len(CLI_TOOL_PREFIX):] if name.startswith(CLI_TOOL_PREFIX) else name


def content_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        str(block.get("text") or "")
        for block in content
        if isinstance(block, dict) and block.get("type") in TEXT_TYPES
    )


def unwrap_tool_output(output) -> str:
    """Return the tool's own text from a CLI function_call_result output."""
    if isinstance(output, list):
        return content_text(output)
    if isinstance(output, dict):
        if output.get("type") not in (None, *TEXT_TYPES):
            return json.dumps(output, ensure_ascii=False)
        text = output.get("text")
    else:
        text = output
    if text is None:
        return ""
    if not isinstance(text, str):
        return json.dumps(text, ensure_ascii=False)
    try:
        blocks = json.loads(text)
    except ValueError:
        return text
    if (
        isinstance(blocks, list)
        and blocks
        and all(isinstance(b, dict) and b.get("type") in TEXT_TYPES for b in blocks)
    ):
        return content_text(blocks)
    return text


def parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        return {"_raw": raw}
    return value if isinstance(value, dict) else {"_value": value}


def usage_view(raw: dict | None) -> dict:
    raw = raw or {}
    return {
        "input_tokens": raw.get("prompt_tokens"),
        "output_tokens": raw.get("completion_tokens"),
        "total_tokens": raw.get("total_tokens"),
        "reasoning_tokens": raw.get("completion_thinking_tokens"),
        "cache_hit_tokens": raw.get("prompt_cache_hit_tokens"),
        "credit": raw.get("credit"),
        "quota_percent": (raw.get("quota") or {}).get("percent"),
    }


def agentscope_timestamp(ms: int | float | None) -> str:
    moment = datetime.fromtimestamp(ms / 1000) if ms else datetime.now()
    return moment.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


@dataclass
class Step:
    request_id: str | None
    seq: int | None
    message_id: str | None = None
    model: str | None = None
    thinking: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    results: dict[str, dict] = field(default_factory=dict)
    raw_usage: dict | None = None
    trace_id: str | None = None
    first_ms: int | None = None
    fallback_reasoning: str = ""


def group_steps(items: list[dict]) -> list[Step]:
    """Group transcript items into model calls, keeping first-seen order."""
    steps: dict[tuple, Step] = {}
    for item in items:
        kind = item.get("type")
        if kind not in STEP_TYPES:
            continue
        if kind == "message" and item.get("role") != "assistant":
            continue
        meta = item.get("providerData") or {}
        key = (meta.get("conversationRequestId"), meta.get("stepSeq") or meta.get("messageId"))
        step = steps.get(key)
        if step is None:
            step = steps[key] = Step(
                request_id=meta.get("conversationRequestId"),
                seq=meta.get("stepSeq"),
                message_id=meta.get("messageId"),
                first_ms=item.get("timestamp"),
            )
        step.model = meta.get("model") or step.model
        step.trace_id = meta.get("traceId") or step.trace_id
        if meta.get("rawUsage"):
            step.raw_usage = meta["rawUsage"]
        if kind == "reasoning":
            texts = [
                str(block.get("text") or "")
                for block in (item.get("rawContent") or item.get("content") or [])
                if isinstance(block, dict)
            ]
            step.thinking.append("".join(texts))
        elif kind == "message":
            step.texts.append(content_text(item.get("content")))
        elif kind == "function_call":
            if meta.get("reasoning") and not step.fallback_reasoning:
                step.fallback_reasoning = str(meta["reasoning"])
            step.tool_calls.append(
                {
                    "id": item.get("callId") or item.get("id") or f"call_{len(step.tool_calls)}",
                    "name": original_tool_name(item.get("name")),
                    "input": parse_arguments(item.get("arguments")),
                }
            )
        else:
            call_id = item.get("callId") or item.get("id")
            step.results[call_id] = {
                "id": item.get("id"),
                "text": unwrap_tool_output(item.get("output")),
                "status": item.get("status"),
            }
    return list(steps.values())


class TranscriptBuilder:
    """Accumulate CLI turns into trajectory / llm_calls in the original formats."""

    def __init__(
        self,
        system_prompt: str,
        tools: list[dict],
        expected_model: str | None = None,
        agent_name: str = "小埋",
    ):
        self.system_prompt = system_prompt
        self.tools = tools
        self.expected_model = expected_model
        self.agent_name = agent_name
        self.chat: list[dict] = [{"role": "system", "content": system_prompt}]
        self.trajectory: list[dict] = []
        self.llm_calls: list[dict] = []
        self.seen: set[str] = set()
        # After a tool result goes missing, later requests carry a placeholder the
        # model never saw, so those calls are excluded from SFT.
        self.missing_in_context = False

    def message(self, role: str, name: str, content, ms=None, ident=None) -> dict:
        return {
            "id": ident or uuid4().hex,
            "name": name,
            "role": role,
            "content": content,
            "metadata": {},
            "timestamp": agentscope_timestamp(ms),
        }

    def add_turn(
        self,
        user_text: str,
        items: list[dict],
        *,
        turn_index: int,
        user_id: str | None = None,
        user_ms: int | None = None,
    ) -> dict:
        """Record one user turn; user_id / user_ms are used when the CLI output has no user item."""
        # `--resume` output may replay earlier items; keep each item once.
        fresh = []
        for item in items:
            ident = item.get("id") or item.get("uuid")
            if ident and ident in self.seen:
                continue
            if ident:
                self.seen.add(ident)
            fresh.append(item)
        user_item = next(
            (i for i in fresh if i.get("type") == "message" and i.get("role") == "user"),
            {},
        )
        self.chat.append({"role": "user", "content": user_text})
        self.trajectory.append(
            self.message(
                "user",
                "user",
                user_text,
                user_item.get("timestamp") or user_ms,
                user_item.get("id") or user_id,
            )
        )

        summary = {
            "answer": "",
            "model_calls": 0,
            "model_mismatch_steps": 0,
            "missing_tool_results": 0,
            "tool_calls": 0,
            "usage": [],
        }
        last_text = ""
        for step in group_steps(fresh):
            text = "".join(step.texts)
            thinking = "".join(step.thinking) or step.fallback_reasoning
            usage = usage_view(step.raw_usage)
            call = {
                "call_index": len(self.llm_calls),
                "turn_index": turn_index,
                "model": step.model,
                "request": {
                    "messages": deepcopy(self.chat),
                    "tools": deepcopy(self.tools),
                    "tool_choice": None,
                },
                "response": {
                    "text": text,
                    "thinking": thinking,
                    "tool_calls": deepcopy(step.tool_calls),
                },
                "usage": usage,
                "status": "completed",
                "exclude_reason": None,
                "provider": {
                    "backend": "codebuddy-cli",
                    "conversation_request_id": step.request_id,
                    "step_seq": step.seq,
                    "trace_id": step.trace_id,
                },
            }
            reasons = []
            if self.missing_in_context:
                reasons.append("missing_tool_result_in_context")
            if self.expected_model and step.model != self.expected_model:
                call["model_mismatch"] = True
                reasons.append("model_mismatch")
                summary["model_mismatch_steps"] += 1
            call["exclude_reason"] = ",".join(reasons) or None
            self.llm_calls.append(call)
            summary["model_calls"] += 1
            summary["usage"].append(usage)
            if not text and not step.tool_calls:
                continue

            assistant = {"role": "assistant", "content": text}
            if thinking:
                assistant["reasoning_content"] = thinking
            if step.tool_calls:
                assistant["tool_calls"] = [
                    {
                        "id": tool["id"],
                        "type": "function",
                        "function": {
                            "name": tool["name"],
                            "arguments": json.dumps(tool["input"], ensure_ascii=False),
                        },
                    }
                    for tool in step.tool_calls
                ]
            self.chat.append(assistant)
            blocks = [{"type": "thinking", "thinking": thinking}] if thinking else []
            if text:
                blocks.append({"type": "text", "text": text})
            blocks += [{"type": "tool_use", **tool} for tool in step.tool_calls]
            self.trajectory.append(
                self.message("assistant", self.agent_name, blocks, step.first_ms, step.message_id)
            )
            for tool in step.tool_calls:
                result = step.results.get(tool["id"])
                if result is None:
                    summary["missing_tool_results"] += 1
                    self.missing_in_context = True
                output = result["text"] if result else MISSING_RESULT
                summary["tool_calls"] += 1
                self.chat.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool["id"],
                        "name": tool["name"],
                        "content": output,
                    }
                )
                self.trajectory.append(
                    self.message(
                        "system",
                        "system",
                        [
                            {
                                "type": "tool_result",
                                "id": tool["id"],
                                "name": tool["name"],
                                "output": [{"type": "text", "text": output}],
                            }
                        ],
                        step.first_ms,
                        (result or {}).get("id"),
                    )
                )
            if text:
                last_text = text

        result = cli_result(fresh) or {}
        summary["answer"] = result.get("result") if isinstance(result.get("result"), str) else last_text
        summary["is_error"] = bool(result.get("is_error"))
        summary["result_subtype"] = result.get("subtype")
        return summary
