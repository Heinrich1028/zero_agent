"""Sanity checks for trajectory -> SFT conversion."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper_trail_data.to_sft import (
    LengthMeter,
    approx_message_chars,
    assistant_from_response,
    call_skip_reason,
    call_to_sample,
    convert_session,
    fit_messages,
    fold_turn,
    main,
    normalize_message,
    normalize_tool_calls,
    session_skip_reason,
    to_record,
)


class FakeTokenizer:
    """One token per character, rendered like a chat template.

    The generation prompt is the assistant tag, so a prompt rendered with it is an
    exact prefix of the full conversation (as with the real Qwen template).
    """

    def __init__(self, generation_prefix: str = "<a>"):
        self.generation_prefix = generation_prefix

    def apply_chat_template(
        self, messages, tools=None, tokenize=False, add_generation_prompt=False,
        enable_thinking=False,
    ):
        parts = ["<tools>" + json.dumps(tools or [], ensure_ascii=False) + "</tools>"]
        for message in messages:
            tag = "<a>" if message["role"] == "assistant" else f"<{message['role']}>"
            calls = json.dumps(message.get("tool_calls") or [], ensure_ascii=False)
            parts.append(tag + str(message.get("content") or "") + calls + "</>")
        if add_generation_prompt:
            parts.append(self.generation_prefix)
        return "".join(parts)

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


def tool_step(name: str, chars: int, call_id: str) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "read_paper", "arguments": {"paper": name}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "name": "read_paper", "content": "x" * chars},
    ]


def old_turn(index: int, tool_chars: int) -> list[dict]:
    steps = tool_step(str(index), tool_chars, f"c{index}") if tool_chars else []
    return [{"role": "user", "content": f"q{index}"}, *steps,
            {"role": "assistant", "content": f"answer {index}"}]


def conversation(old_tool_chars: list[int]) -> tuple[list[dict], list[dict], list[list[dict]]]:
    """system + old turns + current turn (one tool step, then the target reply)."""
    head = [{"role": "system", "content": "sys"}]
    old = [old_turn(i, chars) for i, chars in enumerate(old_tool_chars)]
    current = [{"role": "user", "content": "now"}, *tool_step("cur", 300, "cc"),
               {"role": "assistant", "content": "final"}]
    return head + [m for turn in old for m in turn] + current, current, old


def simple_call(index: int, **extra) -> dict:
    return {
        "call_index": index,
        "turn_index": 0,
        "model": "m",
        "request": {"messages": [{"role": "user", "content": "hi"}], "tools": []},
        "response": {"text": f"reply {index}", "tool_calls": []},
        **extra,
    }


class ToSftTests(unittest.TestCase):
    def test_normalize_tool_calls_parses_json_arguments(self):
        calls = normalize_tool_calls(
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "daily_papers",
                        "arguments": '{"limit": 5}',
                    },
                }
            ]
        )
        self.assertEqual(calls[0]["function"]["arguments"], {"limit": 5})

    def test_strips_thinking_by_default(self):
        message = normalize_message(
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "secret plan"},
                    {"type": "text", "text": "先查一下"},
                ],
                "reasoning_content": "should drop",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "daily_papers", "arguments": "{}"},
                    }
                ],
            },
            include_thinking=False,
        )
        self.assertEqual(message["content"], "先查一下")
        self.assertNotIn("reasoning_content", message)

        target = assistant_from_response(
            {
                "text": "好的",
                "thinking": "internal",
                "reason": "also internal",
                "tool_calls": [],
            },
            include_thinking=False,
        )
        self.assertEqual(target["content"], "好的")
        self.assertNotIn("reasoning_content", target)

    def test_call_to_sample_appends_assistant_target(self):
        call = {
            "call_index": 0,
            "turn_index": 0,
            "model": "deepseek-v4-flash",
            "request": {
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                    {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "daily_papers",
                            "description": "d",
                            "parameters": {
                                "type": "object",
                                "properties": {"limit": {"type": "integer"}},
                            },
                        },
                    }
                ],
            },
            "response": {
                "text": "先查一下",
                "thinking": "需要工具",
                "tool_calls": [{"id": "c1", "name": "daily_papers", "input": {"limit": 3}}],
            },
        }
        sample = call_to_sample(
            call,
            session_id="a" * 32,
            source="x",
            include_thinking=False,
        )
        self.assertIsNotNone(sample)
        self.assertEqual(sample["messages"][-1]["role"], "assistant")
        self.assertNotIn("reasoning_content", sample["messages"][-1])
        self.assertEqual(sample["chat_template_kwargs"]["enable_thinking"], False)
        self.assertEqual(
            sample["messages"][-1]["tool_calls"][0]["function"]["name"], "daily_papers"
        )

    def test_flagged_calls_are_skipped_but_old_records_kept(self):
        self.assertIsNone(call_skip_reason(simple_call(0)))
        self.assertIsNone(call_skip_reason(simple_call(0, status="completed")))
        self.assertEqual(call_skip_reason(simple_call(0, status="incomplete")), "status_incomplete")
        self.assertEqual(call_skip_reason(simple_call(0, status="running")), "status_running")
        self.assertEqual(call_skip_reason(simple_call(0, model_mismatch=True)), "model_mismatch")
        self.assertEqual(
            call_skip_reason(simple_call(0, exclude_reason="missing_tool_result_in_context")),
            "missing_tool_result_in_context",
        )

    def test_convert_session_counts_skips_and_accepts_relative_paths(self):
        calls = [
            simple_call(0),
            simple_call(1, status="completed"),
            simple_call(2, status="incomplete"),
            simple_call(3, status="completed", model_mismatch=True,
                        exclude_reason="model_mismatch"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / ("constructed__p__" + "a" * 32)
            directory.mkdir()
            (directory / "llm_calls.json").write_text(json.dumps(calls))
            skipped: Counter = Counter()
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                relative = Path(directory.name)
                samples = convert_session(
                    relative, include_thinking=False, prompt_versions=None, skipped=skipped
                )
                everything = convert_session(
                    relative, include_thinking=False, prompt_versions=None,
                    include_flagged=True,
                )
            finally:
                os.chdir(previous)
        self.assertEqual([s["call_index"] for s in samples], [0, 1])
        self.assertEqual(skipped, Counter({"status_incomplete": 1, "model_mismatch": 1}))
        self.assertEqual(len(everything), 4)
        self.assertTrue(samples[0]["source"].endswith(directory.name))


class FitTests(unittest.TestCase):
    """Length fitting: current turn untouched, fold old turns, then drop them."""

    meter = LengthMeter(FakeTokenizer())
    head = [{"role": "system", "content": "sys"}]

    def total(self, messages):
        return self.meter.total(messages, [])

    def test_unchanged_when_it_fits(self):
        messages, _, _ = conversation([1000, 1000])
        fitted, fit = fit_messages(messages, [], max_tokens=self.total(messages), meter=self.meter)
        self.assertEqual(fitted, messages)
        self.assertEqual(fit["status"], "unchanged")
        self.assertEqual(fit["tokens"], self.total(messages))
        self.assertEqual(fit["measured_by"], "tokenizer")

    def test_folds_only_the_oldest_turns_needed(self):
        messages, current, old = conversation([1000, 1000, 1000])
        budget = self.total(messages) - 500  # folding the first turn is enough
        fitted, fit = fit_messages(messages, [], max_tokens=budget, meter=self.meter)
        self.assertEqual(fitted, self.head + fold_turn(old[0]) + old[1] + old[2] + current)
        self.assertEqual(fold_turn(old[0]), [old[0][0], old[0][-1]])
        self.assertEqual((fit["status"], fit["folded_turns"], fit["dropped_turns"]),
                         ("folded", 1, 0))
        self.assertEqual(fit["tokens"], self.total(fitted))
        self.assertLessEqual(fit["tokens"], budget)

    def test_turns_without_tools_are_not_counted_as_folded(self):
        messages, current, old = conversation([0, 1000])
        fitted, fit = fit_messages(
            messages, [], max_tokens=self.total(messages) - 500, meter=self.meter
        )
        self.assertEqual(fitted, self.head + old[0] + fold_turn(old[1]) + current)
        self.assertEqual(fit["folded_turns"], 1)

    def test_drops_oldest_turns_after_folding_all(self):
        messages, current, old = conversation([1000, 1000, 1000])
        folded = [fold_turn(turn) for turn in old]
        budget = self.total(self.head + folded[1] + folded[2] + current)
        fitted, fit = fit_messages(messages, [], max_tokens=budget, meter=self.meter)
        self.assertEqual(fitted, self.head + folded[1] + folded[2] + current)
        self.assertEqual((fit["status"], fit["folded_turns"], fit["dropped_turns"]),
                         ("dropped_turns", 2, 1))

    def test_current_turn_is_never_modified(self):
        messages, current, _ = conversation([3000, 3000, 3000])
        for budget in (self.total(messages) - 1, self.total(self.head + current)):
            fitted, _ = fit_messages(messages, [], max_tokens=budget, meter=self.meter)
            self.assertEqual(fitted[-len(current):], current)
            self.assertEqual(fitted[0], self.head[0])

    def test_current_turn_over_budget_drops_the_sample(self):
        messages, current, _ = conversation([1000])
        fitted, fit = fit_messages(
            messages, [], max_tokens=self.total(self.head + current) - 1, meter=self.meter
        )
        self.assertIsNone(fitted)
        self.assertEqual(fit["status"], "current_turn_over_budget")

    def test_char_estimate_without_tokenizer(self):
        meter = LengthMeter()
        messages, _, _ = conversation([1000])
        self.assertEqual(meter.method, "chars")
        self.assertEqual(meter.total(messages, []), math.ceil(approx_message_chars(messages, []) / 1.6))
        self.assertIsNone(meter.completion_problem(messages, []))


def history_call(**extra) -> dict:
    """A second-step call: history holds a narrated tool call and its result."""
    tool_call = {"id": "c1", "type": "function",
                 "function": {"name": "read_paper", "arguments": '{"paper": "1"}'}}
    return {
        "call_index": 1,
        "turn_index": 0,
        "model": "m",
        "status": "completed",
        "request": {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "我先读一下", "tool_calls": [tool_call]},
                {"role": "tool", "tool_call_id": "c1", "name": "read_paper", "content": "paper"},
            ],
            "tools": [],
        },
        "response": {"text": "再读一段", "tool_calls": [
            {"id": "c2", "name": "read_paper", "input": {"paper": "1", "offset": 4000}}]},
        **extra,
    }


class SampleTests(unittest.TestCase):
    def convert(self, call, **kwargs):
        return call_to_sample(call, session_id="s", source="x", include_thinking=False, **kwargs)

    def test_tool_call_narration_cleared_in_history_and_target(self):
        sample = self.convert(history_call())
        assistants = [m for m in sample["messages"] if m["role"] == "assistant"]
        self.assertEqual([m["content"] for m in assistants], ["", ""])
        self.assertTrue(all(m["tool_calls"] for m in assistants))
        kept = self.convert(history_call(), keep_tool_call_text=True)
        self.assertEqual([m["content"] for m in kept["messages"] if m["role"] == "assistant"],
                         ["我先读一下", "再读一段"])

    def test_prompt_completion_record_splits_this_output(self):
        sample = self.convert(history_call())
        record = to_record(sample)
        self.assertNotIn("messages", record)
        self.assertEqual(record["prompt"] + record["completion"], sample["messages"])
        self.assertEqual(len(record["completion"]), 1)
        self.assertEqual(record["completion"][0]["role"], "assistant")
        for key in ("tools", "chat_template_kwargs", "fit", "session_id", "call_index"):
            self.assertIn(key, record)
        self.assertEqual(to_record(sample, "messages"), sample)

    def test_tokenizer_path_checks_prompt_prefix(self):
        dropped: Counter = Counter()
        ok = self.convert(history_call(), meter=LengthMeter(FakeTokenizer()), dropped=dropped)
        self.assertEqual(ok["fit"]["measured_by"], "tokenizer")
        bad = self.convert(history_call(), meter=LengthMeter(FakeTokenizer("<x>")), dropped=dropped)
        self.assertIsNone(bad)
        self.assertEqual(dropped, Counter({"prefix_mismatch": 1}))

    def test_drop_reasons_are_counted(self):
        dropped: Counter = Counter()
        empty = history_call(response={"text": "", "tool_calls": []})
        self.assertIsNone(self.convert(empty, dropped=dropped))
        self.assertIsNone(self.convert(history_call(), max_tokens=10, dropped=dropped))
        self.assertEqual(dropped, Counter({"empty_target": 1, "current_turn_over_budget": 1}))


def write_session(root: Path, name: str, calls: list[dict], collect_status: dict) -> Path:
    directory = root / f"constructed__{name}__{name[0] * 32}"
    directory.mkdir()
    (directory / "llm_calls.json").write_text(json.dumps(calls, ensure_ascii=False))
    (directory / "manifest.json").write_text(json.dumps({"collect_status": collect_status}))
    return directory


class MainTests(unittest.TestCase):
    def test_superseded_sessions_skipped_and_prompt_completion_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "in"
            root.mkdir()
            write_session(root, "a", [history_call()], {"state": "complete"})
            old = write_session(root, "b", [history_call()],
                                {"state": "incomplete", "superseded_by": "constructed__a"})
            self.assertEqual(session_skip_reason(old), "superseded")
            output = Path(tmp) / "out" / "train.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--input", str(root), "--output", str(output)])
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                manifest = json.loads(output.with_suffix(".manifest.json").read_text())
                main(["--input", str(root), "--output", str(output), "--include-superseded",
                      "--format", "messages"])
                legacy = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["completion"][0]["tool_calls"][0]["function"]["arguments"],
                         {"paper": "1", "offset": 4000})
        self.assertEqual(manifest["format"], "prompt_completion")
        self.assertEqual(manifest["max_tokens"], 16384)
        self.assertEqual(manifest["length_measured_by"], "chars")
        self.assertEqual(manifest["skipped_sessions"], {"superseded": [old.name]})
        self.assertEqual(manifest["fit"], {"unchanged": 1})
        self.assertEqual(len(legacy), 2)
        self.assertIn("messages", legacy[0])


if __name__ == "__main__":
    unittest.main()
