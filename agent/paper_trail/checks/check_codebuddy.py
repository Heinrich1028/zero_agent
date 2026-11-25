"""Offline checks for the CodeBuddy CLI backend (fake CLI runs; no model calls)."""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from uuid import uuid4
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from paper_trail import collect as collect_mod
from paper_trail.codebuddy import session as session_mod
from paper_trail.codebuddy import virtual_user as virtual_user_mod
from paper_trail.codebuddy.convert import (
    MISSING_RESULT,
    TranscriptBuilder,
    unwrap_tool_output,
)
from paper_trail.codebuddy.mcp_server import ROOT, TOOL_NAMES, redact, tool_schemas
from paper_trail.codebuddy.session import (
    DEFAULTS,
    CliRun,
    CodeBuddyError,
    CodeBuddySession,
    accept_turn,
    check_run,
    rebuild_from_raw,
    run_cli,
    teacher_command,
    user_command,
)
from paper_trail.dialogue import build_dialogue_chain
from paper_trail.runtime import conversation_view
from paper_trail.tools import PaperTools

if str(ROOT / "dataset") not in sys.path:
    sys.path.insert(0, str(ROOT / "dataset"))
from paper_trail_data.to_sft import call_to_sample, convert_session  # noqa: E402

MODEL = "deepseek-v4.1-flash"
TOOLS = tool_schemas(PaperTools(None))
SEARCH_TEXT = json.dumps(
    {"ok": True, "data": [{"id": "2602.08025", "title": "Memory Agents"}]},
    ensure_ascii=False,
    separators=(",", ":"),
)
META_TEXT = json.dumps(
    {"ok": True, "data": {"id": "2602.08025", "abstract": "长期记忆"}},
    ensure_ascii=False,
    separators=(",", ":"),
)


def wrap(text):
    # How the CLI stores an MCP result: the content array serialized as JSON text.
    return {"type": "text", "text": json.dumps([{"type": "text", "text": text}], ensure_ascii=False)}


def usage(prompt, completion, credit):
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "completion_thinking_tokens": 3,
        "prompt_cache_hit_tokens": 0,
        "credit": credit,
        "quota": {"percent": 1},
    }


def turn_items(
    tag="1",
    answer="推荐 2602.08025。",
    second_model=MODEL,
    drop_result=False,
    session_id="cli-session-1",
):
    req = f"req{tag}"

    def meta(step, raw=None, model=MODEL):
        data = {
            "conversationRequestId": req,
            "messageId": f"{req}-m{step}",
            "stepSeq": step,
            "model": model,
            "traceId": "trace",
        }
        if raw:
            data["rawUsage"] = raw
        return data

    items = [
        {"type": "message", "role": "user", "id": f"u{tag}", "timestamp": 1795507926000,
         "content": [{"type": "input_text", "text": "找记忆论文"}],
         "providerData": {"conversationRequestId": req}},
        {"type": "ai-title", "id": f"title{tag}", "aiTitle": "记忆论文"},
        {"type": "reasoning", "id": f"rs1{tag}", "timestamp": 1795507926100,
         "rawContent": [{"type": "reasoning_text", "text": "先搜索"}], "providerData": meta(1)},
        {"type": "message", "role": "assistant", "id": f"a1{tag}", "timestamp": 1795507926200,
         "content": [{"type": "output_text", "text": "我先查一下。"}], "providerData": meta(1)},
        {"type": "function_call", "id": f"fc1{tag}", "callId": f"call_1{tag}",
         "name": "mcp__papers__search_papers", "timestamp": 1795507926300,
         "arguments": json.dumps({"query": "agent memory", "limit": 3}), "providerData": meta(1)},
        {"type": "function_call", "id": f"fc2{tag}", "callId": f"call_2{tag}",
         "name": "mcp__papers__paper_metadata", "timestamp": 1795507926300,
         "arguments": json.dumps({"paper": "2602.08025"}),
         "providerData": meta(1, usage(900, 100, 0.1))},
        {"type": "function_call_result", "id": f"fr1{tag}", "callId": f"call_1{tag}",
         "name": "mcp__papers__search_papers", "status": "completed",
         "output": wrap(SEARCH_TEXT), "providerData": meta(1), "timestamp": 1795507926900},
        {"type": "function_call_result", "id": f"fr2{tag}", "callId": f"call_2{tag}",
         "name": "mcp__papers__paper_metadata", "status": "completed",
         "output": wrap(META_TEXT), "providerData": meta(1), "timestamp": 1795507926900},
        {"type": "reasoning", "id": f"rs2{tag}", "timestamp": 1795507927000,
         "rawContent": [{"type": "reasoning_text", "text": "整理"}],
         "providerData": meta(2, model=second_model)},
        {"type": "message", "role": "assistant", "id": f"a2{tag}", "timestamp": 1795507927100,
         "content": [{"type": "output_text", "text": answer}],
         "providerData": meta(2, usage(1500, 200, 0.3), model=second_model)},
        {"type": "summary", "id": f"s{tag}", "summary": "找记忆论文"},
        {"type": "result", "subtype": "success", "is_error": False, "result": answer,
         "session_id": session_id, "uuid": f"res{tag}"},
    ]
    if drop_result:
        items = [i for i in items if i.get("id") != f"fr2{tag}"]
    return items


def config(**overrides):
    return {**DEFAULTS, "model": MODEL, **overrides}


class ConvertChecks(unittest.TestCase):
    def build(self, *turns):
        builder = TranscriptBuilder("SYSTEM", TOOLS, expected_model=MODEL)
        summaries = [
            builder.add_turn(text, items, turn_index=index)
            for index, (text, items) in enumerate(turns)
        ]
        return builder, summaries

    def test_steps_become_llm_calls_in_original_format(self):
        builder, (summary,) = self.build(("找记忆论文", turn_items()))
        self.assertEqual(len(builder.llm_calls), 2)
        first, second = builder.llm_calls
        self.assertEqual(
            first["request"]["messages"],
            [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "找记忆论文"}],
        )
        self.assertEqual(first["request"]["tools"], TOOLS)
        self.assertEqual(
            first["response"]["tool_calls"],
            [
                {"id": "call_11", "name": "search_papers", "input": {"query": "agent memory", "limit": 3}},
                {"id": "call_21", "name": "paper_metadata", "input": {"paper": "2602.08025"}},
            ],
        )
        self.assertEqual(first["response"]["text"], "我先查一下。")
        self.assertEqual(first["response"]["thinking"], "先搜索")
        self.assertEqual(first["usage"]["input_tokens"], 900)
        roles = [m["role"] for m in second["request"]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "tool"])
        assistant = second["request"]["messages"][2]
        self.assertEqual(
            [c["function"]["name"] for c in assistant["tool_calls"]],
            ["search_papers", "paper_metadata"],
        )
        self.assertEqual(second["request"]["messages"][3]["content"], SEARCH_TEXT)
        self.assertEqual(second["request"]["messages"][4]["content"], META_TEXT)
        self.assertEqual(summary["answer"], "推荐 2602.08025。")
        self.assertEqual(summary["tool_calls"], 2)
        self.assertEqual(summary["model_mismatch_steps"], 0)
        self.assertEqual(summary["missing_tool_results"], 0)

    def test_model_mismatch_and_missing_results_are_flagged(self):
        builder, (summary,) = self.build(
            ("找记忆论文", turn_items(second_model="hy4-flash-free", drop_result=True))
        )
        self.assertEqual(summary["model_mismatch_steps"], 1)
        self.assertTrue(builder.llm_calls[1]["model_mismatch"])
        self.assertEqual(summary["missing_tool_results"], 1)
        self.assertEqual(builder.llm_calls[1]["request"]["messages"][4]["content"], MISSING_RESULT)
        self.assertEqual([c["status"] for c in builder.llm_calls], ["completed", "completed"])
        self.assertIsNone(builder.llm_calls[0]["exclude_reason"])
        self.assertEqual(
            builder.llm_calls[1]["exclude_reason"], "missing_tool_result_in_context,model_mismatch"
        )

    def test_missing_result_taints_later_turns_and_to_sft_skips_them(self):
        builder, _ = self.build(
            ("找记忆论文", turn_items("1", drop_result=True)),
            ("再找一篇", turn_items("2", answer="第二轮回答")),
        )
        reasons = [c["exclude_reason"] for c in builder.llm_calls]
        self.assertEqual(reasons[0], None)
        self.assertEqual(set(reasons[1:]), {"missing_tool_result_in_context"})
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / ("constructed__p__" + "c" * 32)
            directory.mkdir()
            (directory / "llm_calls.json").write_text(json.dumps(builder.llm_calls))
            skipped = Counter()
            samples = convert_session(
                directory, include_thinking=False, prompt_versions=None, skipped=skipped
            )
        self.assertEqual([s["call_index"] for s in samples], [0])
        self.assertEqual(skipped, Counter({"missing_tool_result_in_context": 3}))

    def test_resume_replay_is_deduplicated(self):
        first = turn_items("1")
        builder, (_, second) = self.build(
            ("找记忆论文", first), ("再找一篇", first + turn_items("2", answer="第二轮回答"))
        )
        self.assertEqual(second["model_calls"], 2)
        self.assertEqual(len(builder.llm_calls), 4)
        self.assertEqual(second["answer"], "第二轮回答")
        self.assertEqual(sum(m["role"] == "user" for m in builder.trajectory), 2)

    def test_to_sft_accepts_converted_calls(self):
        builder, _ = self.build(("找记忆论文", turn_items()))
        for call in builder.llm_calls:
            sample = call_to_sample(
                call, session_id="s", source="check", include_thinking=False, max_tokens=65536
            )
            self.assertIsNotNone(sample)
            self.assertEqual(sample["messages"][-1]["role"], "assistant")
            self.assertEqual([t["function"]["name"] for t in sample["tools"]], list(TOOL_NAMES))
            self.assertFalse(any("reasoning_content" in m for m in sample["messages"]))
        last = call_to_sample(
            builder.llm_calls[1], session_id="s", source="check", include_thinking=False
        )
        tool_messages = [m for m in last["messages"] if m["role"] == "tool"]
        self.assertEqual(tool_messages[0]["content"], SEARCH_TEXT)

    def test_trajectory_feeds_conversation_view_and_dialogue_chain(self):
        builder, _ = self.build(("找记忆论文", turn_items()))
        manifest = {"session_id": "s", "turn_usage": [{"model_calls": 2}]}
        view = conversation_view(manifest, builder.trajectory)
        self.assertEqual([m["role"] for m in view["messages"]], ["user", "assistant", "assistant"])
        self.assertEqual(
            [(t["name"], t["state"]) for t in view["tools"]],
            [("search_papers", "completed"), ("paper_metadata", "completed")],
        )
        chain = build_dialogue_chain(
            session_id="s", trajectory=builder.trajectory, llm_calls=builder.llm_calls,
            persona=None, moves=["open"], manifest=manifest,
        )
        self.assertEqual(chain["turn_count"], 1)
        self.assertEqual(len(chain["turns"][0]["llm_calls"]), 2)
        self.assertTrue(chain["turns"][0]["assistant"]["thinking_present"])

    def test_unwrap_variants(self):
        self.assertEqual(unwrap_tool_output(wrap("abc")), "abc")
        self.assertEqual(unwrap_tool_output({"type": "text", "text": "plain"}), "plain")
        self.assertEqual(unwrap_tool_output([{"type": "text", "text": "x"}]), "x")
        self.assertEqual(unwrap_tool_output('{"ok":false}'), '{"ok":false}')


class CommandAndErrorChecks(unittest.TestCase):
    def test_teacher_and_user_commands(self):
        command = teacher_command(config(), prompt_file=Path("/w/p.txt"), mcp_file=Path("/w/m.json"))
        self.assertEqual(command[command.index("--tools") + 1], "")
        self.assertEqual(command[command.index("--allowedTools") + 1], "mcp__papers")
        self.assertIn("--strict-mcp-config", command)
        self.assertNotIn("--no-session-persistence", command)
        self.assertNotIn("--resume", command)
        settings = json.loads(command[command.index("--settings") + 1])
        self.assertEqual(settings["variantModels"], {"reasoning": MODEL, "lite": MODEL})
        resumed = teacher_command(
            config(), prompt_file=Path("/w/p.txt"), mcp_file=Path("/w/m.json"), resume="abc"
        )
        self.assertEqual(resumed[-2:], ["--resume", "abc"])
        user = user_command(config(), prompt_file=Path("/w/u.txt"))
        self.assertIn("--no-session-persistence", user)
        self.assertNotIn("--mcp-config", user)

    def test_check_run_reports_login_quota_and_timeout(self):
        login = [
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": "Authentication required. Please use /login"}]},
            {"type": "result", "subtype": "error_during_execution", "is_error": True},
        ]
        with self.assertRaisesRegex(CodeBuddyError, "未登录"):
            check_run(CliRun(1, "", "", 0.1), login, 10)
        quota = [{"type": "result", "subtype": "error", "is_error": True, "result": "积分不足"}]
        with self.assertRaises(CodeBuddyError) as caught:
            check_run(CliRun(1, "", "", 0.1), quota, 10)
        self.assertTrue(collect_mod.is_quota_error(caught.exception))
        with self.assertRaisesRegex(CodeBuddyError, "超时"):
            check_run(CliRun(None, "", "", 10, timed_out=True), [], 10)
        ok = check_run(CliRun(0, "", "", 0.1), turn_items(), 10)
        self.assertEqual(ok["session_id"], "cli-session-1")

    def test_redact_covers_codebuddy_tokens_and_bearer(self):
        env = {"CODEBUDDY_AUTH_TOKEN": "cb_token_value_123", "LLM_API_KEY": "EMPTY"}
        with patch.dict(os.environ, env):
            text = redact(
                'auth cb_token_value_123 | Authorization: Bearer abcdefghij123 | '
                '{"api_key": "sk-1234567890"} | EMPTY'
            )
        self.assertNotIn("cb_token_value_123", text)
        self.assertNotIn("abcdefghij123", text)
        self.assertNotIn("sk-1234567890", text)
        self.assertIn("EMPTY", text)


class RunCliChecks(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_kills_the_whole_process_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            # The parent starts a child that inherits stdout/stderr, then both sleep.
            script = (
                "import subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
                "time.sleep(60)\n"
            )
            started = time.monotonic()
            run = await run_cli(
                [sys.executable, "-c", script], stdin_text="", cwd=Path(tmp),
                env=dict(os.environ), timeout=2,
            )
            elapsed = time.monotonic() - started
            self.assertTrue(run.timed_out)
            self.assertLess(elapsed, 2 + session_mod.KILL_GRACE_SECONDS)
            child = int(pid_file.read_text())
            for _ in range(50):
                try:
                    os.kill(child, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                self.fail("grandchild process survived the timeout")

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    async def test_large_output_survives_immediate_exit(self):
        # Node writes to pipes asynchronously on macOS; exiting right after a large
        # write used to cut the CLI's JSON at exactly 64 KiB.
        script = "process.stdout.write('x'.repeat(800000)); process.exit(0)"
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(3):
                run = await run_cli(
                    ["node", "-e", script], stdin_text="", cwd=Path(tmp),
                    env=dict(os.environ), timeout=30,
                )
                self.assertEqual(len(run.stdout), 800000)
                self.assertEqual(run.returncode, 0)

    async def test_stdin_reaches_the_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = await run_cli(
                [sys.executable, "-c", "import sys; print(sys.stdin.read()[::-1])"],
                stdin_text="小埋你好", cwd=Path(tmp), env=dict(os.environ), timeout=30,
            )
        self.assertEqual(run.stdout.strip(), "好你埋小")


class TruncatedOutputChecks(unittest.TestCase):
    def test_truncated_json_is_reported_as_incomplete_output(self):
        full = json.dumps(turn_items())
        cut = full[:200]
        with self.assertRaisesRegex(CodeBuddyError, "输出不完整") as caught:
            accept_turn(CliRun(0, cut, "", 0.1), 10, None)
        self.assertIn(f"{len(cut.encode())} 字节", str(caught.exception))
        with self.assertRaisesRegex(CodeBuddyError, "没有输出"):
            accept_turn(CliRun(0, "", "", 0.1), 10, None)
        items, session_id = accept_turn(CliRun(0, full, "", 0.1), 10, None)
        self.assertEqual(session_id, "cli-session-1")
        self.assertTrue(items)


class FakeCli:
    """Stand-in for run_cli: returns queued outputs and records commands."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    async def __call__(self, command, *, stdin_text, cwd, env, timeout):
        self.calls.append({"command": command, "stdin": stdin_text, "cwd": cwd, "env": env})
        output = self.outputs.pop(0)
        return CliRun(0, output if isinstance(output, str) else json.dumps(output), "", 0.5)


def result_only(text):
    return [{"type": "result", "subtype": "success", "is_error": False, "result": text}]


class SessionChecks(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.projects = self.root / "projects"
        self.projects.mkdir()

    async def asyncTearDown(self):
        self.tmp.cleanup()

    def session_dir(self, sid="0" * 32):
        return self.root / "constructed_codebuddy" / f"constructed__persona__{sid}"

    async def test_chat_writes_session_files_and_resumes(self):
        fake = FakeCli([turn_items("1"), turn_items("2", answer="第二轮回答")])
        with patch.object(session_mod, "run_cli", fake), patch.object(session_mod, "CLI_PROJECTS", self.projects):
            session = CodeBuddySession(config(), session_id="0" * 32, directory=self.session_dir())
            cli_project = self.projects / ("private-var-" + session.workdir.name)
            cli_project.mkdir()
            self.assertEqual(await session.chat("找记忆论文"), "推荐 2602.08025。")
            self.assertEqual(await session.chat("再找一篇"), "第二轮回答")
            workdir = session.workdir
            await session.close()

        self.assertNotIn("--resume", fake.calls[0]["command"])
        self.assertEqual(fake.calls[1]["command"][-2:], ["--resume", "cli-session-1"])
        self.assertEqual(fake.calls[0]["stdin"], "找记忆论文")
        self.assertEqual(fake.calls[0]["env"]["CODEBUDDY_DISABLE_AUTO_MEMORY"], "1")
        self.assertFalse(Path(fake.calls[0]["cwd"]).is_relative_to(ROOT))
        self.assertFalse(workdir.exists())
        self.assertFalse(cli_project.exists())

        directory = self.session_dir()
        manifest = json.loads((directory / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["backend"], "codebuddy-cli")
        self.assertEqual(manifest["cli_session_id"], "cli-session-1")
        self.assertEqual(manifest["session_usage"]["turns"], 2)
        self.assertEqual(manifest["session_usage"]["credit"], 0.8)
        self.assertEqual(manifest["model_mismatch_steps"], 0)
        llm_calls = json.loads((directory / "llm_calls.json").read_text())
        self.assertEqual([c["turn_index"] for c in llm_calls], [0, 0, 1, 1])
        self.assertTrue(llm_calls[0]["request"]["messages"][0]["content"].startswith("当前日期（UTC）："))
        chain = json.loads((directory / "dialogue_chain.json").read_text())
        self.assertEqual(chain["turn_count"], 2)
        conversation = json.loads((directory / "conversation.json").read_text())
        self.assertEqual(len(conversation["tools"]), 4)
        raw = (directory / "raw" / "teacher_calls.jsonl").read_text().splitlines()
        self.assertEqual(len(raw), 2)

        rebuilt = rebuild_from_raw(
            directory / "raw" / "teacher_calls.jsonl",
            llm_calls[0]["request"]["messages"][0]["content"],
            TOOLS,
            MODEL,
        )
        self.assertEqual(rebuilt.llm_calls, llm_calls)
        self.assertEqual(rebuilt.trajectory, json.loads((directory / "trajectory.json").read_text()))

    async def test_failed_turn_keeps_user_text_but_no_training_target(self):
        login = [
            {"type": "message", "role": "assistant", "id": "x",
             "content": [{"type": "output_text", "text": "Authentication required. Please use /login"}],
             "providerData": {"conversationRequestId": "r", "stepSeq": 1, "model": MODEL}},
            {"type": "result", "subtype": "error_during_execution", "is_error": True},
        ]
        fake = FakeCli([login])
        with patch.object(session_mod, "run_cli", fake), patch.object(session_mod, "CLI_PROJECTS", self.projects):
            session = CodeBuddySession(config(), session_id="1" * 32, directory=self.session_dir("1" * 32))
            events = [event async for event in session.stream_chat("你好")]
            await session.close()
        self.assertEqual(events[0]["type"], "error")
        self.assertIn("未登录", events[0]["message"])
        directory = self.session_dir("1" * 32)
        self.assertEqual(json.loads((directory / "llm_calls.json").read_text()), [])
        trajectory = json.loads((directory / "trajectory.json").read_text())
        self.assertEqual([m["role"] for m in trajectory], ["user"])
        self.assertEqual(json.loads((directory / "manifest.json").read_text())["status"], "failed")

    async def test_missing_or_changed_session_id_fails_the_turn(self):
        no_id = turn_items("1", session_id=None)
        changed = turn_items("2", answer="新会话里的回答", session_id="cli-session-2")
        fake = FakeCli([turn_items("1"), changed])
        with patch.object(session_mod, "run_cli", fake), patch.object(session_mod, "CLI_PROJECTS", self.projects):
            session = CodeBuddySession(config(), session_id="2" * 32, directory=self.session_dir("2" * 32))
            await session.chat("找记忆论文")
            with self.assertRaisesRegex(CodeBuddyError, "续聊失败"):
                await session.chat("再找一篇")
            await session.close()

            first = CodeBuddySession(config(), session_id="3" * 32, directory=self.session_dir("3" * 32))
            fake.outputs = [no_id]
            with self.assertRaisesRegex(CodeBuddyError, "session_id"):
                await first.chat("找记忆论文")
            await first.close()

        calls = json.loads((self.session_dir("2" * 32) / "llm_calls.json").read_text())
        self.assertEqual([c["turn_index"] for c in calls], [0, 0])
        manifest = json.loads((self.session_dir("2" * 32) / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["cli_session_id"], "cli-session-1")
        self.assertEqual(json.loads((self.session_dir("3" * 32) / "llm_calls.json").read_text()), [])

    async def test_rebuild_applies_live_checks_to_failed_records(self):
        login = [
            {"type": "message", "role": "assistant", "id": "x",
             "content": [{"type": "output_text", "text": "Authentication required. Please use /login"}],
             "providerData": {"conversationRequestId": "r", "stepSeq": 1, "model": MODEL}},
            {"type": "result", "subtype": "error_during_execution", "is_error": True,
             "session_id": "cli-session-1"},
        ]
        fake = FakeCli([turn_items("1"), login])
        with patch.object(session_mod, "run_cli", fake), patch.object(session_mod, "CLI_PROJECTS", self.projects):
            session = CodeBuddySession(config(), session_id="4" * 32, directory=self.session_dir("4" * 32))
            await session.chat("找记忆论文")
            with self.assertRaises(CodeBuddyError):
                await session.chat("再找一篇")
            await session.close()
        directory = self.session_dir("4" * 32)
        llm_calls = json.loads((directory / "llm_calls.json").read_text())
        rebuilt = rebuild_from_raw(
            directory / "raw" / "teacher_calls.jsonl",
            llm_calls[0]["request"]["messages"][0]["content"],
            TOOLS,
            MODEL,
        )
        self.assertEqual(rebuilt.llm_calls, llm_calls)
        self.assertEqual(rebuilt.trajectory, json.loads((directory / "trajectory.json").read_text()))
        self.assertFalse(
            any("Authentication" in (c["response"]["text"] or "") for c in rebuilt.llm_calls)
        )

    async def test_virtual_user_reuses_rewrite_rule(self):
        persona = collect_mod.personas_mod.sample_batch(1, seed=7, max_turns=2)[0]
        long_text = "我想" + "了解记忆" * 30
        fake = FakeCli([result_only(long_text), result_only("记忆那块有点乱")])
        with patch.object(virtual_user_mod, "run_cli", fake):
            workdir = self.root / "work"
            workdir.mkdir()
            user = virtual_user_mod.CodeBuddyVirtualUser(
                persona, config(), workdir, self.root / "raw" / "virtual_user_calls.jsonl"
            )
            text = await user.next_utterance("open")
        self.assertEqual(text, "记忆那块有点乱")
        self.assertEqual(len(user.calls), 2)
        self.assertIn("你上一版写的是", fake.calls[1]["stdin"])
        self.assertIn("--no-session-persistence", fake.calls[0]["command"])
        self.assertEqual(user.dialogue_history, [{"role": "user", "content": "记忆那块有点乱"}])
        self.assertEqual(
            len((self.root / "raw" / "virtual_user_calls.jsonl").read_text().splitlines()), 2
        )

    async def test_collect_one_with_codebuddy_backend(self):
        persona = collect_mod.personas_mod.sample_batch(1, seed=3, max_turns=2)[0]
        teacher = FakeCli([turn_items("1"), turn_items("2", answer="第二轮回答")])
        user = FakeCli([result_only("最近记忆论文有啥"), result_only("第二篇呢")])
        with patch.object(session_mod, "run_cli", teacher), \
                patch.object(virtual_user_mod, "run_cli", user), \
                patch.object(session_mod, "CLI_PROJECTS", self.projects):
            result = await collect_mod.collect_one(
                persona, config=config(), backend="codebuddy",
                directory_root=self.root / "constructed_codebuddy",
            )
        self.assertEqual(result["backend"], "codebuddy")
        self.assertEqual(result["storage_kind"], "constructed_codebuddy")
        directory = Path(result["directory"])
        self.assertTrue(directory.name.startswith("constructed__"))
        chain = json.loads((directory / "dialogue_chain.json").read_text())
        self.assertEqual([t["user"]["text"] for t in chain["turns"]], ["最近记忆论文有啥", "第二篇呢"])
        self.assertEqual(
            len(json.loads((directory / "virtual_user_calls.json").read_text())), 2
        )
        self.assertTrue((directory / "persona.json").is_file())
        status = json.loads((directory / "manifest.json").read_text())["collect_status"]
        self.assertEqual(status["state"], "complete")
        self.assertEqual((status["turns_done"], status["turns_planned"]), (2, 2))
        self.assertTrue(collect_mod.session_is_complete(directory))

    async def test_collect_one_marks_failed_and_interrupted_sessions(self):
        persona = collect_mod.personas_mod.sample_batch(1, seed=3, max_turns=3)[0]
        root = self.root / "constructed_codebuddy"
        teacher = FakeCli([turn_items("1"), "[{\"type\": \"message\""])
        user = FakeCli([result_only("最近记忆论文有啥"), result_only("第二篇呢")])
        with patch.object(session_mod, "run_cli", teacher), \
                patch.object(virtual_user_mod, "run_cli", user), \
                patch.object(session_mod, "CLI_PROJECTS", self.projects):
            with self.assertRaisesRegex(RuntimeError, "输出不完整") as caught:
                await collect_mod.collect_one(
                    persona, config=config(), backend="codebuddy", directory_root=root
                )
        failed = Path(caught.exception.session_directory)
        status = json.loads((failed / "manifest.json").read_text())["collect_status"]
        self.assertEqual((status["state"], status["turns_done"], status["turns_planned"]), ("failed", 1, 3))
        self.assertFalse(collect_mod.session_is_complete(failed))
        self.assertEqual(len(json.loads((failed / "virtual_user_calls.json").read_text())), 2)

        async def hang(*args, **kwargs):
            await asyncio.sleep(30)

        user = FakeCli([result_only("最近记忆论文有啥")])
        with patch.object(session_mod, "run_cli", hang), \
                patch.object(virtual_user_mod, "run_cli", user), \
                patch.object(session_mod, "CLI_PROJECTS", self.projects):
            task = asyncio.ensure_future(
                collect_mod.collect_one(persona, config=config(), backend="codebuddy", directory_root=root)
            )
            await asyncio.sleep(0.2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        interrupted = [d for d in root.iterdir() if d != failed]
        self.assertEqual(len(interrupted), 1)
        status = json.loads((interrupted[0] / "manifest.json").read_text())["collect_status"]
        self.assertEqual((status["state"], status["turns_done"]), ("interrupted", 0))

    def test_legacy_sessions_need_every_planned_turn(self):
        directory = self.root / "constructed__p__legacy"
        directory.mkdir()
        (directory / "persona.json").write_text(json.dumps({"id": "p", "max_turns": 12}))
        for turns, expected in ((10, False), (12, True)):
            manifest = {"status": "completed", "turn_usage": [{"complete": True}] * turns}
            (directory / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(collect_mod.session_is_complete(directory), expected)


class FakeCollector:
    """Stand-in for collect_one: writes a minimal session directory per attempt.

    plan maps persona id -> queued outcomes ("ok", "fail", "login", "hang");
    personas without a plan succeed.
    """

    def __init__(self, root: Path, plan: dict | None = None):
        self.root = root
        self.plan = {key: list(value) for key, value in (plan or {}).items()}
        self.calls: list[str] = []

    async def __call__(self, persona, *, config, cache, on_turn_done, backend, extra_manifest):
        persona = collect_mod.normalize_persona(persona)
        self.calls.append(persona["id"])
        outcome = (self.plan.get(persona["id"]) or ["ok"]).pop(0)
        directory = self.root / collect_mod.constructed_dirname(persona["id"], uuid4().hex)
        directory.mkdir(parents=True)
        (directory / "persona.json").write_text(json.dumps(persona, ensure_ascii=False))

        def save(state, error=None):
            manifest = {**extra_manifest, "collect_status": {"state": state, "error": error}}
            (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))

        try:
            if outcome == "hang":
                await asyncio.sleep(30)
            if outcome in ("fail", "login"):
                message = "模型调用失败：CodeBuddy CLI 输出不完整" if outcome == "fail" else (
                    "模型调用失败：CodeBuddy CLI 未登录：请先在终端运行 codebuddy 并完成登录。"
                )
                exc = RuntimeError(message)
                exc.session_directory = str(directory)
                save("failed", message)
                raise exc
        except asyncio.CancelledError:
            save("interrupted")
            raise
        save("complete")
        for index, move in enumerate(persona["jump_plan"], start=1):
            on_turn_done(persona, index, move)
        return {"session_id": directory.name[-32:], "directory": str(directory),
                "persona_id": persona["id"], "turns": persona["max_turns"]}


class CollectBatchChecks(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.storage = self.root / "constructed_codebuddy"
        self.storage.mkdir()
        self.personas = [
            collect_mod.normalize_persona(p)
            for p in collect_mod.personas_mod.sample_batch(4, seed=11, max_turns=2)
        ]
        self.ids = [p["id"] for p in self.personas]

    async def asyncTearDown(self):
        self.tmp.cleanup()

    async def run_batch(self, fake, **kwargs):
        with patch.object(collect_mod, "collect_one", fake), \
                patch.object(collect_mod, "data_root", lambda: self.root), \
                patch.object(session_mod, "codebuddy_root", lambda: self.storage), \
                patch.object(session_mod, "load_codebuddy_settings", lambda: config()), \
                patch.object(session_mod, "cli_version", lambda cfg: "test"):
            return await collect_mod.collect_batch(
                count=4, seed=11, max_turns=2, backend="codebuddy", **kwargs
            )

    def summary(self):
        version = collect_mod.personas_mod.VIRTUAL_USER_PROMPT_VERSION
        path = self.root / "collections" / "codebuddy" / f"batch-11-{version}.json"
        return json.loads(path.read_text())

    async def test_failed_session_is_retried_and_does_not_stop_the_batch(self):
        fake = FakeCollector(self.storage, {self.ids[1]: ["fail", "ok"], self.ids[2]: ["fail", "fail"]})
        results = await self.run_batch(fake, concurrency=1, retries=1)
        self.assertEqual(
            [r["status"] for r in results], ["complete", "complete", "failed", "complete"]
        )
        self.assertEqual(fake.calls.count(self.ids[2]), 2)
        summary = self.summary()
        self.assertEqual(summary["complete"], 3)
        self.assertEqual(len(summary["results"][2]["attempts"]), 2)
        self.assertTrue(summary["results"][2]["attempts"][0]["directory"])

    async def test_rerun_only_fills_missing_sessions(self):
        first = FakeCollector(self.storage, {self.ids[2]: ["fail", "fail"]})
        await self.run_batch(first, concurrency=1, retries=1)
        second = FakeCollector(self.storage)
        results = await self.run_batch(second, concurrency=1, retries=1)
        self.assertEqual(second.calls, [self.ids[2]])
        self.assertEqual(
            [r["status"] for r in results], ["existing", "existing", "complete", "existing"]
        )
        replacement = Path(results[2]["directory"]).name
        old = [Path(p) for p in self.summary()["results"][2]["previous"]]
        self.assertEqual(len(old), 2)
        for directory in old:
            manifest = json.loads((directory / "manifest.json").read_text())
            self.assertEqual(manifest["collect_status"]["superseded_by"], replacement)
        third = FakeCollector(self.storage)
        await self.run_batch(third, concurrency=1)
        self.assertEqual(third.calls, [])
        no_resume = FakeCollector(self.storage)
        await self.run_batch(no_resume, concurrency=1, resume=False)
        self.assertEqual(len(no_resume.calls), 4)

    async def test_fatal_error_stops_batch_and_cancels_running_sessions(self):
        fake = FakeCollector(self.storage, {self.ids[0]: ["hang"], self.ids[1]: ["login"]})
        with self.assertRaisesRegex(RuntimeError, "未登录"):
            await self.run_batch(fake, concurrency=2, retries=1)
        self.assertEqual(fake.calls, self.ids[:2])
        statuses = [entry["status"] for entry in self.summary()["results"]]
        self.assertEqual(statuses, ["interrupted", "failed", "not_started", "not_started"])
        self.assertIn("未登录", self.summary()["stopped"])

    async def test_repeated_failures_stop_the_batch(self):
        fake = FakeCollector(self.storage, {pid: ["fail", "fail"] for pid in self.ids})
        with self.assertRaises(collect_mod.CollectionStopped):
            await self.run_batch(fake, concurrency=1, retries=1)
        self.assertEqual(len(fake.calls), collect_mod.MAX_CONSECUTIVE_FAILURES)


class MainChecks(unittest.TestCase):
    def test_batches_run_consecutive_seeds_and_report_gaps(self):
        seen = []

        async def fake_batch(**kwargs):
            seen.append((kwargs["seed"], kwargs["resume"], kwargs["retries"]))
            status = "failed" if kwargs["seed"] == 21 else "complete"
            return [{"persona_id": "p", "status": status}, {"persona_id": "q", "status": "existing"}]

        argv = ["--backend", "codebuddy", "--count", "2", "--seed", "20", "--batches", "3"]
        with patch.object(collect_mod, "collect_batch", fake_batch):
            self.assertEqual(collect_mod.main(argv), 3)
        self.assertEqual(seen, [(20, True, 1), (21, True, 1), (22, True, 1)])

        async def all_done(**kwargs):
            return [{"persona_id": "p", "status": "complete"}]

        with patch.object(collect_mod, "collect_batch", all_done):
            self.assertEqual(collect_mod.main(argv + ["--no-resume", "--retries", "0"]), 0)

        async def quota(**kwargs):
            raise collect_mod.QuotaExhausted("quota exhausted: 积分不足")

        with patch.object(collect_mod, "collect_batch", quota):
            self.assertEqual(collect_mod.main(argv), 2)

        async def login(**kwargs):
            raise RuntimeError("CodeBuddy CLI 未登录")

        with patch.object(collect_mod, "collect_batch", login):
            self.assertEqual(collect_mod.main(argv), 1)


if __name__ == "__main__":
    unittest.main()
