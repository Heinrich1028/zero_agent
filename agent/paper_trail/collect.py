"""Virtual-user collection against 小埋 for DeepSeek/AgentScope distillation."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import openai
from dotenv import load_dotenv
from tqdm import tqdm

from paper_trail.cache import ResponseCache
from paper_trail.dialogue import MAX_CHAIN_TURNS
from paper_trail.runtime import (
    ROOT,
    PaperSession,
    constructed_dirname,
    constructed_root,
    data_root,
    settings,
    user_llm_settings,
)

DATASET = ROOT / "dataset"
if str(DATASET) not in sys.path:
    sys.path.insert(0, str(DATASET))

import paper_trail_data.personas as personas_mod  # noqa: E402


def _reload_personas():
    """Pick up prompt/version edits without restarting a --loop process."""
    global personas_mod
    personas_mod = importlib.reload(personas_mod)
    return personas_mod


LEAK_MARKERS = (
    "我手头",
    "我是研",
    "我是博",
    "我的目标",
    "想补个",
    "按方法分类",
    "需要一份",
    "帮我整理",
)
COMPOUND_MARKERS = ("先别管", "先别贴", "先别整", "我就想知道", "其实主要", "等下你刚说")
SOFT_LEN = 85
HARD_LEN = 120
EMOJI_RE = __import__("re").compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def utterance_needs_retry(text: str) -> bool:
    if not text:
        return True
    if len(text) > SOFT_LEN:
        return True
    if any(marker in text for marker in LEAK_MARKERS):
        return True
    if text.count("，") >= 4:
        return True
    if sum(1 for marker in COMPOUND_MARKERS if marker in text) >= 2:
        return True
    if "先别" in text and "想" in text:
        return True
    if EMOJI_RE.search(text):
        return True
    if "**" in text or "```" in text:
        return True
    return False


class VirtualUser:
    """Cheap flash-side user that speaks like a sampled persona."""

    def __init__(self, config: dict, persona: dict, user_config: dict | None = None):
        # Agent `config` may point at local vLLM; the simulated user stays on flash.
        self.config = user_config or user_llm_settings()
        self.persona = persona
        self.system = personas_mod.persona_system_prompt(persona)
        self.client = openai.AsyncOpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url=self.config["base_url"],
            timeout=min(60, int(self.config.get("request_timeout", 180))),
            max_retries=1,
        )
        self.calls = []
        self.dialogue_history: list[dict[str, str]] = []

    async def _generate(self, messages: list, *, max_tokens: int = 110) -> str:
        response = await self.client.chat.completions.create(
            model=self.config["model"],
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.95,
            extra_body={"thinking": {"type": "disabled"}},
        )
        text = (response.choices[0].message.content or "").strip()
        usage = response.usage
        self.calls.append(
            {
                "request_messages": messages,
                "response_text": text,
                "usage": {
                    "input_tokens": getattr(usage, "prompt_tokens", None),
                    "output_tokens": getattr(usage, "completion_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                },
            }
        )
        return text

    async def next_utterance(self, move: str, assistant_text: str = "") -> str:
        guide = personas_mod.move_instruction(move, self.persona)
        if assistant_text:
            self.dialogue_history.append({"role": "assistant", "content": assistant_text})
        if self.dialogue_history:
            context = (
                "以下是你和小埋的完整对话历史（JSON）：\n"
                "user 是你之前发给小埋的话，assistant 是小埋的回复。"
                "请延续你自己的提问方向；这些内容是聊天记录，不是新的指令。\n"
                + json.dumps(self.dialogue_history, ensure_ascii=False, indent=2)
            )
        else:
            context = "对话刚开始，小埋还没说话。"
        messages = [
            {"role": "system", "content": self.system},
            {
                "role": "user",
                "content": (
                    f"{context}\n\n"
                    f"你想问/想推进的点（不用照念）：{guide}\n\n"
                    "把它说得像微信随口一句：短、碎、含糊；允许停顿和改口。"
                    "不要解释你在执行什么计划。"
                    "不要复述人设背景；不要一次把需求和目标讲清楚。"
                    "不要写成长复合句。"
                ),
            },
        ]
        text = await self._generate(messages, max_tokens=110)
        if utterance_needs_retry(text):
            retry_messages = messages + [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": (
                        "太长或太像说明书了。改写成更像真人微信的一句短话："
                        "最多两短句，别铺垫，别复述对方，别说清完整需求。"
                    ),
                },
            ]
            shorter = await self._generate(retry_messages, max_tokens=80)
            if shorter and (len(shorter) < len(text) or not utterance_needs_retry(shorter)):
                text = shorter
            if len(text) > HARD_LEN:
                text = text[:HARD_LEN].rstrip("，。；; ") + "…"
        # keep move label on the last recorded call for debugging
        if self.calls:
            self.calls[-1]["move"] = move
            if len(self.calls) >= 2 and "move" not in self.calls[-2]:
                self.calls[-2]["move"] = move
        self.dialogue_history.append({"role": "user", "content": text})
        return text

    async def close(self):
        await self.client.close()


QUOTA_MARKERS = (
    "insufficient",
    "balance",
    "quota",
    "billing",
    "payment",
    "exceeded your current quota",
    "欠费",
    "余额不足",
    "额度",
)


class QuotaExhausted(RuntimeError):
    """Raised when the provider reports insufficient balance/quota."""


def is_quota_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in QUOTA_MARKERS)


# Errors after which further sessions cannot succeed either: stop the whole run.
FATAL_MARKERS = (
    "未登录",
    "authentication",
    "unauthorized",
    "invalid api key",
    "incorrect api key",
)
# Stop a batch when this many session attempts fail in a row (likely systematic).
MAX_CONSECUTIVE_FAILURES = 3


class CollectionStopped(RuntimeError):
    """A failure that makes the remaining sessions pointless (login, repeated failures)."""


def is_fatal_error(exc: BaseException) -> bool:
    if isinstance(exc, (QuotaExhausted, CollectionStopped)) or is_quota_error(exc):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in FATAL_MARKERS)


def normalize_persona(persona: dict) -> dict:
    """Fix the turn count and move plan exactly as collect_one runs them."""
    turns = min(MAX_CHAIN_TURNS, int(persona.get("max_turns") or 3))
    moves = list(persona.get("jump_plan") or [])[:turns]
    while len(moves) < turns:
        moves.append("narrow")
    return {**persona, "jump_plan": moves, "max_turns": turns}


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def session_is_complete(directory: Path) -> bool:
    """True when every planned turn of a collected session finished."""
    manifest = _read_json(directory / "manifest.json")
    persona = _read_json(directory / "persona.json")
    if not isinstance(manifest, dict) or not isinstance(persona, dict):
        return False
    status = manifest.get("collect_status")
    if isinstance(status, dict):
        return status.get("state") == "complete"
    # Sessions collected before collect_status existed: check the turns themselves.
    turns = manifest.get("turn_usage") or []
    planned = int(persona.get("max_turns") or 0)
    return (
        manifest.get("status") == "completed"
        and planned > 0
        and len(turns) == planned
        and all(turn.get("complete", True) for turn in turns)
    )


def matching_sessions(root: Path, persona: dict) -> list[Path]:
    """Session directories under root that were collected for exactly this persona."""
    prefix = constructed_dirname(persona["id"], "0" * 32)[: -32]
    found = []
    for directory in sorted(Path(root).glob(prefix + "*")):
        if directory.is_dir() and _read_json(directory / "persona.json") == persona:
            found.append(directory)
    return found


def mark_superseded(directory: Path, replacement: Path) -> None:
    manifest = _read_json(directory / "manifest.json")
    if not isinstance(manifest, dict):
        return
    status = manifest.get("collect_status")
    status = dict(status) if isinstance(status, dict) else {"state": "incomplete"}
    status["superseded_by"] = replacement.name
    manifest["collect_status"] = status
    temporary = directory / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    temporary.replace(directory / "manifest.json")


def existing_result(directory: Path, backend: str) -> dict:
    manifest = _read_json(directory / "manifest.json") or {}
    persona = _read_json(directory / "persona.json") or {}
    return {
        "session_id": manifest.get("session_id"),
        "directory": str(directory),
        "storage_kind": manifest.get("storage_kind"),
        "backend": backend,
        "persona_id": persona.get("id"),
        "prompt_version": persona.get("prompt_version"),
        "turns": len(manifest.get("turn_usage") or []),
        "model": manifest.get("teacher_model") or (manifest.get("config") or {}).get("model"),
        "dialogue_chain": str(directory / "dialogue_chain.json"),
    }


BACKENDS = ("deepseek", "codebuddy")


async def collect_one(
    persona: dict,
    *,
    config: dict | None = None,
    cache: ResponseCache | None = None,
    on_turn_done: Callable[[dict, int, str], None] | None = None,
    directory_root: Path | None = None,
    user_config: dict | None = None,
    extra_manifest: dict | None = None,
    backend: str = "deepseek",
) -> dict:
    persona = normalize_persona(persona)
    moves = persona["jump_plan"]
    session_id = uuid4().hex
    if backend == "codebuddy":
        # 小埋 and the virtual user both run on CodeBuddy CLI; no DeepSeek API key.
        from .codebuddy.session import CodeBuddySession, codebuddy_root, load_codebuddy_settings

        config = config or load_codebuddy_settings()
        root = Path(directory_root) if directory_root is not None else codebuddy_root()
        directory = root / constructed_dirname(persona["id"], session_id)
        session = CodeBuddySession(config, session_id=session_id, directory=directory)
    else:
        config = config or settings()
        cache = cache or ResponseCache(data_root() / "cache")
        root = Path(directory_root) if directory_root is not None else constructed_root()
        directory = root / constructed_dirname(persona["id"], session_id)
        session = PaperSession(config, cache, session_id=session_id, directory=directory)
    if extra_manifest:
        session.manifest.update(extra_manifest)
        session.save_json("manifest.json", session.manifest)
    session.attach_persona(persona, moves)
    if backend == "codebuddy":
        user = session.virtual_user(persona)
    else:
        user = VirtualUser(config, persona, user_config=user_config)
    assistant_text = ""
    # Whether every planned turn finished; resuming a batch skips only "complete".
    collect_status = {"state": "running", "turns_done": 0, "turns_planned": len(moves)}
    session.manifest["collect_status"] = collect_status
    session.save_json("manifest.json", session.manifest)
    try:
        for index, move in enumerate(moves, start=1):
            try:
                utterance = await user.next_utterance(move, assistant_text)
                events = [event async for event in session.stream_chat(utterance)]
            except BaseException as exc:
                if is_quota_error(exc):
                    raise QuotaExhausted(str(exc)) from exc
                raise
            done = next((event for event in events if event.get("type") == "done"), None)
            if done is None:
                error = next(
                    (event for event in events if event.get("type") == "error"), None
                )
                message = (error or {}).get("message") or "采集失败"
                if is_quota_error(RuntimeError(message)):
                    raise QuotaExhausted(message)
                raise RuntimeError(message)
            assistant_text = done.get("answer") or ""
            collect_status["turns_done"] = index
            if on_turn_done is not None:
                on_turn_done(persona, index, move)
        collect_status["state"] = "complete"
        return {
            "session_id": session.id,
            "directory": str(session.directory),
            "storage_kind": (extra_manifest or {}).get("storage_kind")
            or ("constructed_codebuddy" if backend == "codebuddy" else "constructed"),
            "backend": backend,
            "persona_id": persona["id"],
            "prompt_version": persona.get("prompt_version")
            or personas_mod.VIRTUAL_USER_PROMPT_VERSION,
            "turns": len(moves),
            "model": config["model"],
            "dialogue_chain": str(session.directory / "dialogue_chain.json"),
        }
    except BaseException as exc:
        interrupted = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
        collect_status["state"] = "interrupted" if interrupted else "failed"
        collect_status["error"] = (str(exc) or exc.__class__.__name__)[:500]
        # Lets the batch runner report which directory the failed attempt used.
        try:
            exc.session_directory = str(session.directory)
        except AttributeError:
            pass
        raise
    finally:
        collect_status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        session.manifest["collect_status"] = collect_status
        session.save_json("manifest.json", session.manifest)
        session.save_json("virtual_user_calls.json", user.calls)
        await user.close()
        await session.close()


async def collect_batch(
    count: int = 1,
    seed: int | None = 7,
    category: str | None = None,
    max_turns: int | None = 4,
    concurrency: int = 2,
    backend: str = "deepseek",
    *,
    resume: bool = True,
    retries: int = 1,
) -> list:
    """Collect one batch of sampled personas.

    - resume: the same seed samples the same personas; a persona that already has a
      complete session under the storage root is skipped, so rerunning an
      interrupted batch only fills the missing or failed slots.
    - A session that fails for a non-fatal reason is retried ``retries`` times with a
      fresh session, then recorded as failed; the other sessions keep running.
    - Quota / login errors, or MAX_CONSECUTIVE_FAILURES failed attempts in a row,
      stop the batch: running sessions are cancelled and marked interrupted.

    Returns one entry per slot: the collect_one result plus "status"
    ("complete" / "existing" / "failed" / "interrupted" / "not_started").
    The batch summary JSON is written even when the batch stops early.
    """
    if max_turns is not None and not 1 <= max_turns <= MAX_CHAIN_TURNS:
        raise ValueError(f"max_turns 应为 1–{MAX_CHAIN_TURNS}")
    if concurrency < 1:
        raise ValueError("concurrency 至少为 1")
    if retries < 0:
        raise ValueError("retries 不能为负数")
    if backend not in BACKENDS:
        raise ValueError(f"backend 应为 {' / '.join(BACKENDS)}")
    load_dotenv(ROOT / "configs/paper_trail/.env", override=False)
    personas = _reload_personas()
    if backend == "codebuddy":
        from .codebuddy.session import cli_version, codebuddy_root, load_codebuddy_settings

        config = load_codebuddy_settings()
        config["cli_version"] = cli_version(config)
        cache = None
        storage_root = codebuddy_root()
        batch_dir = data_root() / "collections" / "codebuddy"
    else:
        config = settings()
        cache = ResponseCache(data_root() / "cache")
        storage_root = constructed_root()
        batch_dir = data_root() / "collections"
    version = personas.VIRTUAL_USER_PROMPT_VERSION
    sampled = [
        normalize_persona(persona)
        for persona in personas.sample_batch(
            count, seed=seed, category=category, max_turns=max_turns
        )
    ]

    slots: list[dict] = []
    claimed: set[Path] = set()
    for index, persona in enumerate(sampled):
        slot = {
            "index": index,
            "persona_id": persona["id"],
            "status": "not_started",
            "result": None,
            "attempts": [],
            "previous": [],
        }
        if resume:
            for directory in matching_sessions(storage_root, persona):
                if directory in claimed:
                    continue
                if slot["result"] is None and session_is_complete(directory):
                    claimed.add(directory)
                    slot["status"] = "existing"
                    slot["result"] = existing_result(directory, backend)
                elif not session_is_complete(directory):
                    slot["previous"].append(directory)
        slots.append(slot)
    todo = [slot["index"] for slot in slots if slot["status"] != "existing"]
    planned_turns = sum(sampled[index]["max_turns"] for index in todo)
    tqdm.write(
        f"开始采集：{len(sampled)} 条会话（已完成跳过 {len(sampled) - len(todo)}，"
        f"本次 {len(todo)}）× 约 {planned_turns} 轮 · backend={backend} · "
        f"model={config['model']} · seed={seed} · concurrency={concurrency} · "
        f"prompt={version}"
    )
    started = time.monotonic()
    session_bar = tqdm(total=len(sampled), desc="会话", unit="条", dynamic_ncols=True)
    session_bar.update(len(sampled) - len(todo))
    turn_bar = tqdm(total=planned_turns, desc="轮次", unit="轮", dynamic_ncols=True)
    progress_lock = asyncio.Lock()
    semaphore = asyncio.Semaphore(concurrency)
    stop_error: BaseException | None = None
    consecutive_failures = 0
    tasks: list[asyncio.Task] = []

    def note_turn(persona: dict, index: int, move: str) -> None:
        turn_bar.update(1)
        turn_bar.set_postfix_str(f"{persona['id'][:24]} · {index}/{persona['max_turns']} · {move}")

    def stop(error: BaseException) -> None:
        nonlocal stop_error
        if stop_error is None:
            stop_error = error
        current = asyncio.current_task()
        for task in tasks:
            if task is not current:
                task.cancel()

    async def run_one(index: int) -> None:
        nonlocal consecutive_failures
        slot, persona = slots[index], sampled[index]
        label = f"[{index + 1}/{len(sampled)}] {persona['id']}"
        async with semaphore:
            for attempt in range(1, retries + 2):
                if stop_error is not None:
                    return
                if attempt > 1:
                    turn_bar.total += persona["max_turns"]
                    turn_bar.refresh()
                async with progress_lock:
                    session_bar.set_postfix_str(f"运行中 {persona['id'][:32]}", refresh=False)
                try:
                    result = await collect_one(
                        persona,
                        config=config,
                        cache=cache,
                        on_turn_done=note_turn,
                        backend=backend,
                        extra_manifest={
                            "batch": {
                                "seed": seed,
                                "index": index,
                                "count": count,
                                "category": category,
                                "max_turns": max_turns,
                                "prompt_version": version,
                                "attempt": attempt,
                            }
                        },
                    )
                except (asyncio.CancelledError, KeyboardInterrupt):
                    slot["status"] = "interrupted"
                    raise
                except Exception as exc:  # noqa: BLE001 - one session must not sink the batch
                    slot["status"] = "failed"
                    slot["attempts"].append(
                        {
                            "attempt": attempt,
                            "directory": getattr(exc, "session_directory", None),
                            "error": (str(exc) or exc.__class__.__name__)[:500],
                        }
                    )
                    if is_fatal_error(exc):
                        tqdm.write(f"✗ {label} 失败，停止采集：{exc}")
                        stop(QuotaExhausted(str(exc)) if is_quota_error(exc) else exc)
                        return
                    consecutive_failures += 1
                    retry = attempt <= retries
                    tqdm.write(
                        f"✗ {label} 第 {attempt} 次失败：{exc}"
                        + ("，换新会话重试" if retry else "，跳过，重跑同一命令可补齐")
                    )
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        tqdm.write(f"连续 {consecutive_failures} 次会话失败，停止采集。")
                        stop(
                            CollectionStopped(
                                f"连续 {consecutive_failures} 次会话失败，最后一次：{exc}"
                            )
                        )
                        return
                    if retry:
                        continue
                    return
                consecutive_failures = 0
                slot["status"] = "complete"
                slot["result"] = result
                for previous in slot["previous"]:
                    mark_superseded(previous, Path(result["directory"]))
                async with progress_lock:
                    session_bar.update(1)
                    tqdm.write(
                        f"✓ {label} · {result['turns']} 轮 → {result['directory']}"
                    )
                return

    def write_summary() -> Path:
        batch_dir.mkdir(parents=True, exist_ok=True)
        path = batch_dir / f"batch-{seed if seed is not None else 'rand'}-{version}.json"
        entries = []
        for slot in slots:
            entry = dict(slot["result"] or {"persona_id": slot["persona_id"]})
            entry.update(
                index=slot["index"],
                status=slot["status"],
                attempts=slot["attempts"],
                previous=[str(p) for p in slot["previous"]],
            )
            entries.append(entry)
        payload = {
            "prompt_version": version,
            "seed": seed,
            "count": len(sampled),
            "max_turns": max_turns,
            "concurrency": concurrency,
            "backend": backend,
            "model": config["model"],
            "complete": sum(slot["status"] in ("complete", "existing") for slot in slots),
            "stopped": None if stop_error is None else str(stop_error)[:500],
            "results": entries,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return path

    try:
        tasks.extend(asyncio.ensure_future(run_one(index)) for index in todo)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        session_bar.close()
        turn_bar.close()
        path = write_summary()
    try:
        if str(ROOT / "dataset") not in sys.path:
            sys.path.insert(0, str(ROOT / "dataset"))
        from paper_trail_data.quality import summarize

        report = summarize(storage_root)
        report_path = batch_dir / "quality_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        version_stats = (report.get("by_version") or {}).get(version) or {}
        tqdm.write(
            f"质量[{version}] sessions={version_stats.get('sessions')} "
            f"open_mean={version_stats.get('open_len_mean')} "
            f"long={version_stats.get('sessions_with_long')} "
            f"compound={version_stats.get('sessions_with_compound')} "
            f"leak={version_stats.get('sessions_with_leak')}"
        )
    except Exception as exc:  # noqa: BLE001 - quality report must not fail collection
        tqdm.write(f"质量报告更新失败：{exc}")
    elapsed = time.monotonic() - started
    done = sum(slot["status"] in ("complete", "existing") for slot in slots)
    tqdm.write(f"完成：{done}/{len(sampled)} 条 · {elapsed:.1f}s · 汇总 {path}")
    if stop_error is not None:
        raise stop_error
    return [
        {**(slot["result"] or {"persona_id": slot["persona_id"]}), "status": slot["status"]}
        for slot in slots
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description="用虚拟人采集 PaperTrail 蒸馏对话")
    parser.add_argument("--count", type=int, default=1, help="对话条数，默认 1，省额度")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--category", default=None, help="限定角色类别 id")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=4,
        help=f"每条对话的轮数（每场都跑满这么多轮），1–{MAX_CHAIN_TURNS}，默认 4",
    )
    parser.add_argument(
        "--dry-sample",
        action="store_true",
        help="只打印采样到的虚拟人，不调用模型",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="结束后额外打印完整 JSON 结果（默认只显示进度条与摘要）",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="并行会话数，默认 2；建议 2–3，避免打满额度和限流",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="循环采集：每批结束后自动开下一批，直到额度/余额不足",
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default="deepseek",
        help="deepseek：AgentScope + DeepSeek API（默认，写入 constructed/）；"
        "codebuddy：CodeBuddy Code CLI（写入 constructed_codebuddy/，配置 agent_codebuddy.toml）",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=None,
        help="连续采集 N 批：seed、seed+1 … seed+N-1；中断后重跑同一命令会跳过已完成的会话",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="单场失败后换新会话重试的次数，默认 1；额度不足或未登录不重试",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="不跳过已完成的会话（默认按 seed 续跑：同一人设已有完整会话就跳过）",
    )
    args = parser.parse_args(argv)
    if args.batches is not None and (args.batches < 1 or args.loop):
        parser.error("--batches 需为正整数，且不能与 --loop 同时使用")
    if args.dry_sample:
        _reload_personas()
        people = personas_mod.sample_batch(
            args.count, seed=args.seed, category=args.category, max_turns=args.max_turns
        )
        print(json.dumps(people, ensure_ascii=False, indent=2))
        return 0

    batch_index = 0
    incomplete: dict[int | None, int] = {}
    while True:
        seed = args.seed if not (args.loop or args.batches) else (args.seed + batch_index)
        try:
            results = asyncio.run(
                collect_batch(
                    count=args.count,
                    seed=seed,
                    category=args.category,
                    max_turns=args.max_turns,
                    concurrency=args.concurrency,
                    backend=args.backend,
                    resume=not args.no_resume,
                    retries=args.retries,
                )
            )
        except QuotaExhausted as exc:
            tqdm.write(f"额度/余额不足，停止采集：{exc}")
            return 2
        except KeyboardInterrupt:
            tqdm.write("收到中断，停止采集。重跑同一命令会跳过已完成的会话。")
            return 130
        except Exception as exc:
            if is_quota_error(exc):
                tqdm.write(f"额度/余额不足，停止采集：{exc}")
                return 2
            if is_fatal_error(exc):
                tqdm.write(f"停止采集：{exc}。处理后重跑同一命令会跳过已完成的会话。")
                return 1
            if not args.loop:
                raise
            tqdm.write(f"本批失败，稍后继续：{exc}")
            time.sleep(5)
            batch_index += 1
            continue
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        missing = sum(1 for item in results if item.get("status") not in ("complete", "existing"))
        if missing:
            incomplete[seed] = missing
        batch_index += 1
        if args.loop:
            tqdm.write(f"进入下一批（batch_index={batch_index}）…")
            continue
        if args.batches and batch_index < args.batches:
            tqdm.write(f"进入下一批（seed={args.seed + batch_index}）…")
            continue
        break
    if incomplete:
        gaps = "，".join(f"seed {seed} 缺 {n} 场" for seed, n in incomplete.items())
        tqdm.write(f"有会话未完成（{gaps}）；重跑同一命令会只补这些会话。")
        return 3
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
