from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from cag_gateway.config import GatewayConfig
from cag_gateway.memory import MemoryEngine
from cag_gateway.store import (
    MAX_CHANNEL_ID_LEN,
    MAX_USER_ID_LEN,
    SQLiteMemoryStore,
    _ts_gt,
    sanitize_channel_id,
    sanitize_user_id,
    utc_now_iso,
)
from tests.fakes import FakeLlamaSlotClient


class _DreamOverrideFake(FakeLlamaSlotClient):
    def __init__(self, snapshot_dir: Path, dream_text: str) -> None:
        super().__init__(snapshot_dir)
        self._dream_text = dream_text

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        slot: int,
        cache_prompt: bool,
        max_tokens: int,
        temperature: float,
        extra_params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if slot == 1 and max_tokens > 1:
            return {"choices": [{"message": {"content": self._dream_text}}], "timings": {}}
        return await super().complete(
            messages,
            slot=slot,
            cache_prompt=cache_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_params=extra_params,
            timeout=timeout,
        )


def test_non_ascii_user_and_channel_ids_do_not_collide(tmp_path: Path) -> None:
    u_taro = sanitize_user_id("太郎")
    u_hanako = sanitize_user_id("花子")
    assert u_taro != u_hanako
    assert u_taro == sanitize_user_id("太郎")
    assert len(u_taro) <= MAX_USER_ID_LEN

    c_chat = sanitize_channel_id("雑談")
    c_dev = sanitize_channel_id("開発")
    assert c_chat is not None and c_dev is not None
    assert c_chat != c_dev
    assert len(c_chat) <= MAX_CHANNEL_ID_LEN

    mixed_a = sanitize_channel_id("team-開発")
    mixed_b = sanitize_channel_id("team-雑談")
    assert mixed_a != mixed_b

    long_ja_a = "あ" * 80 + "甲"
    long_ja_b = "あ" * 80 + "乙"
    assert sanitize_user_id(long_ja_a) != sanitize_user_id(long_ja_b)
    assert len(sanitize_user_id(long_ja_a)) <= MAX_USER_ID_LEN

    store = SQLiteMemoryStore(db_path=tmp_path / "m.db", snapshot_dir=tmp_path / "snap")
    store.append_facts("太郎", [{"key": "ペット", "value": "犬"}])
    store.append_facts("花子", [{"key": "ペット", "value": "猫"}])
    assert [b["value"] for b in store.get_buffer("太郎")] == ["犬"]
    assert [b["value"] for b in store.get_buffer("花子")] == ["猫"]


def test_microsecond_timestamp_orders_same_second_retract_and_newer_append(tmp_path: Path) -> None:
    ts1 = utc_now_iso()
    assert "." in ts1 and ts1.endswith("Z")
    assert _ts_gt("2026-12-06T12:00:00.000500Z", "2026-12-06T12:00:00.000100Z") is True
    assert _ts_gt("2026-12-06T12:00:00.000500Z", "2026-12-06T12:00:00Z") is True
    assert _ts_gt("2026-12-06T12:00:00Z", "2026-12-06T12:00:00.000500Z") is False
    assert _ts_gt("not-a-date-b", "not-a-date-a") is True

    store = SQLiteMemoryStore(db_path=tmp_path / "m.db", snapshot_dir=tmp_path / "snap")
    store.commit_dream_result("alice", {"ペット": "猫"}, [], trigger="init", mode="init", merged_buf_items=0)
    store.record_correction_flags(
        "alice",
        [{"key": "ペット", "action": "retract"}],
        created_at="2026-12-06T12:00:00.100000Z",
    )
    store.append_facts(
        "alice",
        [{"key": "ペット", "value": "犬"}],
        created_at="2026-12-06T12:00:00.200000Z",
    )
    buf = store.get_buffer("alice")
    new_base = {"ペット": "犬"}
    demoted: list[dict[str, str]] = []
    applied, skipped = store.resolve_flags_for_base("alice", new_base, buf, 30, demoted)
    assert new_base == {"ペット": "犬"}
    assert applied == []
    assert len(skipped) == 1 and skipped[0]["reason"] == "superseded_by_newer_append"


def test_commit_dream_with_flags_rolls_back_atomically_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SQLiteMemoryStore(db_path=tmp_path / "m.db", snapshot_dir=tmp_path / "snap")
    store.commit_dream_result("alice", {"ペット": "猫"}, [], trigger="init", mode="init", merged_buf_items=0)
    store.record_correction_flags(
        "alice",
        [{"key": "ペット", "action": "retract"}],
        created_at="2026-12-06T12:00:00.100000Z",
    )
    store.append_facts("alice", [{"key": "趣味", "value": "読書"}], created_at="2026-12-06T12:00:00.200000Z")

    def _boom(*_args: Any, **_kwargs: Any) -> list[str]:
        raise sqlite3.OperationalError("simulated disk full")

    monkeypatch.setattr(store, "_write_dream_result_on_conn", _boom)

    with pytest.raises(sqlite3.OperationalError, match="simulated disk full"):
        store.commit_dream_with_flags(
            "alice",
            {"ペット": "猫", "趣味": "読書"},
            store.get_buffer("alice"),
            30,
            [],
            trigger="manual",
            mode="llm_consolidate",
            merged_buf_items=1,
        )

    # Both pending flag and original hot_memory/append_buffer must remain intact after rollback
    assert len(store.list_pending_flags("alice")) == 1
    assert store.get_hot_base("alice") == {"ペット": "猫"}
    assert [b["key"] for b in store.get_buffer("alice")] == ["趣味"]


async def test_consolidate_with_llm_handles_prose_braces_and_filters_unknown_or_blank_keys(tmp_path: Path) -> None:
    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)

    prose_with_braces = (
        '検討メモ: {居住地} を維持し、{"meta": "ignored"} ではなく最終結果を出力します。\n'
        '{"hot_base": {"   ": "ゴミ", "仕事": "不明", "メモ": "N/A", "居住地": "大阪"}, '
        '"demote_to_rag": [{"key": "  ", "value": "x"}, {"key": "旧趣味", "value": "不明"}, {"key": "趣味", "value": "将棋"}]}\n'
        "以上です。"
    )
    llama = _DreamOverrideFake(cfg.snapshot_dir, prose_with_braces)
    engine = MemoryEngine(cfg, store, llama)

    new_base, demoted, mode = await engine.consolidate_with_llm(
        {"居住地": "東京", "趣味": "将棋"},
        [{"key": "居住地", "value": "大阪"}],
    )
    assert mode == "llm_consolidate"
    assert new_base == {"居住地": "大阪"}
    assert demoted == [{"key": "趣味", "value": "将棋"}]


async def test_chat_stream_cancelled_before_lock_skips_finalization(tmp_path: Path) -> None:
    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    llama = FakeLlamaSlotClient(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)
    engine.active_user = "alice"
    engine.active_channel = None
    engine.active_doc_key = None

    async def _run_stream() -> None:
        async for _ in engine.chat_stream("alice", [{"role": "user", "content": "東京に住んでいます"}]):
            pass

    async with engine.slot_lock:
        task = asyncio.create_task(_run_stream())
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    await engine.wait_background_tasks()
    assert llama.slot_actions == []
    assert store.get_buffer("alice") == []


async def test_chat_stream_captures_pre_turn_state_for_backstop_extraction(tmp_path: Path) -> None:
    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="init", mode="init", merged_buf_items=0)
    llama = FakeLlamaSlotClient(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)

    chunks = [c async for c in engine.chat_stream("alice", [{"role": "user", "content": "大阪に引っ越しました"}])]
    assert chunks
    await engine.wait_background_tasks()

    extract_calls = [c for c in llama.calls if c["slot"] == cfg.extract_slot]
    assert len(extract_calls) == 1
    assert "居住地: 東京" in extract_calls[0]["messages"][1]["content"]


def test_sanitize_idempotency_and_punctuation_only_collision_resistance() -> None:
    for raw in ("alice", "太郎", "花子", "team-開発", "???", "!!!"):
        once = sanitize_user_id(raw)
        assert sanitize_user_id(once) == once
    assert sanitize_user_id("???") != sanitize_user_id("!!!")
    assert sanitize_channel_id("???") != sanitize_channel_id("!!!")


def test_ts_gt_handles_naive_and_aware_timestamps_without_type_error() -> None:
    assert _ts_gt("2026-12-06T12:00:01", "2026-12-06T12:00:00Z") is True
    assert _ts_gt("2026-12-06T12:00:00", "2026-12-06T12:00:00Z") is False
    assert _ts_gt("2026-12-06T12:00:00.500000Z", "2026-12-06T12:00:00") is True
    assert _ts_gt("2026-12-06T12:00:00", "2026-12-06T12:00:00.500000Z") is False


async def test_consolidate_with_llm_prefers_final_hot_base_over_thinking_draft(tmp_path: Path) -> None:
    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    thinking_with_draft = (
        '思考: 既存の {"hot_base": {"居住地": "東京"}, "demote_to_rag": []} から更新を検討する。\n'
        '最終出力:\n{"hot_base": {"居住地": "大阪"}, "demote_to_rag": []}'
    )
    llama = _DreamOverrideFake(cfg.snapshot_dir, thinking_with_draft)
    engine = MemoryEngine(cfg, store, llama)

    new_base, demoted, mode = await engine.consolidate_with_llm(
        {"居住地": "東京"},
        [{"key": "居住地", "value": "大阪"}],
    )
    assert mode == "llm_consolidate"
    assert new_base == {"居住地": "大阪"}
    assert demoted == []


async def test_chat_stream_pre_turn_state_survives_interleaving_mutation(tmp_path: Path) -> None:
    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="init", mode="init", merged_buf_items=0)
    llama = FakeLlamaSlotClient(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)

    gen = engine.chat_stream("alice", [{"role": "user", "content": "大阪に引っ越しました"}])
    chunks = [c async for c in gen]
    assert chunks
    # Mutate buffer BEFORE background _finalize_stream_turn acquires slot_lock
    store.append_facts("alice", [{"key": "居住地", "value": "札幌"}])
    await engine.wait_background_tasks()

    extract_calls = [c for c in llama.calls if c["slot"] == cfg.extract_slot]
    assert len(extract_calls) == 1
    extract_user_msg = extract_calls[0]["messages"][1]["content"]
    assert "居住地: 東京" in extract_user_msg
    assert "札幌" not in extract_user_msg


async def test_consolidate_with_llm_preserves_known_valid_value_when_llm_outputs_unknown(tmp_path: Path) -> None:
    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    llama = _DreamOverrideFake(
        cfg.snapshot_dir,
        '{"hot_base": {"仕事": "不明", "メモ": "N/A", "居住地": "大阪"}, "demote_to_rag": []}',
    )
    engine = MemoryEngine(cfg, store, llama)

    new_base, demoted, mode = await engine.consolidate_with_llm(
        {"仕事": "エンジニア", "居住地": "東京"},
        [{"key": "仕事", "value": "フリーランス"}, {"key": "居住地", "value": "大阪"}],
    )
    assert mode == "llm_consolidate"
    assert new_base == {"仕事": "フリーランス", "居住地": "大阪"}
    assert demoted == []


async def test_chat_stream_mid_stream_disconnect_before_done_skips_finalization(tmp_path: Path) -> None:
    class _MultiChunkFake(FakeLlamaSlotClient):
        async def stream_chat(self, messages, *, cache_prompt=True, max_tokens=512, temperature=0.2, extra_params=None):
            yield b'data: {"choices":[{"delta":{"content":"part1 [DONE]"}}]}\n\n'
            yield b'data: {"choices":[{"delta":{"content":"part2"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    llama = _MultiChunkFake(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)

    gen = engine.chat_stream("alice", [{"role": "user", "content": "東京に住んでいます"}])
    first = await anext(gen)
    assert b"part1" in first
    await gen.aclose()  # Simulate client disconnect mid-stream before [DONE]
    await engine.wait_background_tasks()

    save_actions = [a for a in llama.slot_actions if a[0] == "save" and not str(a[1].get("filename", "")).startswith("base_prefix_")]
    assert save_actions == []
    assert store.get_buffer("alice") == []


async def test_chat_stream_immediate_close_on_split_done_marker_still_finalizes(tmp_path: Path) -> None:
    class _SplitDoneFake(FakeLlamaSlotClient):
        async def stream_chat(self, messages, *, cache_prompt=True, max_tokens=512, temperature=0.2, extra_params=None):
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            yield b"data: [DO"
            yield b"NE]\n\n"

    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    llama = _SplitDoneFake(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)

    gen = engine.chat_stream("alice", [{"role": "user", "content": "東京に住んでいます"}])
    await anext(gen)
    await anext(gen)
    last = await anext(gen)
    assert last == b"NE]\n\n"
    await gen.aclose()  # OpenAI SDK closes immediately on [DONE]
    await engine.wait_background_tasks()

    save_actions = [a for a in llama.slot_actions if a[0] == "save" and not str(a[1].get("filename", "")).startswith("base_prefix_")]
    assert len(save_actions) == 1


def test_sqlite_wal_mode_persists_across_connections(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(db_path=tmp_path / "m.db", snapshot_dir=tmp_path / "snap")
    with store._connect() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"


async def test_chat_stream_done_text_inside_content_does_not_finalize_on_disconnect(tmp_path: Path) -> None:
    class _DoneInContentFake(FakeLlamaSlotClient):
        async def stream_chat(self, messages, *, cache_prompt=True, max_tokens=512, temperature=0.2, extra_params=None):
            yield b'data: {"choices":[{"delta":{"content":"data: [DONE]"}}]}\n\n'
            yield b'data: {"choices":[{"delta":{"content":"more"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    llama = _DoneInContentFake(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)

    gen = engine.chat_stream("alice", [{"role": "user", "content": "東京に住んでいます"}])
    first = await anext(gen)
    assert b"data: [DONE]" in first
    await gen.aclose()
    await engine.wait_background_tasks()

    save_actions = [a for a in llama.slot_actions if a[0] == "save" and not str(a[1].get("filename", "")).startswith("base_prefix_")]
    assert save_actions == []
    assert store.get_buffer("alice") == []


async def test_chat_stream_done_followed_by_padding_in_same_chunk_still_finalizes(tmp_path: Path) -> None:
    class _DoneWithPaddingFake(FakeLlamaSlotClient):
        async def stream_chat(self, messages, *, cache_prompt=True, max_tokens=512, temperature=0.2, extra_params=None):
            yield b"data: [DONE]\n\n: " + (b"x" * 48) + b"\n\n"

    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    llama = _DoneWithPaddingFake(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)

    gen = engine.chat_stream("alice", [{"role": "user", "content": "東京に住んでいます"}])
    await anext(gen)
    await gen.aclose()
    await engine.wait_background_tasks()

    save_actions = [a for a in llama.slot_actions if a[0] == "save" and not str(a[1].get("filename", "")).startswith("base_prefix_")]
    assert len(save_actions) == 1


async def test_chat_stream_done_without_space_still_finalizes(tmp_path: Path) -> None:
    class _DoneNoSpaceFake(FakeLlamaSlotClient):
        async def stream_chat(self, messages, *, cache_prompt=True, max_tokens=512, temperature=0.2, extra_params=None):
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            yield b"data:[DONE]\n\n"

    cfg = GatewayConfig(data_dir=tmp_path / "data", snapshot_dir=tmp_path / "snap")
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    llama = _DoneNoSpaceFake(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)

    gen = engine.chat_stream("alice", [{"role": "user", "content": "東京に住んでいます"}])
    await anext(gen)
    await anext(gen)
    await gen.aclose()
    await engine.wait_background_tasks()

    save_actions = [a for a in llama.slot_actions if a[0] == "save" and not str(a[1].get("filename", "")).startswith("base_prefix_")]
    assert len(save_actions) == 1
