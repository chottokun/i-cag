from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from cag_gateway.knowledge import KNOWLEDGE_BLOCK_SEPARATOR, render_knowledge_prefix
from cag_gateway.memory import (
    CHANNEL_JUDGE_CONTRACT_PROMPT,
    CHANNEL_MEMORY_CONTRACT_PROMPT,
    CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT,
    JUDGE_CONTRACT_PROMPT,
    JUDGE_REMINDER,
    MEMORY_CONTRACT_PROMPT,
    MemoryEngine,
)
from cag_gateway.store import SQLiteMemoryStore
from tests.fakes import FakeLlamaSlotClient, make_config


def _setup_engine(
    tmp_path: Path,
    *,
    mix_user_memory_in_channel: bool = True,
    simulate_full_lcp: bool = False,
    fail_restore_filenames: set[str] | None = None,
) -> tuple[MemoryEngine, SQLiteMemoryStore, FakeLlamaSlotClient]:
    cfg = make_config(tmp_path, mix_user_memory_in_channel=mix_user_memory_in_channel)
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)
    llama = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        simulate_full_lcp=simulate_full_lcp,
        fail_restore_filenames=fail_restore_filenames,
    )
    engine = MemoryEngine(cfg, store, llama)
    return engine, store, llama


# ---------------------------------------------------------------------------
# 1. Prompt layout stability order (mix ON / OFF, include_judge True / False)
# ---------------------------------------------------------------------------
def test_channel_prompt_layout_stability_order(tmp_path: Path) -> None:
    engine, store, _ = _setup_engine(tmp_path, mix_user_memory_in_channel=True)
    store.commit_dream_result("taro", {"出身": "大阪"}, [], trigger="manual", mode="test", merged_buf_items=0, scope_type="user")
    store.append_facts("taro", [{"key": "個人追記", "value": "猫好き"}], scope_type="user")
    store.commit_dream_result("ch1", {"議題": "設計会議"}, [], trigger="manual", mode="test", merged_buf_items=0, scope_type="channel")
    store.append_facts("ch1", [{"key": "ch追記", "value": "15時開始"}], scope_type="channel", actor_user_id="taro")
    store.upsert_doc("doc1", "社内規定マニュアル", "h1", "doc_doc1.bin", 16)
    store.set_mount("taro", "doc1")

    doc_prefix = render_knowledge_prefix("社内規定マニュアル")
    decl = "今あなたと話しているのは タロウ です。「私」は タロウ を指します。"

    # Mix ON + include_judge=True
    prompt_on = engine.build_system_prompt(
        "taro",
        persona_header="人格A",
        include_judge=True,
        channel_id="ch1",
        speaker_name="タロウ",
    )
    assert "個人追記" not in prompt_on and "猫好き" not in prompt_on
    assert "ch追記" not in prompt_on and "15時開始" not in prompt_on
    assert "### このチャンネルの最新の追記" not in prompt_on
    assert "### 現在の話者に関する最新の追記" not in prompt_on

    expected_on = (
        f"{doc_prefix}{KNOWLEDGE_BLOCK_SEPARATOR}"
        + "\n".join(
            [
                "人格A",
                "",
                decl,
                "",
                CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT,
                "",
                CHANNEL_JUDGE_CONTRACT_PROMPT,
                "",
                "### 現在の話者に関する個人記憶（現在の話者: タロウ の事実。他の参加者やあなたの属性ではない）",
                "- 出身: 大阪",
                "",
                "### このチャンネルの共有記憶（複数人の発言・共有事項を含む。主語を区別して扱うこと。あなたの属性ではない）",
                "- 議題: 設計会議",
            ]
        )
    )
    assert prompt_on == expected_on

    # Mix ON + include_judge=False: only JUDGE_CONTRACT_PROMPT omitted
    prompt_on_no_judge = engine.build_system_prompt(
        "taro",
        persona_header="人格A",
        include_judge=False,
        channel_id="ch1",
        speaker_name="タロウ",
    )
    assert CHANNEL_JUDGE_CONTRACT_PROMPT not in prompt_on_no_judge
    assert "\n\n\n" not in prompt_on_no_judge
    assert prompt_on_no_judge.index(CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT) < prompt_on_no_judge.index("- 出身: 大阪")

    # Mix OFF + include_judge=True / False
    engine.config.mix_user_memory_in_channel = False
    prompt_off = engine.build_system_prompt(
        "taro",
        persona_header="人格A",
        include_judge=True,
        channel_id="ch1",
        speaker_name="タロウ",
    )
    assert "個人追記" not in prompt_off and "ch追記" not in prompt_off
    expected_off = (
        f"{doc_prefix}{KNOWLEDGE_BLOCK_SEPARATOR}"
        + "\n".join(
            [
                "人格A",
                "",
                decl,
                "",
                CHANNEL_MEMORY_CONTRACT_PROMPT,
                "",
                CHANNEL_JUDGE_CONTRACT_PROMPT,
                "",
                "### このチャンネルの共有記憶（現在の話者: タロウ／複数人の発言・共有事項を含む。主語を区別して扱うこと。あなたの属性ではない）",
                "- 議題: 設計会議",
            ]
        )
    )
    assert prompt_off == expected_off

    prompt_off_no_judge = engine.build_system_prompt(
        "taro",
        persona_header="人格A",
        include_judge=False,
        channel_id="ch1",
        speaker_name="タロウ",
    )
    assert CHANNEL_JUDGE_CONTRACT_PROMPT not in prompt_off_no_judge
    assert "\n\n\n" not in prompt_off_no_judge


# ---------------------------------------------------------------------------
# 2. Volatile buffers attached to last user turn (mix ON/OFF, multimodal, fallback)
# ---------------------------------------------------------------------------
def test_channel_volatile_buffers_attached_to_last_user_turn(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    engine, store, _ = _setup_engine(tmp_path, mix_user_memory_in_channel=True)
    store.append_facts("taro", [{"key": "好物", "value": "ラーメン"}], scope_type="user")
    store.append_facts("ch1", [{"key": "集合", "value": "18時"}], scope_type="channel", actor_user_id="taro")

    orig_messages: list[dict[str, Any]] = [
        {"role": "system", "content": "人格A"},
        {"role": "user", "content": "こんにちは"},
        {"role": "assistant", "content": "こんにちは！"},
        {"role": "user", "content": "今日の予定は？"},
    ]
    snapshot_before = [dict(m) for m in orig_messages]

    # Mix ON: u_buf -> ch_buf -> JUDGE_REMINDER on last user turn; last_u & caller messages clean
    prepared_on, last_u = engine._prepare_messages("taro", orig_messages, include_judge=True, channel_id="ch1", speaker_name="タロウ")
    assert orig_messages == snapshot_before
    assert last_u == "今日の予定は？"
    assert "ラーメン" not in prepared_on[0]["content"]
    assert "18時" not in prepared_on[0]["content"]
    assert prepared_on[1]["content"] == "こんにちは"
    last_user_content = prepared_on[-1]["content"]
    assert last_user_content.startswith("今日の予定は？\n\n### 現在の話者に関する最新の追記")
    assert last_user_content.index("- [1] 好物: ラーメン") < last_user_content.index("### このチャンネルの最新の追記")
    assert last_user_content.index("- [1] 集合: 18時") < last_user_content.index(JUDGE_REMINDER.strip())
    assert last_user_content.endswith(JUDGE_REMINDER)

    # Mix OFF: only ch_buf -> JUDGE_REMINDER
    engine.config.mix_user_memory_in_channel = False
    prepared_off, last_u_off = engine._prepare_messages("taro", orig_messages, include_judge=True, channel_id="ch1", speaker_name="タロウ")
    assert last_u_off == "今日の予定は？"
    last_user_off = prepared_off[-1]["content"]
    assert "好物" not in last_user_off
    assert last_user_off.startswith("今日の予定は？\n\n### このチャンネルの最新の追記")
    assert last_user_off.endswith(JUDGE_REMINDER)

    # Multimodal list content: non-destructive copy with text parts appended
    engine.config.mix_user_memory_in_channel = True
    mm_messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "画像を見て"}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]},
    ]
    mm_orig_len = len(mm_messages[0]["content"])
    prepared_mm, last_u_mm = engine._prepare_messages("taro", mm_messages, include_judge=True, channel_id="ch1", speaker_name="タロウ")
    assert len(mm_messages[0]["content"]) == mm_orig_len
    assert last_u_mm == "画像を見て"
    mm_out_content = prepared_mm[-1]["content"]
    assert isinstance(mm_out_content, list)
    assert len(mm_out_content) == mm_orig_len + 2
    assert "### 現在の話者に関する最新の追記" in mm_out_content[-2]["text"]
    assert "### このチャンネルの最新の追記" in mm_out_content[-2]["text"]
    assert mm_out_content[-1]["text"] == JUDGE_REMINDER.lstrip("\n")

    # Fallback when no role == "user" exists in messages
    no_user_msgs: list[dict[str, Any]] = [{"role": "assistant", "content": "待機中です"}]
    with caplog.at_level(logging.WARNING):
        prepared_fb, last_u_fb = engine._prepare_messages("taro", no_user_msgs, include_judge=True, channel_id="ch1", speaker_name="タロウ")
    assert last_u_fb == ""
    assert "### 現在の話者に関する最新の追記" in prepared_fb[0]["content"]
    assert "### このチャンネルの最新の追記" in prepared_fb[0]["content"]
    assert any("No user message found" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 3. Buffer append preserves full system + history LCP (O(1) re-prefill)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_buffer_append_preserves_full_system_and_history_lcp(tmp_path: Path) -> None:
    engine, store, llama = _setup_engine(tmp_path, mix_user_memory_in_channel=True, simulate_full_lcp=True)
    store.commit_dream_result("ch1", {"場所": "東京オフィス"}, [], trigger="manual", mode="test", merged_buf_items=0, scope_type="channel")

    history: list[dict[str, Any]] = []
    for i in range(4):
        u_msg = {"role": "user", "content": f"雑談メッセージ番号{i}です。長い履歴を積み上げます。"}
        res = await engine.chat("alice", history + [u_msg], channel_id="ch1", speaker_name="アリス")
        a_msg = {"role": "assistant", "content": res["choices"][0]["message"]["content"]}
        history.extend([u_msg, a_msg])

    chat_calls_before = [c for c in llama.calls if c["max_tokens"] != 4 and "JSON抽出器" not in c["messages"][0]["content"]]
    assert len(chat_calls_before) == 4

    # Append to channel buffer (simulating fact extraction update)
    store.append_facts("ch1", [{"key": "好きな季節", "value": "秋"}], scope_type="channel", actor_user_id="alice")

    # Next turn right after buffer append
    u_next = {"role": "user", "content": "さっきの話の続き"}
    res_after = await engine.chat("alice", history + [u_next], channel_id="ch1", speaker_name="アリス")
    timings_after = res_after["timings"]

    # System prompt + all 4 previous turns (including last historical user text) must hit LCP
    last_call = [c for c in llama.calls if c["max_tokens"] != 4 and "JSON抽出器" not in c["messages"][0]["content"]][-1]
    sys_len = len(last_call["messages"][0]["content"])
    history_text_len = sum(len(m["content"]) for m in history)
    assert timings_after["cache_n"] > sys_len + history_text_len - 20

    # Re-prefill size is O(1): only previous assistant reply + current user turn + volatile buffer + reminder
    prev_reply_len = len(history[-1]["content"])
    expected_new_len = prev_reply_len + len(last_call["messages"][-1]["content"]) + 64
    assert timings_after["prompt_n"] < expected_new_len


# ---------------------------------------------------------------------------
# 4. Channel Dream retains snapshots and hits prefix LCP (active RAM + restore)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_channel_dream_retains_snapshots_and_hits_prefix_lcp(tmp_path: Path) -> None:
    engine, store, llama = _setup_engine(tmp_path, mix_user_memory_in_channel=True, simulate_full_lcp=True)
    store.commit_dream_result("alice", {"趣味": "読書"}, [], trigger="manual", mode="test", merged_buf_items=0, scope_type="user")
    store.commit_dream_result("bob", {"趣味": "登山"}, [], trigger="manual", mode="test", merged_buf_items=0, scope_type="user")

    # Warm up speaker A (alice) then speaker B (bob) -> bob remains active in RAM
    await engine.chat("alice", [{"role": "user", "content": "アリスの挨拶"}], channel_id="ch1", speaker_name="アリス")
    await engine.chat("bob", [{"role": "user", "content": "ボブの挨拶"}], channel_id="ch1", speaker_name="ボブ")

    snap_a = store.snapshot_path("alice", channel_id="ch1")
    snap_b = store.snapshot_path("bob", channel_id="ch1")
    assert snap_a.exists() and snap_b.exists()

    # Channel dreaming updates ch_base
    store.append_facts("ch1", [{"key": "共有事項", "value": "来週リリース"}], scope_type="channel", actor_user_id="alice")
    await engine.dream_compact("ch1", trigger="manual", scope_type="channel")

    # (1) Both snapshots are retained (Retain-for-LCP)
    assert snap_a.exists() and snap_b.exists()

    # (2) Active speaker B hits RAM without erase/restore and reuses prefix up to u_base(B)
    actions_before_b = len(llama.slot_actions)
    res_b = await engine.chat("bob", [{"role": "user", "content": "ボブの質問"}], channel_id="ch1", speaker_name="ボブ")
    actions_during_b = llama.slot_actions[actions_before_b:]
    assert not any(act in ("erase", "restore") for act, _ in actions_during_b)
    # Must match at least up to u_base(B) ("- 趣味: 登山")
    sys_b = engine.build_system_prompt("bob", channel_id="ch1", speaker_name="ボブ")
    u_base_end_b = sys_b.index("### このチャンネルの共有記憶")
    assert res_b["timings"]["cache_n"] >= u_base_end_b

    # (3) Inactive speaker A restores chctx_A and hits prefix up to u_base(A) (cache_n > 0)
    actions_before_a = len(llama.slot_actions)
    res_a = await engine.chat("alice", [{"role": "user", "content": "アリスの質問"}], channel_id="ch1", speaker_name="アリス")
    actions_during_a = llama.slot_actions[actions_before_a:]
    assert ("restore", {"filename": store.snapshot_name("alice", channel_id="ch1")}) in actions_during_a
    sys_a = engine.build_system_prompt("alice", channel_id="ch1", speaker_name="アリス")
    u_base_end_a = sys_a.index("### このチャンネルの共有記憶")
    assert res_a["timings"]["cache_n"] >= u_base_end_a
    assert res_a["timings"]["cache_n"] > 0


# ---------------------------------------------------------------------------
# 5. User Dream retains channel snapshots and preserves DM pre-warm
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_user_dream_retains_channel_snapshots_and_preserves_dm_prewarm(tmp_path: Path) -> None:
    engine, store, llama = _setup_engine(tmp_path, mix_user_memory_in_channel=True, simulate_full_lcp=True)
    await engine.chat("alice", [{"role": "user", "content": "チャンネル発言"}], channel_id="ch1", speaker_name="アリス")
    ch_snap = store.snapshot_path("alice", channel_id="ch1")
    assert ch_snap.exists()

    # User dreaming updates alice's personal hot_base
    store.append_facts("alice", [{"key": "居住地", "value": "東京"}], scope_type="user")
    await engine.dream_compact("alice", trigger="manual", scope_type="user")

    # (1) DM snapshot is pre-warmed and saved
    dm_snap = store.snapshot_path("alice")
    assert dm_snap.exists()
    assert engine.active_user == "alice" and engine.active_channel is None

    # (2) Channel snapshot is retained
    assert ch_snap.exists()

    # (3) Next channel turn restores chctx and hits prefix up to CHANNEL_JUDGE_CONTRACT_PROMPT
    res_ch = await engine.chat("alice", [{"role": "user", "content": "次のチャンネル発言"}], channel_id="ch1", speaker_name="アリス")
    sys_ch = engine.build_system_prompt("alice", channel_id="ch1", speaker_name="アリス")
    judge_end = sys_ch.index(CHANNEL_JUDGE_CONTRACT_PROMPT) + len(CHANNEL_JUDGE_CONTRACT_PROMPT)
    assert res_ch["timings"]["cache_n"] >= judge_end


# ---------------------------------------------------------------------------
# 6. Channel snapshot restore failure degrades to doc snapshot or clean prefill
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_channel_snapshot_restore_failure_degrades_to_doc_or_clean_prefill(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Case A: without mounted doc -> clean prefill fallback and re-save
    engine_a, store_a, llama_a = _setup_engine(tmp_path / "case_a", mix_user_memory_in_channel=True)
    await engine_a.chat("alice", [{"role": "user", "content": "初回"}], channel_id="ch1", speaker_name="アリス")
    snap_name_a = store_a.snapshot_name("alice", channel_id="ch1")
    snap_path_a = store_a.snapshot_path("alice", channel_id="ch1")
    assert snap_path_a.exists()
    assert store_a.get_user_snapshot_meta("alice", channel_id="ch1") is not None

    # Switch active slot away so next alice channel turn attempts restore
    await engine_a.chat("bob", [{"role": "user", "content": "ボブ"}], channel_id="ch1", speaker_name="ボブ")
    llama_a.fail_restore_filenames.add(snap_name_a)

    with caplog.at_level(logging.WARNING):
        res_a = await engine_a.chat("alice", [{"role": "user", "content": "復旧テスト"}], channel_id="ch1", speaker_name="アリス")
    assert res_a["choices"][0]["message"]["content"]
    assert any("Failed to restore channel snapshot" in rec.message for rec in caplog.records)
    # Healthy snapshot was rebuilt and saved at end of turn
    assert snap_path_a.exists()
    assert store_a.get_user_snapshot_meta("alice", channel_id="ch1") is not None

    # Case B: with mounted doc -> falls back to doc_*.bin restore
    engine_b, store_b, llama_b = _setup_engine(tmp_path / "case_b", mix_user_memory_in_channel=True)
    await engine_b.upsert_doc("doc1", "マニュアル本文")
    await engine_b.mount_doc("alice", "doc1")
    await engine_b.chat("alice", [{"role": "user", "content": "初回"}], channel_id="ch1", speaker_name="アリス")
    snap_name_b = store_b.snapshot_name("alice", channel_id="ch1")
    doc_row = store_b.get_doc("doc1")
    assert doc_row is not None
    doc_snap_name = str(doc_row["snapshot_filename"])

    await engine_b.chat("bob", [{"role": "user", "content": "ボブ"}], channel_id="ch1", speaker_name="ボブ")
    llama_b.fail_restore_filenames.add(snap_name_b)
    actions_before = len(llama_b.slot_actions)

    res_b = await engine_b.chat("alice", [{"role": "user", "content": "docフォールバック"}], channel_id="ch1", speaker_name="アリス")
    assert res_b["choices"][0]["message"]["content"]
    actions_during = llama_b.slot_actions[actions_before:]
    assert ("restore", {"filename": snap_name_b}) in actions_during
    assert ("erase", {}) in actions_during
    assert ("restore", {"filename": doc_snap_name}) in actions_during
    assert store_b.snapshot_path("alice", channel_id="ch1").exists()


# ---------------------------------------------------------------------------
# 7. Stream mode: no judge contract/reminder, buffer injected, raw last_u extracted
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_channel_stream_mode_buffer_injection_and_no_judge_contract(tmp_path: Path) -> None:
    engine, store, llama = _setup_engine(tmp_path, mix_user_memory_in_channel=False)
    store.append_facts("ch1", [{"key": "天気", "value": "晴れ"}], scope_type="channel", actor_user_id="alice")

    chunks: list[bytes] = []
    async for chunk in engine.chat_stream(
        "alice",
        [{"role": "user", "content": "東京に住んでいます"}],
        channel_id="ch1",
        speaker_name="アリス",
    ):
        chunks.append(chunk)
    assert chunks
    await engine.wait_background_tasks()

    stream_call = next(c for c in llama.calls if c["kind"] == "stream")
    sys_sent = stream_call["messages"][0]["content"]
    user_sent = stream_call["messages"][-1]["content"]
    assert CHANNEL_JUDGE_CONTRACT_PROMPT not in sys_sent
    assert "### このチャンネルの最新の追記" not in sys_sent
    assert JUDGE_REMINDER not in user_sent
    assert user_sent.startswith("東京に住んでいます\n\n### このチャンネルの最新の追記")
    assert "- [1] 天気: 晴れ" in user_sent

    # Extractor backstop received raw user text without buffer suffix
    ext_calls = [c for c in llama.calls if c["kind"] == "complete" and "JSON抽出器" in c["messages"][0]["content"]]
    assert ext_calls
    ext_user_msg = ext_calls[-1]["messages"][-1]["content"]
    _, _, utterance = ext_user_msg.partition("発言内容:")
    assert utterance.strip() == "東京に住んでいます"
    assert "### このチャンネルの最新の追記" not in ext_user_msg


# ---------------------------------------------------------------------------
# 8. Knowledge mount invalidation and prefix unchanged
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_knowledge_mount_invalidation_and_prefix_unchanged(tmp_path: Path) -> None:
    engine, store, llama = _setup_engine(tmp_path, mix_user_memory_in_channel=True)
    await engine.upsert_doc("d1", "ドキュメントV1")
    await engine.upsert_doc("d2", "ドキュメントV2")

    await engine.chat("alice", [{"role": "user", "content": "通常会話"}], channel_id="ch1", speaker_name="アリス")
    ch_snap = store.snapshot_path("alice", channel_id="ch1")
    assert ch_snap.exists()

    # Mount d1 -> chctx deleted, next turn restores doc_d1 snapshot and uses d1 prefix at offset 0
    await engine.mount_doc("alice", "d1")
    assert not ch_snap.exists()
    actions_before = len(llama.slot_actions)
    await engine.chat("alice", [{"role": "user", "content": "d1会話"}], channel_id="ch1", speaker_name="アリス")
    d1_row = store.get_doc("d1")
    assert d1_row is not None
    assert ("restore", {"filename": str(d1_row["snapshot_filename"])}) in llama.slot_actions[actions_before:]
    chat_call_1 = [c for c in llama.calls if c["kind"] == "complete" and c["max_tokens"] != 4 and "JSON抽出器" not in c["messages"][0]["content"]][-1]
    assert chat_call_1["messages"][0]["content"].startswith(render_knowledge_prefix("ドキュメントV1") + KNOWLEDGE_BLOCK_SEPARATOR)
    assert ch_snap.exists()

    # Update / remount d2 -> chctx deleted, next turn restores doc_d2 snapshot
    await engine.mount_doc("alice", "d2")
    assert not ch_snap.exists()
    actions_before_2 = len(llama.slot_actions)
    await engine.chat("alice", [{"role": "user", "content": "d2会話"}], channel_id="ch1", speaker_name="アリス")
    d2_row = store.get_doc("d2")
    assert d2_row is not None
    assert ("restore", {"filename": str(d2_row["snapshot_filename"])}) in llama.slot_actions[actions_before_2:]

    # Unmount -> chctx deleted
    await engine.unmount_doc("alice")
    assert not ch_snap.exists()


# ---------------------------------------------------------------------------
# 9. DM byte-identical backward compatibility regression (§3.3)
# ---------------------------------------------------------------------------
def test_dm_byte_identical_prompt_snapshot_and_db_behavior(tmp_path: Path) -> None:
    engine, store, _ = _setup_engine(tmp_path, mix_user_memory_in_channel=True)
    store.commit_dream_result("dm_user", {"職業": "エンジニア"}, [], trigger="manual", mode="test", merged_buf_items=0, scope_type="user")
    store.append_facts("dm_user", [{"key": "趣味", "value": "将棋"}], scope_type="user")
    store.upsert_doc("doc_dm", "DMマニュアル", "h1", "doc_dm.bin", 16)
    store.set_mount("dm_user", "doc_dm")
    store.record_correction_flags("dm_user", [{"key": "職業", "action": "retract"}], scope_type="user")

    expected_body = "\n".join(
        [
            "人格DM",
            "",
            MEMORY_CONTRACT_PROMPT,
            "",
            "### ユーザーに関する参考記憶（すべてユーザー本人の事実。あなたの属性ではない）",
            "- 職業: エンジニア",
            "",
            "### 最新の追記（すべてユーザー本人の事実。下にあるほど最新）",
            "- [1] 趣味: 将棋",
            "",
            JUDGE_CONTRACT_PROMPT,
        ]
    )
    expected_sys = f"{render_knowledge_prefix('DMマニュアル')}{KNOWLEDGE_BLOCK_SEPARATOR}{expected_body}"

    for cid in (None, "", "   "):
        sys_prompt = engine.build_system_prompt("dm_user", persona_header="人格DM", include_judge=True, channel_id=cid)
        assert sys_prompt == expected_sys

        msgs, last_u = engine._prepare_messages(
            "dm_user",
            [{"role": "system", "content": "人格DM"}, {"role": "user", "content": "質問です"}],
            include_judge=True,
            channel_id=cid,
        )
        assert last_u == "質問です"
        assert msgs[0]["content"] == expected_sys
        assert msgs[1]["content"] == f"質問です{JUDGE_REMINDER}"

    assert store.snapshot_name("dm_user") == "user_dm_user_current.bin"
    store.upsert_user_snapshot_meta("dm_user", ("doc_dm", "h1"))
    meta = store.get_user_snapshot_meta("dm_user")
    assert meta is not None and meta["channel_id"] == ""
    assert store.get_hot_base("dm_user") == {"職業": "エンジニア"}
    buf = store.get_buffer("dm_user")
    assert len(buf) == 1 and buf[0]["key"] == "趣味" and buf[0]["value"] == "将棋"
    flags = store.list_pending_flags("dm_user")
    assert len(flags) == 1 and flags[0]["key"] == "職業" and flags[0]["action"] == "retract"
