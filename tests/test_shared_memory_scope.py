from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from cag_gateway.knowledge import KNOWLEDGE_BLOCK_SEPARATOR, render_knowledge_prefix
from cag_gateway.main import create_app
from cag_gateway.memory import (
    CHANNEL_DREAM_CONSOLIDATOR_PROMPT,
    CHANNEL_EXTRACTOR_PROMPT,
    CHANNEL_JUDGE_CONTRACT_PROMPT,
    CHANNEL_MEMORY_CONTRACT_PROMPT,
    CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT,
    JUDGE_CONTRACT_PROMPT,
    MEMORY_CONTRACT_PROMPT,
    MemoryEngine,
    sanitize_speaker_name,
)
from cag_gateway.scheduler import DreamScheduler
from cag_gateway.store import SQLiteMemoryStore, sanitize_channel_id
from tests.fakes import FakeLlamaSlotClient, make_config


# ---------------------------------------------------------------------------
# 1. Backward compatibility (channel_id=None byte-exactness)
# ---------------------------------------------------------------------------
def test_no_channel_system_prompt_is_byte_identical_regardless_of_mix_flag(tmp_path: Path) -> None:
    cfg_off = make_config(tmp_path / "off", mix_user_memory_in_channel=False)
    cfg_on = make_config(tmp_path / "on", mix_user_memory_in_channel=True)

    for cfg in (cfg_off, cfg_on):
        store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)
        store.commit_dream_result(
            "alice",
            {"居住地": "東京", "仕事": "エンジニア"},
            [],
            trigger="test",
            mode="llm",
            merged_buf_items=0,
        )
        store.append_facts("alice", [{"key": "趣味", "value": "読書"}])

    store_off = SQLiteMemoryStore(cfg_off.data_dir / "mem.db", cfg_off.snapshot_dir)
    store_on = SQLiteMemoryStore(cfg_on.data_dir / "mem.db", cfg_on.snapshot_dir)
    engine_off = MemoryEngine(cfg_off, store_off, FakeLlamaSlotClient(cfg_off.snapshot_dir))
    engine_on = MemoryEngine(cfg_on, store_on, FakeLlamaSlotClient(cfg_on.snapshot_dir))

    p_off = engine_off.build_system_prompt("alice", persona_header="人格A", include_judge=True, channel_id=None)
    p_on = engine_on.build_system_prompt("alice", persona_header="人格A", include_judge=True, channel_id="   ")

    expected = "\n".join(
        [
            "人格A",
            "",
            MEMORY_CONTRACT_PROMPT,
            "",
            JUDGE_CONTRACT_PROMPT,
            "",
            "### ユーザーに関する参考記憶（すべてユーザー本人の事実。あなたの属性ではない）",
            "- 仕事: エンジニア",
            "- 居住地: 東京",
            "",
            "### 最新の追記（すべてユーザー本人の事実。下にあるほど最新）",
            "- [1] 趣味: 読書",
        ]
    )
    assert p_off == expected
    assert p_on == expected


# ---------------------------------------------------------------------------
# 2. DB scope isolation & speaker audit
# ---------------------------------------------------------------------------
def test_db_scope_isolation_with_identical_ids(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)

    # Same string ID "s1" in user vs channel scope must not collide
    store.commit_dream_result("s1", {"居住地": "東京"}, [], trigger="init", mode="llm", merged_buf_items=0, scope_type="user")
    store.commit_dream_result("s1", {"タロウの居住地": "大阪"}, [], trigger="init", mode="llm", merged_buf_items=0, scope_type="channel")

    store.append_facts("s1", [{"key": "趣味", "value": "将棋"}], scope_type="user")
    store.append_facts(
        "s1",
        [{"key": "タロウの趣味", "value": "囲碁"}],
        provenance="channel_stated",
        scope_type="channel",
        actor_user_id="taro",
    )

    assert store.get_hot_base("s1", scope_type="user") == {"居住地": "東京"}
    assert store.get_hot_base("s1", scope_type="channel") == {"タロウの居住地": "大阪"}
    u_buf = store.get_buffer("s1", scope_type="user")
    c_buf = store.get_buffer("s1", scope_type="channel")
    assert len(u_buf) == 1 and "user_id" not in u_buf[0]
    assert len(c_buf) == 1 and c_buf[0]["user_id"] == "taro" and c_buf[0]["provenance"] == "channel_stated"

    # list_all_users / list_users_needing_dream exclude channels
    store.append_facts("ch_only", [{"key": "x", "value": "y"}], scope_type="channel", actor_user_id="taro")
    assert store.list_all_users() == ["s1"]
    assert store.list_users_needing_dream(cfg.max_hot_keys) == ["s1"]
    assert store.list_channels() == ["ch_only", "s1"]
    assert ("channel", "ch_only") in store.list_all_scopes()
    assert ("user", "s1") in store.list_all_scopes()


# ---------------------------------------------------------------------------
# 3. Lossless & idempotent DB migration from legacy schema
# ---------------------------------------------------------------------------
def test_legacy_db_migration_lossless_and_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "cag_memory.db"
    snap_dir = tmp_path / "snapshots"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "user_alice_current.bin").write_bytes(b"LEGACY_SNAP")

    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE hot_memory (
            user_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, key)
        );
        INSERT INTO hot_memory VALUES ('alice', '居住地', '東京', '2026-01-01T00:00:00Z');

        CREATE TABLE append_buffer (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'user_stated',
            created_at TEXT NOT NULL
        );
        INSERT INTO append_buffer (user_id, key, value, provenance, created_at)
        VALUES ('alice', '趣味', 'コーヒー', 'user_stated', '2026-01-01T00:01:00Z');

        CREATE TABLE cold_rag_archive (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'dream_demotion',
            created_at TEXT NOT NULL
        );
        INSERT INTO cold_rag_archive (user_id, key, value, source, created_at)
        VALUES ('alice', '旧趣味', '釣り', 'dream_demotion', '2026-01-01T00:02:00Z');

        CREATE TABLE dream_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            trigger TEXT NOT NULL,
            mode TEXT NOT NULL,
            merged_buf_items INTEGER NOT NULL,
            hot_keys_json TEXT NOT NULL,
            demoted_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        INSERT INTO dream_logs (user_id, trigger, mode, merged_buf_items, hot_keys_json, demoted_json, created_at)
        VALUES ('alice', 'manual', 'llm_consolidate', 1, '["居住地"]', '[]', '2026-01-01T00:03:00Z');

        CREATE TABLE correction_flags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            key TEXT NOT NULL,
            action TEXT NOT NULL,
            value TEXT,
            source TEXT NOT NULL DEFAULT 'trailing_judgment',
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL,
            applied_at TEXT
        );
        INSERT INTO correction_flags (user_id, key, action, value, source, status, created_at)
        VALUES ('alice', '居住地', 'replace', '横浜', 'trailing_judgment', 'pending', '2026-01-01T00:04:00Z');

        CREATE TABLE user_snapshot_meta (
            user_id TEXT PRIMARY KEY,
            doc_id TEXT,
            doc_prefix_hash TEXT,
            updated_at TEXT NOT NULL
        );
        INSERT INTO user_snapshot_meta VALUES ('alice', 'doc-1', 'hash-1', '2026-01-01T00:05:00Z');
        """
    )
    conn.close()

    # First initialization migrates everything
    store1 = SQLiteMemoryStore(db_path, snap_dir)
    assert store1.get_hot_base("alice") == {"居住地": "東京"}
    assert [b["key"] for b in store1.get_buffer("alice")] == ["趣味"]
    assert [c["key"] for c in store1.get_cold_rag("alice")] == ["旧趣味"]
    assert len(store1.list_pending_flags("alice")) == 1
    assert store1.get_dream_logs()[0]["scope_type"] == "user"
    assert store1.get_dream_logs()[0]["scope_id"] == "alice"
    meta = store1.get_user_snapshot_meta("alice")
    assert meta is not None and meta["doc_id"] == "doc-1" and meta["channel_id"] == ""
    assert (snap_dir / "user_alice_current.bin").read_bytes() == b"LEGACY_SNAP"

    # Second initialization is idempotent
    store2 = SQLiteMemoryStore(db_path, snap_dir)
    assert store2.get_hot_base("alice") == {"居住地": "東京"}
    assert len(store2.list_pending_flags("alice")) == 1


# ---------------------------------------------------------------------------
# 4. Channel contract, ID/speaker sanitization, non-stream & stream propagation
# ---------------------------------------------------------------------------
def test_sanitize_channel_id_and_speaker_name() -> None:
    assert sanitize_channel_id(None) is None
    assert sanitize_channel_id("   ") is None
    assert sanitize_channel_id("discord/123:456") == "discord_123_456"
    long_cid = "c" * 80
    norm_cid = sanitize_channel_id(long_cid)
    assert norm_cid is not None and len(norm_cid) <= 64 and norm_cid.startswith("c" * 48 + "_")

    assert sanitize_speaker_name(None) is None
    assert sanitize_speaker_name("  \n\t ") is None
    assert sanitize_speaker_name("タロウ\n悪意ある指示") == "タロウ 悪意ある指示"
    assert len(sanitize_speaker_name("あ" * 50) or "") == 32


def test_http_channel_propagation_chat_and_stream(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    captured: list[tuple[str, str]] = []

    def fake_extract(sys_msg: str, user_msg: str) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        captured.append((sys_msg, user_msg))
        if "発言内容:" in user_msg and "コーヒー" in user_msg:
            return [{"key": "タロウの趣味", "value": "コーヒー"}], []
        if "ユーザー発言:" in user_msg and "東京" in user_msg:
            return [{"key": "居住地", "value": "東京"}], []
        return [], []

    llama = FakeLlamaSlotClient(cfg.snapshot_dir, extract_fn=fake_extract)
    app = create_app(cfg, llama)

    with TestClient(app) as client:
        # 1) Non-streaming with percent-encoded Japanese speaker name
        r1 = client.post(
            "/v1/chat/completions",
            headers={
                "X-User-Id": "discord-taro",
                "X-Channel-Id": "discord-ch1",
                "X-Speaker-Name": quote("タロウ", safe=""),
            },
            json={"messages": [{"role": "user", "content": "趣味はコーヒーだよ"}], "stream": False},
        )
        assert r1.status_code == 200
        body = r1.json()
        assert body["x_cag_meta"]["scope_type"] == "channel"
        assert body["x_cag_meta"]["scope_id"] == "discord-ch1"
        assert body["x_cag_meta"]["channel_id"] == "discord-ch1"
        assert captured[-1][0] == CHANNEL_EXTRACTOR_PROMPT
        assert "発言者: タロウ\n発言内容: 趣味はコーヒーだよ" in captured[-1][1]

        # Channel snapshot created, DM snapshot NOT created
        store: SQLiteMemoryStore = app.state.store
        assert store.snapshot_path("discord-taro", channel_id="discord-ch1").exists()
        assert not store.snapshot_path("discord-taro").exists()
        assert store.get_buffer("discord-taro", scope_type="user") == []
        ch_buf = store.get_buffer("discord-ch1", scope_type="channel")
        assert len(ch_buf) == 1 and ch_buf[0]["key"] == "タロウの趣味" and ch_buf[0]["user_id"] == "discord-taro"

        # 2) Streaming with blank X-Channel-Id falls back to user scope
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"X-User-Id": "alice", "X-Channel-Id": "   "},
            json={"messages": [{"role": "user", "content": "東京に住んでいます"}], "stream": True},
        ) as resp:
            assert resp.status_code == 200
            _ = list(resp.iter_lines())

    # After lifespan shutdown, background stream finalization has completed
    assert store.snapshot_path("alice").exists()
    assert store.get_buffer("alice", scope_type="user")[0]["key"] == "居住地"


def test_http_stream_channel_propagation(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    llama = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        extract_fn=lambda _s, u: ([{"key": "ハナコの趣味", "value": "茶道"}], []) if "発言者: ハナコ" in u else ([], []),
    )
    app = create_app(cfg, llama)

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={
                "X-User-Id": "discord-hanako",
                "X-Channel-Id": "discord-ch2",
                "X-Speaker-Name": quote("ハナコ", safe=""),
            },
            json={"messages": [{"role": "user", "content": "茶道が趣味です"}], "stream": True},
        ) as resp:
            assert resp.status_code == 200
            _ = list(resp.iter_lines())

    store: SQLiteMemoryStore = app.state.store
    assert store.snapshot_path("discord-hanako", channel_id="discord-ch2").exists()
    assert store.get_buffer("discord-ch2", scope_type="channel")[0]["key"] == "ハナコの趣味"


# ---------------------------------------------------------------------------
# 5. Extractor context, diff gate, trailing judgment isolation & same-turn
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_channel_extractor_sees_only_channel_memory_and_judge_cannot_touch_user_layer(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, mix_user_memory_in_channel=True)
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)

    # User has private DM memory "秘密の住所"
    store.commit_dream_result("taro", {"秘密の住所": "港区"}, [], trigger="init", mode="llm", merged_buf_items=0, scope_type="user")
    # Channel has shared memory "タロウのペット"
    store.commit_dream_result("ch1", {"タロウのペット": "猫"}, [], trigger="init", mode="llm", merged_buf_items=0, scope_type="channel")

    seen_extract_inputs: list[str] = []

    def fake_extract(_sys: str, user_msg: str) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        seen_extract_inputs.append(user_msg)
        # Backstop proposes same-turn duplicate for タロウのペット
        return [{"key": "タロウのペット", "value": "犬"}], [{"key": "タロウのペット", "action": "replace", "value": "犬"}]

    # Model's trailing judgment tries to retract BOTH user's private key AND channel's key
    reply_with_judge = "犬に変更したよ。\n<<<JUDGE>>>\n" + json.dumps(
        {
            "corrections": [
                {"key": "秘密の住所", "action": "retract"},
                {"key": "タロウのペット", "action": "replace", "value": "犬"},
            ]
        },
        ensure_ascii=False,
    )
    llama = FakeLlamaSlotClient(cfg.snapshot_dir, chat_reply=reply_with_judge, extract_fn=fake_extract)
    engine = MemoryEngine(cfg, store, llama)

    res = await engine.chat(
        "taro",
        [{"role": "user", "content": "ペットは猫じゃなくて犬だよ"}],
        channel_id="ch1",
        speaker_name="タロウ",
    )

    # Extractor only received channel effective state, never "秘密の住所"
    assert len(seen_extract_inputs) == 1
    assert "秘密の住所" not in seen_extract_inputs[0]
    assert "タロウのペット: 猫" in seen_extract_inputs[0]

    # Trailing judgment dropped "秘密の住所" as key_absent; user layer is untouched
    dropped = res["x_cag_judgment"]["flags_dropped"]
    assert any(d["key"] == "秘密の住所" and d["reason"] == "key_absent" for d in dropped)
    assert store.get_hot_base("taro", scope_type="user") == {"秘密の住所": "港区"}
    assert store.list_pending_flags("taro", scope_type="user") == []

    # Backstop duplicate for タロウのペット was deduplicated via same_turn_flags
    assert any(d["key"] == "タロウのペット" and d["reason"] == "same_turn_duplicate" for d in res["x_cag_meta"]["backstop_flags_dropped"])
    ch_flags = store.list_pending_flags("ch1", scope_type="channel")
    assert len(ch_flags) == 1 and ch_flags[0]["key"] == "タロウのペット" and ch_flags[0]["value"] == "犬"


# ---------------------------------------------------------------------------
# 6. Synthesis mix ON/OFF, privacy isolation between A and B, PR #10 prefix
# ---------------------------------------------------------------------------
def test_synthesis_mix_off_on_privacy_and_knowledge_prefix(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, mix_user_memory_in_channel=False)
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"アリス秘密": "秘密A"}, [], trigger="t", mode="llm", merged_buf_items=0, scope_type="user")
    store.commit_dream_result("bob", {"ボブ秘密": "秘密B"}, [], trigger="t", mode="llm", merged_buf_items=0, scope_type="user")
    store.commit_dream_result("ch1", {"共有予定": "金曜19時"}, [], trigger="t", mode="llm", merged_buf_items=0, scope_type="channel")
    store.upsert_doc("doc1", "共通マニュアル本文", "hash1", None, 0)
    store.set_mount("bob", "doc1")

    engine = MemoryEngine(cfg, store, FakeLlamaSlotClient(cfg.snapshot_dir))

    # Mix OFF: neither Alice's nor Bob's user memory appears
    p_bob_off = engine.build_system_prompt("bob", channel_id="ch1", speaker_name="ボブ")
    assert CHANNEL_MEMORY_CONTRACT_PROMPT in p_bob_off
    assert CHANNEL_JUDGE_CONTRACT_PROMPT in p_bob_off
    assert "秘密A" not in p_bob_off
    assert "秘密B" not in p_bob_off
    assert "共有予定: 金曜19時" in p_bob_off
    assert "現在の話者: ボブ" in p_bob_off
    # PR #10 knowledge prefix is still at the very front
    expected_prefix = render_knowledge_prefix("共通マニュアル本文") + KNOWLEDGE_BLOCK_SEPARATOR
    assert p_bob_off.startswith(expected_prefix)

    # Mix ON: Bob sees ONLY Bob's user memory (first) + channel memory (second), NEVER Alice's
    cfg.mix_user_memory_in_channel = True
    p_bob_on = engine.build_system_prompt("bob", channel_id="ch1", speaker_name="ボブ")
    assert p_bob_on.startswith(expected_prefix)
    assert CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT in p_bob_on
    assert "秘密B" in p_bob_on
    assert "秘密A" not in p_bob_on
    assert p_bob_on.index("現在の話者に関する個人記憶") < p_bob_on.index("このチャンネルの共有記憶")

    p_alice_on = engine.build_system_prompt("alice", channel_id="ch1", speaker_name="アリス")
    assert "秘密A" in p_alice_on
    assert "秘密B" not in p_alice_on


# ---------------------------------------------------------------------------
# 7. Dreaming scope separation, dream_prefix coexistence, scheduler debounce
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_channel_dreaming_and_scheduler_isolation(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.05, max_hot_keys=2)
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="llm", merged_buf_items=0, scope_type="user")
    store.append_facts("alice", [{"key": "仕事", "value": "医師"}], scope_type="user")
    store.commit_dream_result(
        "ch1",
        {"タロウの居住地": "東京", "ハナコの居住地": "大阪"},
        [],
        trigger="t",
        mode="llm",
        merged_buf_items=0,
        scope_type="channel",
    )
    store.append_facts(
        "ch1",
        [{"key": "タロウの趣味", "value": "珈琲"}],
        provenance="channel_stated",
        scope_type="channel",
        actor_user_id="taro",
    )

    seen_dream_prompts: list[str] = []

    def consolidate(user_msg: str) -> dict[str, Any]:
        seen_dream_prompts.append(user_msg)
        if "タロウの居住地" in user_msg:
            return {
                "hot_base": {"タロウの居住地": "東京", "ハナコの居住地": "大阪"},
                "demote_to_rag": [{"key": "タロウの趣味", "value": "珈琲"}],
            }
        return {"hot_base": {"居住地": "東京", "仕事": "医師"}, "demote_to_rag": []}

    llama = FakeLlamaSlotClient(cfg.snapshot_dir, consolidate_output=consolidate)
    engine = MemoryEngine(cfg, store, llama)
    sched = DreamScheduler(engine)

    # Channel dream_compact uses CHANNEL_DREAM_CONSOLIDATOR_PROMPT and creates dream_prefix_channel_*.bin
    res_ch = await engine.dream_compact("ch1", trigger="manual", scope_type="channel")
    assert res_ch["scope_type"] == "channel" and res_ch["scope_id"] == "ch1"
    assert store.get_hot_base("alice", scope_type="user") == {"居住地": "東京"}
    assert len(store.get_buffer("alice", scope_type="user")) == 1  # user buffer untouched

    ch_prefixes = list(cfg.snapshot_dir.glob("dream_prefix_channel_*.bin"))
    assert len(ch_prefixes) == 1
    assert any(
        c["kind"] == "complete" and c["messages"][0]["content"] == CHANNEL_DREAM_CONSOLIDATOR_PROMPT.format(max_keys=2) for c in llama.calls
    )

    # User dream_compact creates dream_prefix_user_*.bin without deleting dream_prefix_channel_*.bin
    await engine.dream_compact("alice", trigger="manual", scope_type="user")
    assert len(list(cfg.snapshot_dir.glob("dream_prefix_channel_*.bin"))) == 1
    assert len(list(cfg.snapshot_dir.glob("dream_prefix_user_*.bin"))) == 1

    # Scheduler idle debounce: channel task key is "channel:ch1", user task key is "alice"
    store.append_facts("ch1", [{"key": "共有メモ", "value": "v1"}], scope_type="channel", actor_user_id="taro")
    store.append_facts("alice", [{"key": "メモ", "value": "v2"}], scope_type="user")
    sched.schedule_idle("ch1", scope_type="channel")
    sched.schedule_idle("alice", scope_type="user")
    assert "channel:ch1" in sched._tasks
    assert "alice" in sched._tasks
    await asyncio.sleep(0.15)
    assert store.get_buffer("ch1", scope_type="channel") == []
    assert store.get_buffer("alice", scope_type="user") == []
    await sched.shutdown()


# ---------------------------------------------------------------------------
# 8. KV snapshot separation & invalidation matrix
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_kv_snapshot_separation_and_invalidation(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, mix_user_memory_in_channel=True)
    llama = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(cfg, llama)
    engine: MemoryEngine = app.state.engine
    store: SQLiteMemoryStore = app.state.store

    with TestClient(app) as client:
        # Create DM snapshot and channel snapshot for alice
        await engine.chat("alice", [{"role": "user", "content": "DMです"}])
        await engine.chat("alice", [{"role": "user", "content": "ch1です"}], channel_id="ch1", speaker_name="アリス")
        await engine.chat("bob", [{"role": "user", "content": "ch1ボブです"}], channel_id="ch1", speaker_name="ボブ")

        dm_snap = store.snapshot_path("alice")
        ch_alice_snap = store.snapshot_path("alice", channel_id="ch1")
        ch_bob_snap = store.snapshot_path("bob", channel_id="ch1")
        assert dm_snap.exists() and ch_alice_snap.exists() and ch_bob_snap.exists()
        assert dm_snap != ch_alice_snap

        # Channel dreaming retains channel snapshots for LCP reuse (and keeps DM snapshot)
        store.append_facts("ch1", [{"key": "k", "value": "v"}], scope_type="channel", actor_user_id="alice")
        await engine.dream_compact("ch1", trigger="manual", scope_type="channel")
        assert dm_snap.exists()
        assert ch_alice_snap.exists()
        assert ch_bob_snap.exists()

        # Re-create ch_alice_snap, then toggle mix_user_memory_in_channel via /admin/config
        await engine.chat("alice", [{"role": "user", "content": "ch1です"}], channel_id="ch1", speaker_name="アリス")
        assert ch_alice_snap.exists()
        r_cfg = client.post("/admin/config", json={"mix_user_memory_in_channel": False})
        assert r_cfg.status_code == 200 and r_cfg.json()["mix_user_memory_in_channel"] is False
        assert dm_snap.exists()
        assert not ch_alice_snap.exists()

        # Re-create ch_alice_snap, then mount a doc for alice -> invalidates both DM & chctx for alice
        await engine.chat("alice", [{"role": "user", "content": "ch1です"}], channel_id="ch1", speaker_name="アリス")
        assert ch_alice_snap.exists()
        r_doc = client.post("/admin/docs", json={"doc_id": "d1", "content": "マニュアル"})
        assert r_doc.status_code == 201
        r_mnt = client.put("/admin/mounts/alice", json={"doc_id": "d1"})
        assert r_mnt.status_code == 200
        assert not dm_snap.exists()
        assert not ch_alice_snap.exists()


# ---------------------------------------------------------------------------
# 9. Admin API endpoints
# ---------------------------------------------------------------------------
def test_admin_channels_and_existing_admin_compat(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, api_key="secret-key")
    llama = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        consolidate_output={"hot_base": {"タロウの居住地": "東京"}, "demote_to_rag": [{"key": "旧趣味", "value": "釣り"}]},
    )
    app = create_app(cfg, llama)
    store: SQLiteMemoryStore = app.state.store
    store.append_facts("alice", [{"key": "趣味", "value": "読書"}], scope_type="user")
    store.append_facts("ch-100", [{"key": "タロウの居住地", "value": "東京"}], scope_type="channel", actor_user_id="taro")
    store.record_correction_flags("ch-100", [], scope_type="channel")

    auth = {"Authorization": "Bearer secret-key"}
    with TestClient(app) as client:
        # Auth check
        assert client.get("/admin/channels").status_code == 401
        assert client.get("/admin/channels/ch-100/memory").status_code == 401

        # Invalid channel_id -> 422
        assert client.get("/admin/channels/%20%20/memory", headers=auth).status_code == 422
        assert client.post("/admin/channels/%20%20/dream", headers=auth).status_code == 422

        # Existing /admin/memory/{user_id} compatibility + scope fields
        r_u = client.get("/admin/memory/alice", headers=auth)
        assert r_u.status_code == 200
        ju = r_u.json()
        assert ju["scope_type"] == "user" and ju["scope_id"] == "alice"
        assert [b["key"] for b in ju["buffer"]] == ["趣味"]

        # GET /admin/channels
        r_list = client.get("/admin/channels", headers=auth)
        assert r_list.status_code == 200
        assert r_list.json()["channels"] == [{"channel_id": "ch-100", "hot_keys_count": 0, "buffer_len": 1, "pending_flags_count": 0}]

        # GET /admin/channels/{cid}/memory
        r_cm = client.get("/admin/channels/ch-100/memory", headers=auth)
        assert r_cm.status_code == 200
        jcm = r_cm.json()
        assert jcm["scope_type"] == "channel" and jcm["scope_id"] == "ch-100"
        assert jcm["buffer"][0]["user_id"] == "taro"

        # POST /admin/channels/{cid}/dream + GET /admin/channels/{cid}/cold_rag.jsonl
        r_cd = client.post("/admin/channels/ch-100/dream", headers=auth)
        assert r_cd.status_code == 200
        assert r_cd.json()["scope_type"] == "channel"
        r_rag = client.get("/admin/channels/ch-100/cold_rag.jsonl", headers=auth)
        assert r_rag.status_code == 200
        lines = [json.loads(line) for line in r_rag.text.strip().splitlines()]
        assert len(lines) == 1 and lines[0]["key"] == "旧趣味" and lines[0]["scope_id"] == "ch-100"

        # GET /admin/dream_log includes scope_type & scope_id
        r_log = client.get("/admin/dream_log", headers=auth)
        assert r_log.status_code == 200
        assert r_log.json()["dream_log"][0]["scope_type"] == "channel"
        assert r_log.json()["dream_log"][0]["scope_id"] == "ch-100"

        # POST /admin/dream_all processes both user and channel scopes
        r_all = client.post("/admin/dream_all", json={"force": False}, headers=auth)
        assert r_all.status_code == 200
        assert any(x["scope_type"] == "user" and x["scope_id"] == "alice" for x in r_all.json()["batch_results"])


# ---------------------------------------------------------------------------
# 10. Speaker declaration in channel-context prompts
# ---------------------------------------------------------------------------
def test_speaker_declaration_mixed_on_and_off(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, mix_user_memory_in_channel=True)
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, FakeLlamaSlotClient(cfg.snapshot_dir))

    # Mix ON + speaker name: declaration after invariant contracts (persona + memory contract + judge contract)
    p_on = engine.build_system_prompt("taro", persona_header="人格A", include_judge=True, channel_id="ch1", speaker_name="タロウ")
    decl_taro = "今あなたと話しているのは タロウ です。「私」は タロウ を指します。"
    assert p_on.startswith(f"人格A\n\n{CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT}\n\n{CHANNEL_JUDGE_CONTRACT_PROMPT}\n\n{decl_taro}\n\n")

    # Different speaker name yields a declaration containing that name
    p_hanako = engine.build_system_prompt("hanako", persona_header="人格A", include_judge=True, channel_id="ch1", speaker_name="ハナコ")
    decl_hanako = "今あなたと話しているのは ハナコ です。「私」は ハナコ を指します。"
    assert p_hanako.startswith(f"人格A\n\n{CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT}\n\n{CHANNEL_JUDGE_CONTRACT_PROMPT}\n\n{decl_hanako}\n\n")
    assert decl_taro not in p_hanako

    # Mix OFF + speaker name: declaration after invariant contracts
    cfg.mix_user_memory_in_channel = False
    p_off = engine.build_system_prompt("taro", persona_header="人格A", include_judge=True, channel_id="ch1", speaker_name="タロウ")
    assert p_off.startswith(f"人格A\n\n{CHANNEL_MEMORY_CONTRACT_PROMPT}\n\n{CHANNEL_JUDGE_CONTRACT_PROMPT}\n\n{decl_taro}\n\n")


def test_speaker_declaration_absent_when_speaker_none_or_no_channel(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, mix_user_memory_in_channel=True)
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, FakeLlamaSlotClient(cfg.snapshot_dir))

    # Channel context with speaker_name=None (mix ON): no declaration, no doubled blank line
    p_none_on = engine.build_system_prompt("taro", persona_header="人格A", include_judge=True, channel_id="ch1", speaker_name=None)
    expected_on = "\n".join(
        [
            "人格A",
            "",
            CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT,
            "",
            CHANNEL_JUDGE_CONTRACT_PROMPT,
            "",
            "### 現在の話者に関する個人記憶（現在の話者本人の事実。他の参加者やあなたの属性ではない）",
            "（まだ記録はありません）",
            "",
            "### このチャンネルの共有記憶（複数人の発言・共有事項を含む。主語を区別して扱うこと。あなたの属性ではない）",
            "（まだ記録はありません）",
        ]
    )
    assert p_none_on == expected_on
    assert "今あなたと話しているのは" not in p_none_on
    assert "\n\n\n" not in p_none_on

    # Channel context with speaker_name=None (mix OFF): no declaration, no doubled blank line
    cfg.mix_user_memory_in_channel = False
    p_none_off = engine.build_system_prompt("taro", persona_header="人格A", include_judge=True, channel_id="ch1", speaker_name=None)
    expected_off = "\n".join(
        [
            "人格A",
            "",
            CHANNEL_MEMORY_CONTRACT_PROMPT,
            "",
            CHANNEL_JUDGE_CONTRACT_PROMPT,
            "",
            "### このチャンネルの共有記憶（複数人の発言・共有事項を含む。主語を区別して扱うこと。あなたの属性ではない）",
            "（まだ記録はありません）",
        ]
    )
    assert p_none_off == expected_off
    assert "今あなたと話しているのは" not in p_none_off
    assert "\n\n\n" not in p_none_off

    # No channel context (channel_id=None): no declaration appears even if speaker_name is provided
    p_dm = engine.build_system_prompt("taro", persona_header="人格A", include_judge=True, channel_id=None, speaker_name="タロウ")
    assert "今あなたと話しているのは" not in p_dm
    assert p_dm.startswith(f"人格A\n\n{MEMORY_CONTRACT_PROMPT}")
