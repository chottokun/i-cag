from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from cag_gateway.knowledge import (
    KNOWLEDGE_BLOCK_SEPARATOR,
    KNOWLEDGE_PREWARM_STUB,
    knowledge_prefix_hash,
    render_knowledge_prefix,
)
from cag_gateway.main import create_app
from cag_gateway.memory import MemoryEngine
from cag_gateway.store import SQLiteMemoryStore
from tests.fakes import FakeLlamaSlotClient, make_config


def _make_client(
    tmp_path: Path,
    fake: FakeLlamaSlotClient | None = None,
    **cfg_overrides: Any,
) -> tuple[TestClient, FakeLlamaSlotClient]:
    cfg = make_config(tmp_path, **cfg_overrides)
    client_fake = fake or FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=client_fake)  # type: ignore[arg-type]
    return TestClient(app), client_fake


def test_registry_crud_and_validation(tmp_path: Path) -> None:
    tc, _fake = _make_client(tmp_path, api_key="secret-key")
    headers = {"Authorization": "Bearer secret-key"}

    with tc:
        # Unauthorized without key
        r_unauth = tc.get("/admin/docs")
        assert r_unauth.status_code == 401

        # Create with explicit doc_id
        r1 = tc.post(
            "/admin/docs",
            json={"doc_id": "manual_v1", "content": "保証期間は2年間です。\r\nサポート窓口は平日9-17時です。"},
            headers=headers,
        )
        assert r1.status_code == 201
        d1 = r1.json()
        assert d1["doc_id"] == "manual_v1"
        assert d1["snapshot_status"] == "ready"
        assert d1["snapshot_filename"].startswith("doc_manual_v1_")
        assert d1["snapshot_bytes"] > 0
        assert d1["budget"]["used_bytes"] == d1["snapshot_bytes"]

        # Duplicate doc_id -> 409
        r_dup = tc.post(
            "/admin/docs",
            json={"doc_id": "manual_v1", "content": "別内容"},
            headers=headers,
        )
        assert r_dup.status_code == 409
        assert r_dup.json()["error"]["code"] == "doc_already_exists"

        # Auto-generated doc_id
        r2 = tc.post("/admin/docs", json={"content": "自動IDのテスト文書"}, headers=headers)
        assert r2.status_code == 201
        d2 = r2.json()
        assert d2["doc_id"].startswith("doc_")
        assert len(d2["doc_id"]) == 16

        # List docs excludes content
        r_list = tc.get("/admin/docs", headers=headers)
        assert r_list.status_code == 200
        body = r_list.json()
        assert len(body["docs"]) == 2
        for item in body["docs"]:
            assert "content" not in item
            assert "mounted_users" in item
        assert body["budget"]["used_bytes"] == d1["snapshot_bytes"] + d2["snapshot_bytes"]

        # Detail includes normalized content
        r_det = tc.get("/admin/docs/manual_v1", headers=headers)
        assert r_det.status_code == 200
        assert r_det.json()["content"] == "保証期間は2年間です。\nサポート窓口は平日9-17時です。"

        # Missing doc -> 404
        r_missing = tc.get("/admin/docs/nonexistent", headers=headers)
        assert r_missing.status_code == 404
        assert r_missing.json()["error"]["code"] == "doc_not_found"

        # Invalid doc_id -> 422
        for bad_id in ["../etc", ".hidden", "a..b", "a/b", "x" * 65]:
            r_bad = tc.post("/admin/docs", json={"doc_id": bad_id, "content": "ok"}, headers=headers)
            assert r_bad.status_code == 422

        # Empty / whitespace content -> 422
        for bad_content in ["", "   \n\t  "]:
            r_empty = tc.post("/admin/docs", json={"doc_id": "valid_id", "content": bad_content}, headers=headers)
            assert r_empty.status_code == 422


def test_doc_update_noop_and_invalidation(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)  # type: ignore[arg-type]

    with TestClient(app) as tc:
        r1 = tc.post("/admin/docs", json={"doc_id": "guide", "content": "初期知識A"})
        assert r1.status_code == 201
        old_snap = r1.json()["snapshot_filename"]
        old_hash = r1.json()["prefix_hash"]

        tc.put("/admin/mounts/alice", json={"doc_id": "guide"})
        r_chat1 = tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "こんにちは"}], "user": "alice"})
        assert r_chat1.status_code == 200
        assert (cfg.snapshot_dir / "user_alice_current.bin").exists()

        # Identical content (only CRLF difference) -> no-op, 0 prefill calls
        calls_before = len(fake.calls)
        r_noop = tc.put("/admin/docs/guide", json={"content": "初期知識A"})
        assert r_noop.status_code == 200
        assert r_noop.json()["rebuilt"] is False
        assert r_noop.json()["prefix_hash"] == old_hash
        assert len(fake.calls) == calls_before

        # Updated content -> rebuilt, old doc snap deleted, user cache invalidated
        r_upd = tc.put("/admin/docs/guide", json={"content": "更新知識B"})
        assert r_upd.status_code == 200
        upd = r_upd.json()
        assert upd["rebuilt"] is True
        assert upd["prefix_hash"] != old_hash
        assert not (cfg.snapshot_dir / old_snap).exists()
        assert (cfg.snapshot_dir / upd["snapshot_filename"]).exists()
        assert not (cfg.snapshot_dir / "user_alice_current.bin").exists()

        # Next chat restores new doc snapshot
        fake.slot_actions.clear()
        r_chat2 = tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "教えて"}], "user": "alice"})
        assert r_chat2.status_code == 200
        assert ("restore", {"filename": upd["snapshot_filename"]}) in fake.slot_actions


def test_doc_delete_unmounted_and_force(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)  # type: ignore[arg-type]

    with TestClient(app) as tc:
        r1 = tc.post("/admin/docs", json={"doc_id": "d_free", "content": "自由削除"})
        snap1 = r1.json()["snapshot_filename"]
        size1 = r1.json()["snapshot_bytes"]
        r_del1 = tc.delete("/admin/docs/d_free")
        assert r_del1.status_code == 200
        assert r_del1.json() == {"deleted": True, "doc_id": "d_free", "unmounted_users": [], "freed_bytes": size1}
        assert not (cfg.snapshot_dir / snap1).exists()

        r2 = tc.post("/admin/docs", json={"doc_id": "d_busy", "content": "使用中"})
        snap2 = r2.json()["snapshot_filename"]
        size2 = r2.json()["snapshot_bytes"]
        tc.put("/admin/mounts/alice", json={"doc_id": "d_busy"})
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "user": "alice"})
        assert (cfg.snapshot_dir / "user_alice_current.bin").exists()

        # Without force -> 409
        r_conflict = tc.delete("/admin/docs/d_busy")
        assert r_conflict.status_code == 409
        err = r_conflict.json()["error"]
        assert err["code"] == "doc_in_use"
        assert err["details"]["mounted_users"] == ["alice"]
        assert (cfg.snapshot_dir / snap2).exists()

        # With force=true -> unmounts, invalidates user cache, deletes doc & file
        r_force = tc.delete("/admin/docs/d_busy?force=true")
        assert r_force.status_code == 200
        assert r_force.json() == {"deleted": True, "doc_id": "d_busy", "unmounted_users": ["alice"], "freed_bytes": size2}
        assert not (cfg.snapshot_dir / snap2).exists()
        assert not (cfg.snapshot_dir / "user_alice_current.bin").exists()
        assert tc.get("/admin/mounts/alice").json()["mounted"] is False


def test_disk_budget_enforcement_and_rollback(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, doc_snapshot_budget_bytes=100)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir, doc_snapshot_size_fn=lambda _p: 60)
    app = create_app(config=cfg, llama_client=fake)  # type: ignore[arg-type]

    with TestClient(app) as tc:
        # First doc: 60 bytes <= 100 -> OK
        r1 = tc.post("/admin/docs", json={"doc_id": "d1", "content": "文書1"})
        assert r1.status_code == 201
        d1_snap = r1.json()["snapshot_filename"]

        # Second doc: 60 + 60 = 120 > 100 -> 507, no leftover file
        r2 = tc.post("/admin/docs", json={"doc_id": "d2", "content": "文書2"})
        assert r2.status_code == 507
        err = r2.json()["error"]
        assert err["code"] == "doc_snapshot_budget_exceeded"
        assert err["details"] == {"budget_bytes": 100, "used_bytes": 60, "required_bytes": 60, "available_bytes": 40}
        assert tc.get("/admin/docs/d2").status_code == 404
        assert [p.name for p in cfg.snapshot_dir.glob("doc_*.bin")] == [d1_snap]

        # Update d1 with 80 bytes: (60 - 60) + 80 = 80 <= 100 -> OK (old size offset!)
        fake.doc_snapshot_size_fn = lambda _p: 80
        r_upd_ok = tc.put("/admin/docs/d1", json={"content": "文書1改"})
        assert r_upd_ok.status_code == 200
        d1_snap_v2 = r_upd_ok.json()["snapshot_filename"]
        assert d1_snap_v2 != d1_snap
        assert not (cfg.snapshot_dir / d1_snap).exists()
        assert (cfg.snapshot_dir / d1_snap_v2).exists()

        # Update d1 with 120 bytes -> 507, old d1_snap_v2 intact
        fake.doc_snapshot_size_fn = lambda _p: 120
        r_upd_fail = tc.put("/admin/docs/d1", json={"content": "文書1巨大"})
        assert r_upd_fail.status_code == 507
        assert tc.get("/admin/docs/d1").json()["content"] == "文書1改"
        assert [p.name for p in cfg.snapshot_dir.glob("doc_*.bin")] == [d1_snap_v2]


def test_eviction_and_degraded_fallback_recovery(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)  # type: ignore[arg-type]

    with TestClient(app) as tc:
        # Alice chats -> active_user == "alice"
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "私は東京に住んでいます"}], "user": "alice"})
        assert app.state.engine.active_user == "alice"

        # Register doc while alice is active -> must evict alice, reset active_user, build doc
        fake.slot_actions.clear()
        r_doc = tc.post("/admin/docs", json={"doc_id": "d1", "content": "知識1"})
        assert r_doc.status_code == 201
        assert app.state.engine.active_user is None
        assert app.state.engine.active_doc_key is None
        assert ("save", {"filename": "user_alice_current.bin"}) in fake.slot_actions

        # Alice's next chat restores user_alice_current.bin
        fake.slot_actions.clear()
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "元気？"}], "user": "alice"})
        assert ("restore", {"filename": "user_alice_current.bin"}) in fake.slot_actions

        # Degraded build on backend failure
        fake.fail_doc_prefill = True
        r_deg = tc.post("/admin/docs", json={"doc_id": "d_deg", "content": "縮退知識"})
        assert r_deg.status_code == 201
        deg = r_deg.json()
        assert deg["snapshot_status"] == "degraded"
        assert deg["snapshot_filename"] is None
        assert deg["snapshot_bytes"] == 0
        assert "warning" in deg

        # Mount degraded doc and chat -> works without doc restore
        tc.put("/admin/mounts/bob", json={"doc_id": "d_deg"})
        fake.slot_actions.clear()
        r_bob = tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "質問"}], "user": "bob"})
        assert r_bob.status_code == 200
        assert not any(act == "restore" and str(pl.get("filename", "")).startswith("doc_") for act, pl in fake.slot_actions)

        # Recover backend and PUT same content -> rebuilds to ready
        fake.fail_doc_prefill = False
        r_rec = tc.put("/admin/docs/d_deg", json={"content": "縮退知識"})
        assert r_rec.status_code == 200
        assert r_rec.json()["rebuilt"] is True
        assert r_rec.json()["snapshot_status"] == "ready"
        assert r_rec.json()["snapshot_bytes"] > 0


def test_mount_persistence_across_restart(tmp_path: Path) -> None:
    cfg1 = make_config(tmp_path)
    fake1 = FakeLlamaSlotClient(cfg1.snapshot_dir)
    app1 = create_app(config=cfg1, llama_client=fake1)  # type: ignore[arg-type]
    with TestClient(app1) as tc1:
        r_doc = tc1.post("/admin/docs", json={"doc_id": "persist_doc", "content": "永続知識"})
        snap_name = r_doc.json()["snapshot_filename"]
        tc1.put("/admin/mounts/alice", json={"doc_id": "persist_doc"})

    # Simulate restart with new create_app pointing to same data_dir & snapshot_dir
    cfg2 = make_config(tmp_path)
    fake2 = FakeLlamaSlotClient(cfg2.snapshot_dir)
    app2 = create_app(config=cfg2, llama_client=fake2)  # type: ignore[arg-type]
    with TestClient(app2) as tc2:
        r_mnt = tc2.get("/admin/mounts/alice")
        assert r_mnt.status_code == 200
        assert r_mnt.json()["mounted"] is True
        assert r_mnt.json()["doc_id"] == "persist_doc"

        r_chat = tc2.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "user": "alice"})
        assert r_chat.status_code == 200
        assert ("restore", {"filename": snap_name}) in fake2.slot_actions

        r_unmnt = tc2.delete("/admin/mounts/alice")
        assert r_unmnt.status_code == 200
        assert r_unmnt.json() == {"user_id": "alice", "mounted": False, "unmounted_doc_id": "persist_doc"}

    # Restart again -> unmount persisted
    cfg3 = make_config(tmp_path)
    fake3 = FakeLlamaSlotClient(cfg3.snapshot_dir)
    app3 = create_app(config=cfg3, llama_client=fake3)  # type: ignore[arg-type]
    with TestClient(app3) as tc3:
        assert tc3.get("/admin/mounts/alice").json()["mounted"] is False


def test_template_byte_exact_prefix_match(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)  # type: ignore[arg-type]
    content = "製品Alphaの電池寿命は48時間です。"
    expected_prefix = render_knowledge_prefix(content) + KNOWLEDGE_BLOCK_SEPARATOR

    with TestClient(app) as tc:
        tc.post("/admin/docs", json={"doc_id": "alpha", "content": content})
        prewarm_call = [c for c in fake.calls if c["slot"] == cfg.chat_slot][-1]
        prewarm_sys = prewarm_call["messages"][0]["content"]
        assert prewarm_sys == expected_prefix + KNOWLEDGE_PREWARM_STUB

        tc.put("/admin/mounts/alice", json={"doc_id": "alpha"})
        tc.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "カスタム人格A"},
                    {"role": "user", "content": "私は東京に住んでいます"},
                ],
                "user": "alice",
            },
        )
        chat_call_1 = [c for c in fake.calls if c["slot"] == cfg.chat_slot][-1]
        chat_sys_1 = chat_call_1["messages"][0]["content"]
        assert chat_sys_1.startswith(expected_prefix)
        assert "カスタム人格A" in chat_sys_1

        # Different persona & accumulated facts -> prefix bytes remain identical
        tc.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "カスタム人格B"},
                    {"role": "user", "content": "電池寿命は？"},
                ],
                "user": "alice",
            },
        )
        chat_call_2 = [c for c in fake.calls if c["slot"] == cfg.chat_slot][-1]
        chat_sys_2 = chat_call_2["messages"][0]["content"]
        assert chat_sys_2.startswith(expected_prefix)
        assert chat_sys_1[: len(expected_prefix)] == chat_sys_2[: len(expected_prefix)]


def test_slot_conflict_resolution_and_stream_finalize_guard(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)  # type: ignore[arg-type]

    with TestClient(app) as tc:
        d1 = tc.post("/admin/docs", json={"doc_id": "doc1", "content": "知識1"}).json()
        d2 = tc.post("/admin/docs", json={"doc_id": "doc2", "content": "知識2"}).json()
        tc.put("/admin/mounts/alice", json={"doc_id": "doc1"})

        # 1) First turn mounted doc1 -> erase + restore(doc1)
        fake.slot_actions.clear()
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "t1"}], "user": "alice"})
        assert fake.slot_actions == [
            ("erase", {}),
            ("restore", {"filename": d1["snapshot_filename"]}),
            ("save", {"filename": "user_alice_current.bin"}),
        ]

        # 2) Consecutive turn -> RAM hit (save only, no erase/restore)
        fake.slot_actions.clear()
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "t2"}], "user": "alice"})
        assert fake.slot_actions == [("save", {"filename": "user_alice_current.bin"})]

        # 3) Another user chats, then alice returns -> restore(user_alice_current.bin)
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "bob"}], "user": "bob"})
        fake.slot_actions.clear()
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "t3"}], "user": "alice"})
        assert fake.slot_actions == [
            ("erase", {}),
            ("restore", {"filename": "user_alice_current.bin"}),
            ("save", {"filename": "user_alice_current.bin"}),
        ]

        # 4) Switch alice doc1 -> doc2 -> restore(doc2)
        tc.put("/admin/mounts/alice", json={"doc_id": "doc2"})
        fake.slot_actions.clear()
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "t4"}], "user": "alice"})
        assert fake.slot_actions == [
            ("erase", {}),
            ("restore", {"filename": d2["snapshot_filename"]}),
            ("save", {"filename": "user_alice_current.bin"}),
        ]

        # 5) Unmount alice -> erase + restore compiled base prefix (built on bob's turn)
        tc.delete("/admin/mounts/alice")
        fake.slot_actions.clear()
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "t5"}], "user": "alice"})
        assert len(fake.slot_actions) == 3
        assert fake.slot_actions[0] == ("erase", {})
        assert fake.slot_actions[1][0] == "restore"
        assert fake.slot_actions[1][1]["filename"].startswith("base_prefix_dm_")
        assert fake.slot_actions[2] == ("save", {"filename": "user_alice_current.bin"})


async def test_stream_finalize_expected_doc_key_guard(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    store = SQLiteMemoryStore(cfg.data_dir / "cag_memory.db", cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, fake)  # type: ignore[arg-type]

    d1 = await engine.register_doc("知識1", doc_id="d1")
    await engine.mount_doc("alice", "d1")
    fake.slot_actions.clear()

    # Simulate _finalize_stream_turn running AFTER mount was switched to another doc
    engine.active_user = "alice"
    engine.active_doc_key = ("d2", "other_hash")
    await engine._finalize_stream_turn("alice", "hello", expected_doc_key=("d1", d1["prefix_hash"]))

    assert not any(act == "save" and pl.get("filename") == "user_alice_current.bin" for act, pl in fake.slot_actions)
    assert store.get_user_snapshot_meta("alice") is None


def test_dreaming_separation_and_lcp_cache_hit(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, max_buffer_items=5, max_hot_keys=5)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir, simulate_lcp_cache=True)
    app = create_app(config=cfg, llama_client=fake)  # type: ignore[arg-type]
    doc_content = "社内規定：有給休暇は入社初日から付与されます。"
    expected_prefix = render_knowledge_prefix(doc_content) + KNOWLEDGE_BLOCK_SEPARATOR

    with TestClient(app) as tc:
        d = tc.post("/admin/docs", json={"doc_id": "hr_policy", "content": doc_content}).json()
        snap_path = cfg.snapshot_dir / d["snapshot_filename"]
        snap_bytes_before = snap_path.read_bytes()
        tc.put("/admin/mounts/alice", json={"doc_id": "hr_policy"})

        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "私は東京に住んでいます"}], "user": "alice"})
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "趣味はコーヒーです"}], "user": "alice"})

        chat_calls_before = [c for c in fake.calls if c["slot"] == cfg.chat_slot]
        sys_before_dream = chat_calls_before[-1]["messages"][0]["content"]

        fake.slot_actions.clear()
        calls_before_dream = len(fake.calls)
        r_dream = tc.post("/admin/dream/alice")
        assert r_dream.status_code == 200

        # Dreaming pre-warm restored doc_*.bin right before chat_slot complete
        assert ("restore", {"filename": d["snapshot_filename"]}) in fake.slot_actions
        dream_calls = fake.calls[calls_before_dream:]
        extract_calls = [c for c in dream_calls if c["slot"] == cfg.extract_slot]
        for ec in extract_calls:
            joined = " ".join(str(m.get("content", "")) for m in ec["messages"])
            assert doc_content not in joined

        # Dreaming pre-warm system prompt starts with exact prefix
        dream_chat_calls = [c for c in dream_calls if c["slot"] == cfg.chat_slot]
        assert len(dream_chat_calls) == 1
        sys_dream_prewarm = dream_chat_calls[0]["messages"][0]["content"]
        assert sys_dream_prewarm.startswith(expected_prefix)
        assert sys_before_dream[: len(expected_prefix)] == sys_dream_prewarm[: len(expected_prefix)]

        # Post-dream chat hits LCP cache >= len(expected_prefix)
        r_after = tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "有給はいつから？"}], "user": "alice"})
        assert r_after.status_code == 200
        assert r_after.json()["timings"]["cache_n"] >= len(expected_prefix)

        # doc_*.bin & knowledge_docs unchanged
        assert snap_path.read_bytes() == snap_bytes_before
        assert tc.get("/admin/docs/hr_policy").json()["prefix_hash"] == knowledge_prefix_hash(doc_content)


def test_legacy_db_migration_and_snapshot_compat(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    db_path = cfg.data_dir / "cag_memory.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)

    # Create legacy DB with only the 5 original tables and a hot_memory row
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
        CREATE TABLE append_buffer (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'user_stated',
            created_at TEXT NOT NULL
        );
        CREATE TABLE cold_rag_archive (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'dream_demotion',
            created_at TEXT NOT NULL
        );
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
        INSERT INTO hot_memory (user_id, key, value, updated_at)
        VALUES ('alice', '居住地', '札幌', '2026-01-01T00:00:00Z');
        """
    )
    conn.close()

    # Legacy user snapshot exists without user_snapshot_meta row
    (cfg.snapshot_dir / "user_alice_current.bin").write_bytes(b"LEGACY_SNAP")

    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)  # type: ignore[arg-type]
    with TestClient(app) as tc:
        assert app.state.store.get_hot_base("alice") == {"居住地": "札幌"}
        assert app.state.store.list_docs() == []

        r_chat = tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "こんにちは"}], "user": "alice"})
        assert r_chat.status_code == 200
        assert ("restore", {"filename": "user_alice_current.bin"}) in fake.slot_actions
