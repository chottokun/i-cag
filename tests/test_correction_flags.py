from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cag_gateway.main import create_app
from cag_gateway.memory import JUDGE_DELIMITER, MemoryEngine
from cag_gateway.store import SQLiteMemoryStore
from tests.fakes import FakeLlamaSlotClient, make_config


@pytest.fixture()
def store(tmp_path: Path) -> SQLiteMemoryStore:
    return SQLiteMemoryStore(db_path=tmp_path / "db" / "m.db", snapshot_dir=tmp_path / "snap")


def test_record_correction_flags_validation_ignores_invalid_entries(store: SQLiteMemoryStore) -> None:
    store.append_facts("alice", [{"key": "居住地", "value": "東京"}])
    invalid: list[Any] = [
        "not_a_dict",
        None,
        {"key": None, "action": "retract"},
        {"key": 123, "action": "retract"},
        {"key": "   ", "action": "retract"},
        {"key": "居住地", "action": None},
        {"key": "居住地", "action": "delete"},
        {"key": "居住地", "action": "replace", "value": None},
        {"key": "居住地", "action": "replace", "value": 42},
        {"key": "居住地", "action": "replace", "value": "   "},
    ]
    res = store.record_correction_flags("alice", invalid)
    assert res == {"recorded": 0, "dropped": []}
    assert store.has_pending_flags("alice") is False


def test_record_correction_flags_diff_gate_and_pending_folding(store: SQLiteMemoryStore) -> None:
    # hot: 居住地=東京, buffer: 趣味=茶 (buffer-only fact is part of effective state)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="m", merged_buf_items=0)
    store.append_facts("alice", [{"key": "趣味", "value": "茶"}])

    res = store.record_correction_flags(
        "alice",
        [
            {"key": "居住地", "action": "replace", "value": "東京"},  # same_value vs hot
            {"key": "趣味", "action": "replace", "value": "茶"},  # same_value vs buffer
            {"key": "存在しない", "action": "retract"},  # key_absent (retract)
            {"key": "存在しない", "action": "replace", "value": "x"},  # key_absent (replace)
            {"key": "趣味", "action": "replace", "value": "コーヒー"},  # valid change
            {"key": "趣味", "action": "replace", "value": "コーヒー"},  # same_value vs folded pending
            {"key": "居住地", "action": "retract"},  # valid retract
            {"key": "居住地", "action": "replace", "value": "大阪"},  # key_absent after folded retract
        ],
    )
    assert res["recorded"] == 2
    assert res["dropped"] == [
        {"key": "居住地", "action": "replace", "reason": "same_value"},
        {"key": "趣味", "action": "replace", "reason": "same_value"},
        {"key": "存在しない", "action": "retract", "reason": "key_absent"},
        {"key": "存在しない", "action": "replace", "reason": "key_absent"},
        {"key": "趣味", "action": "replace", "reason": "same_value"},
        {"key": "居住地", "action": "replace", "reason": "key_absent"},
    ]

    # Subsequent call sees already-persisted pending flags folded into effective state
    res2 = store.record_correction_flags(
        "alice",
        [{"key": "趣味", "action": "replace", "value": "コーヒー"}],
    )
    assert res2 == {
        "recorded": 0,
        "dropped": [{"key": "趣味", "action": "replace", "reason": "same_value"}],
    }


def test_has_pending_flags_and_list_users_needing_dream(store: SQLiteMemoryStore) -> None:
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="m", merged_buf_items=0)
    assert store.has_pending_flags("alice") is False
    assert store.list_users_needing_dream(max_hot_keys=5) == []

    rec = store.record_correction_flags("alice", [{"key": "居住地", "action": "replace", "value": "大阪"}])
    assert rec["recorded"] == 1
    assert store.has_pending_flags("alice") is True
    assert store.list_users_needing_dream(max_hot_keys=5) == ["alice"]

    demoted: list[dict[str, str]] = []
    new_base = {"居住地": "東京"}
    applied, skipped = store.resolve_flags_for_base("alice", new_base, [], max_hot_keys=5, demoted=demoted)
    assert len(applied) == 1
    assert skipped == []
    assert store.has_pending_flags("alice") is False
    assert store.list_users_needing_dream(max_hot_keys=5) == []


def test_resolve_flags_for_base_apply_supersede_and_demote(store: SQLiteMemoryStore) -> None:
    store.commit_dream_result(
        "alice",
        {"k1": "v1", "k2": "v2", "k3": "v3"},
        [],
        trigger="t",
        mode="m",
        merged_buf_items=0,
    )
    rec = store.record_correction_flags(
        "alice",
        [
            {"key": "k1", "action": "retract"},
            {"key": "k2", "action": "replace", "value": "v2_new"},
            {"key": "k3", "action": "replace", "value": "v3_old_flag"},
        ],
    )
    assert rec["recorded"] == 3

    new_base = {"k1": "v1", "k2": "v2", "k3": "v3_latest", "k4": "v4"}
    buf = [{"key": "k3", "value": "v3_latest", "ts": "9999-12-31T23:59:59Z"}]
    demoted: list[dict[str, str]] = []

    applied, skipped = store.resolve_flags_for_base("alice", new_base, buf, max_hot_keys=2, demoted=demoted)

    assert applied == [
        {"key": "k1", "action": "retract", "value": None},
        {"key": "k2", "action": "replace", "value": "v2_new"},
    ]
    assert skipped == [
        {"key": "k3", "action": "replace", "reason": "superseded_by_newer_append"},
    ]
    assert new_base == {"k3": "v3_latest", "k4": "v4"}
    assert demoted == [{"key": "k2", "value": "v2_new"}]
    assert store.has_pending_flags("alice") is False


def test_split_judgment_variants() -> None:
    # 1) No delimiter
    res_plain: dict[str, Any] = {"choices": [{"message": {"content": "通常の回答です。"}}]}
    assert MemoryEngine._split_judgment(res_plain) == {"present": False}
    assert res_plain["choices"][0]["message"]["content"] == "通常の回答です。"

    # 2) Valid JSON object
    res_ok: dict[str, Any] = {
        "choices": [
            {"message": {"content": f'承知しました。  \n{JUDGE_DELIMITER}\n{{"corrections": [{{"key": "居住地", "action": "retract"}}]}}'}}
        ]
    }
    out_ok = MemoryEngine._split_judgment(res_ok)
    assert out_ok == {"present": True, "ok": True, "judgment": {"corrections": [{"key": "居住地", "action": "retract"}]}}
    assert res_ok["choices"][0]["message"]["content"] == "承知しました。"

    # 3) Non-dict JSON
    res_list: dict[str, Any] = {"choices": [{"message": {"content": f"秘密の本文\n{JUDGE_DELIMITER}\n[1, 2, 3]"}}]}
    out_list = MemoryEngine._split_judgment(res_list)
    assert out_list["present"] is True
    assert out_list["ok"] is False
    assert out_list["error"] == "judgment_not_object"
    assert "content" not in out_list
    assert out_list["content_len"] == len("秘密の本文\n")
    assert res_list["choices"][0]["message"]["content"] == "秘密の本文"

    # 4) Broken JSON
    res_bad: dict[str, Any] = {"choices": [{"message": {"content": f"回答\n{JUDGE_DELIMITER}\n{{not-json"}}]}
    out_bad = MemoryEngine._split_judgment(res_bad)
    assert out_bad["present"] is True
    assert out_bad["ok"] is False
    assert out_bad["raw"] == "{not-json"
    assert res_bad["choices"][0]["message"]["content"] == "回答"

    # 5) Fenced and multiline JSON object
    res_fenced: dict[str, Any] = {
        "choices": [
            {
                "message": {
                    "content": (
                        f"承知しました。\n{JUDGE_DELIMITER}\n"
                        "```json\n"
                        "{\n"
                        '  "corrections": [\n'
                        '    {"key": "居住地", "action": "replace", "value": "大阪"}\n'
                        "  ]\n"
                        "}\n"
                        "```"
                    )
                }
            }
        ]
    }
    out_fenced = MemoryEngine._split_judgment(res_fenced)
    assert out_fenced == {
        "present": True,
        "ok": True,
        "judgment": {"corrections": [{"key": "居住地", "action": "replace", "value": "大阪"}]},
    }
    assert res_fenced["choices"][0]["message"]["content"] == "承知しました。"

    # 6) Multiline JSON object without fence
    res_multiline: dict[str, Any] = {
        "choices": [
            {
                "message": {
                    "content": (f'承知しました。\n{JUDGE_DELIMITER}\n{{\n  "corrections": [{{"key": "趣味", "action": "retract"}}]\n}}')
                }
            }
        ]
    }
    out_multiline = MemoryEngine._split_judgment(res_multiline)
    assert out_multiline == {
        "present": True,
        "ok": True,
        "judgment": {"corrections": [{"key": "趣味", "action": "retract"}]},
    }


def test_chat_integration_records_flag_and_applies_on_dream(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        # Turn 1: establish fact in buffer
        r1 = client.post(
            "/v1/chat/completions",
            json={"user": "alice", "messages": [{"role": "user", "content": "東京に住んでいます。"}]},
        )
        assert r1.status_code == 200
        assert r1.json()["x_cag_judgment"] == {"present": False}

        # Turn 2: reply includes trailing judgment replacing 居住地 -> 大阪
        fake.chat_reply = (
            f'大阪への転居ですね。\n{JUDGE_DELIMITER}\n{{"corrections": [{{"key": "居住地", "action": "replace", "value": "大阪"}}]}}'
        )
        r2 = client.post(
            "/v1/chat/completions",
            json={"user": "alice", "messages": [{"role": "user", "content": "大阪に引っ越しました。"}]},
        )
        assert r2.status_code == 200
        body = r2.json()
        assert body["choices"][0]["message"]["content"] == "大阪への転居ですね。"
        assert JUDGE_DELIMITER not in body["choices"][0]["message"]["content"]
        assert body["x_cag_judgment"]["present"] is True
        assert body["x_cag_judgment"]["ok"] is True
        assert body["x_cag_judgment"]["flags_recorded"] == 1
        assert body["x_cag_judgment"]["flags_dropped"] == []

        # Pending flag with evidence_text is visible via /admin/memory/{user_id} before Dreaming
        mem_before = client.get("/admin/memory/alice").json()
        assert mem_before["pending_flags"] == [
            {
                "key": "居住地",
                "action": "replace",
                "value": "大阪",
                "source": "trailing_judgment",
                "evidence_text": "大阪に引っ越しました。",
                "created_at": mem_before["pending_flags"][0]["created_at"],
            }
        ]

        # Dreaming applies the pending flag to hot_base
        dream_res = client.post("/admin/dream/alice")
        assert dream_res.status_code == 200
        mem = client.get("/admin/memory/alice").json()
        assert mem["hot_base"]["居住地"] == "大阪"
        assert mem["pending_flags"] == []


def test_stream_prompt_excludes_judge_contract(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "user": "alice",
                "stream": True,
                "messages": [{"role": "user", "content": "こんにちは"}],
            },
        )
        assert r.status_code == 200

    stream_calls = [c for c in fake.calls if c["kind"] == "stream"]
    assert len(stream_calls) == 1
    assert JUDGE_DELIMITER not in stream_calls[0]["messages"][0]["content"]


def test_dream_prefix_snapshot_saved_and_restored(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        client.post(
            "/v1/chat/completions",
            json={"user": "alice", "messages": [{"role": "user", "content": "東京に住んでいます。"}]},
        )
        fake.slot_actions.clear()

        # First dream builds and saves dream_prefix_*.bin
        d1 = client.post("/admin/dream/alice")
        assert d1.status_code == 200
        prefix_files = list(cfg.snapshot_dir.glob("dream_prefix_*.bin"))
        assert len(prefix_files) == 1
        prefix_name = prefix_files[0].name
        assert ("save", {"filename": prefix_name}) in fake.slot_actions

        # Second dream restores the existing prefix snapshot without rebuilding
        fake.slot_actions.clear()
        d2 = client.post("/admin/dream/alice")
        assert d2.status_code == 200
        assert ("restore", {"filename": prefix_name}) in fake.slot_actions
        assert ("save", {"filename": prefix_name}) not in fake.slot_actions


async def test_same_turn_append_does_not_supersede_same_turn_flag_even_when_clock_advances(tmp_path: Path) -> None:
    clock = ["2026-12-03T12:00:00Z"]

    class AdvancingClockLlama(FakeLlamaSlotClient):
        async def complete(self, messages: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
            if "JSON抽出器" in messages[0]["content"]:
                # Simulate extraction finishing 5 seconds after chat turn started
                clock[0] = "2026-12-03T12:00:05Z"
                return {
                    "choices": [{"message": {"content": '[{"key": "居住地", "value": "東京周辺"}]'}}],
                    "timings": {"cache_n": 0, "prompt_n": 10},
                }
            return await super().complete(messages, **kw)

    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="m", merged_buf_items=0)
    fake = AdvancingClockLlama(cfg.snapshot_dir)
    fake.chat_reply = (
        f'大阪への転居ですね。\n{JUDGE_DELIMITER}\n{{"corrections": [{{"key": "居住地", "action": "replace", "value": "大阪"}}]}}'
    )
    eng = MemoryEngine(cfg, store, fake, now_fn=lambda: clock[0])

    # Same turn: flag & append share turn_ts=12:00:00Z despite extractor advancing clock to 12:00:05Z
    await eng.chat("alice", [{"role": "user", "content": "大阪に引っ越しました。"}])
    buf = store.get_buffer("alice")
    flags = store.list_pending_flags("alice")
    assert len(buf) == 1
    assert len(flags) == 1
    assert buf[0]["ts"] == flags[0]["created_at"] == "2026-12-03T12:00:00Z"

    # Dreaming applies the same-turn flag instead of superseding it
    await eng.dream_compact("alice", trigger="manual")
    assert store.get_hot_base("alice")["居住地"] == "大阪"
    assert store.has_pending_flags("alice") is False

    # Subsequent turn append (later turn_ts) DOES supersede an older pending flag
    clock[0] = "2026-12-03T12:00:10Z"
    store.record_correction_flags(
        "alice",
        [{"key": "居住地", "action": "replace", "value": "名古屋"}],
        created_at="2026-12-03T12:00:10Z",
    )
    fake.chat_reply = "了解しました。"
    clock[0] = "2026-12-03T12:00:20Z"
    await eng.chat("alice", [{"role": "user", "content": "やっぱり東京周辺に戻りました。"}])
    await eng.dream_compact("alice", trigger="manual")
    # The flag must NOT apply (superseded by the later append). The fake
    # consolidator returns a fixed base, so assert non-application rather
    # than the appended value landing in hot.
    assert store.get_hot_base("alice")["居住地"] != "名古屋"
    assert store.has_pending_flags("alice") is False


def test_correction_flags_evidence_text_migration_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "db" / "legacy.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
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
        VALUES ('alice', '居住地', 'replace', '大阪', 'trailing_judgment', 'pending', '2026-12-03T00:00:00Z');
        """
    )
    conn.close()

    # First init migrates the existing table without losing rows
    store1 = SQLiteMemoryStore(db_path=db_path, snapshot_dir=tmp_path / "snap")
    flags = store1.list_pending_flags("alice")
    assert len(flags) == 1
    assert flags[0]["key"] == "居住地"
    assert flags[0]["evidence_text"] is None

    # Second init is idempotent
    store2 = SQLiteMemoryStore(db_path=db_path, snapshot_dir=tmp_path / "snap")
    assert len(store2.list_pending_flags("alice")) == 1
