from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cag_gateway.main import create_app
from cag_gateway.memory import EXTRACT_MAX_TOKENS, EXTRACTOR_PROMPT, JUDGE_DELIMITER, MemoryEngine
from cag_gateway.scheduler import DreamScheduler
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
        client.post(
            "/v1/chat/completions",
            json={"user": "alice", "messages": [{"role": "user", "content": "福岡にもよく行きます。"}]},
        )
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


# --- Task 1: get_effective_state & same_turn_flags unit tests ---


def test_get_effective_state_combines_hot_buffer_and_pending_flags(store: SQLiteMemoryStore) -> None:
    store.commit_dream_result("alice", {"居住地": "東京", "ペット": "猫"}, [], trigger="t", mode="m", merged_buf_items=0)
    store.append_facts("alice", [{"key": "趣味", "value": "茶"}, {"key": "居住地", "value": "横浜"}])
    store.record_correction_flags(
        "alice",
        [
            {"key": "ペット", "action": "retract"},
            {"key": "趣味", "action": "replace", "value": "コーヒー"},
        ],
    )
    assert store.get_effective_state("alice") == {"居住地": "横浜", "趣味": "コーヒー"}


def test_record_correction_flags_same_turn_duplicate_and_conflict(store: SQLiteMemoryStore) -> None:
    store.commit_dream_result(
        "alice",
        {"居住地": "東京", "ペット": "猫", "趣味": "茶"},
        [],
        trigger="t",
        mode="m",
        merged_buf_items=0,
    )
    # Simulate trailing_judgment already recorded 居住地=replace(大阪) and ペット=retract
    store.record_correction_flags(
        "alice",
        [
            {"key": "居住地", "action": "replace", "value": "大阪"},
            {"key": "ペット", "action": "retract"},
        ],
        source="trailing_judgment",
    )
    same_turn = {"居住地": ("replace", "大阪"), "ペット": ("retract", None)}

    res = store.record_correction_flags(
        "alice",
        [
            {"key": "居住地", "action": "replace", "value": "大阪"},  # same_turn_duplicate
            {"key": "ペット", "action": "retract"},  # same_turn_duplicate
            {"key": "趣味", "action": "replace", "value": "コーヒー"},  # different key -> recorded
        ],
        source="extract_backstop",
        same_turn_flags=same_turn,
    )
    assert res["recorded"] == 1
    assert res["dropped"] == [
        {"key": "居住地", "action": "replace", "reason": "same_turn_duplicate"},
        {"key": "ペット", "action": "retract", "reason": "same_turn_duplicate"},
    ]

    # Conflicts on same turn:
    # - replace V1 vs replace V2 -> same_turn_conflict (first-comer kept)
    # - replace V1 vs retract -> backstop retract overrides first replace
    # - retract vs replace V2 -> backstop replace overrides first retract
    res_conflict = store.record_correction_flags(
        "alice",
        [
            {"key": "居住地", "action": "replace", "value": "大阪市"},
            {"key": "居住地", "action": "retract"},
            {"key": "ペット", "action": "replace", "value": "犬"},
        ],
        source="extract_backstop",
        same_turn_flags=same_turn,
    )
    assert "overridden" not in res
    assert res_conflict["recorded"] == 2
    assert res_conflict["dropped"] == [
        {"key": "居住地", "action": "replace", "reason": "same_turn_conflict"},
    ]
    assert res_conflict["overridden"] == [
        {
            "key": "居住地",
            "action": "retract",
            "superseded_action": "replace",
            "superseded_value": "大阪",
        },
        {
            "key": "ペット",
            "action": "replace",
            "superseded_action": "retract",
            "superseded_value": None,
        },
    ]
    assert store.get_effective_state("alice") == {"ペット": "犬", "趣味": "コーヒー"}
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT key, action, value, status FROM correction_flags WHERE user_id = 'alice' ORDER BY id ASC"
            ).fetchall()
        ]
    assert rows == [
        {"key": "居住地", "action": "replace", "value": "大阪", "status": "superseded"},
        {"key": "ペット", "action": "retract", "value": None, "status": "superseded"},
        {"key": "趣味", "action": "replace", "value": "コーヒー", "status": "pending"},
        {"key": "居住地", "action": "retract", "value": None, "status": "pending"},
        {"key": "ペット", "action": "replace", "value": "犬", "status": "pending"},
    ]


# --- Viewpoint (a): Backstop rescue when trailing judgment is missing or malformed ---


async def test_backstop_rescues_missing_and_malformed_trailing_judgment(tmp_path: Path) -> None:
    for bad_reply in ("大阪に引っ越しました。猫はもういません。", f"了解です。\n{JUDGE_DELIMITER}\n{{broken"):
        sub = tmp_path / ("missing" if "<<<" not in bad_reply else "broken")
        cfg = make_config(sub, idle_dream_sec=0.0)
        store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
        store.commit_dream_result(
            "alice",
            {"居住地": "東京", "ペット": "猫のソラ"},
            [],
            trigger="t",
            mode="m",
            merged_buf_items=0,
        )
        fake = FakeLlamaSlotClient(
            cfg.snapshot_dir,
            chat_reply=bad_reply,
            extract_facts=[{"key": "居住地", "value": "大阪"}],
            extract_corrections=[
                {"key": "居住地", "action": "replace", "value": "大阪"},
                {"key": "ペット", "action": "retract"},
            ],
        )
        eng = MemoryEngine(cfg, store, fake)

        res = await eng.chat("alice", [{"role": "user", "content": "大阪に引っ越しました。猫はもう飼っていません。"}])
        meta = res["x_cag_meta"]
        assert meta["backstop_flags_recorded"] == 2
        assert meta["backstop_flags_dropped"] == []
        assert len(meta["backstop_corrections"]) == 2

        flags = store.list_pending_flags("alice")
        assert len(flags) == 2
        assert all(f["source"] == "extract_backstop" for f in flags)
        assert all(f["evidence_text"] == "大阪に引っ越しました。猫はもう飼っていません。" for f in flags)

        # Dreaming applies both flags (replace + retract) and clears pending_flags
        await eng.dream_compact("alice", trigger="manual")
        hot = store.get_hot_base("alice")
        assert hot["居住地"] == "大阪"
        assert "ペット" not in hot
        assert store.has_pending_flags("alice") is False


# --- Viewpoint (b): Suppress false flags on non-correction turns ---


async def test_backstop_suppresses_false_flags_on_non_correction_turns(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="m", merged_buf_items=0)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir, chat_reply="はい、そうなんですね。")
    eng = MemoryEngine(cfg, store, fake)

    # 1. Chitchat turn (corrections: [])
    res1 = await eng.chat("alice", [{"role": "user", "content": "今日はいい天気ですね。"}])
    assert res1["x_cag_meta"]["backstop_flags_recorded"] == 0
    assert store.has_pending_flags("alice") is False

    # 2. Erroneous replace/retract on absent key -> dropped as key_absent
    fake.extract_corrections = [
        {"key": "車", "action": "replace", "value": "プリウス"},
        {"key": "バイク", "action": "retract"},
    ]
    res2 = await eng.chat("alice", [{"role": "user", "content": "プリウスを買いました。"}])
    assert res2["x_cag_meta"]["backstop_flags_recorded"] == 0
    assert res2["x_cag_meta"]["backstop_flags_dropped"] == [
        {"key": "車", "action": "replace", "reason": "key_absent"},
        {"key": "バイク", "action": "retract", "reason": "key_absent"},
    ]
    assert store.has_pending_flags("alice") is False

    # 3. Replace with same value -> dropped as same_value
    fake.extract_corrections = [{"key": "居住地", "action": "replace", "value": "東京"}]
    res3 = await eng.chat("alice", [{"role": "user", "content": "東京に住んでいます。"}])
    assert res3["x_cag_meta"]["backstop_flags_recorded"] == 0
    assert res3["x_cag_meta"]["backstop_flags_dropped"] == [
        {"key": "居住地", "action": "replace", "reason": "same_value"},
    ]

    # 4. Open WebUI meta task & whitespace -> extractor LLM not called
    fake.calls.clear()
    res4 = await eng.chat("alice", [{"role": "user", "content": "### Task: Generate title"}])
    assert res4["x_cag_meta"]["backstop_flags_recorded"] == 0
    ext_calls = [c for c in fake.calls if "JSON抽出器" in c["messages"][0]["content"]]
    assert ext_calls == []

    fake.calls.clear()
    res5 = await eng.chat("alice", [{"role": "user", "content": "   "}])
    assert res5["x_cag_meta"]["backstop_flags_recorded"] == 0
    ext_calls2 = [c for c in fake.calls if "JSON抽出器" in c["messages"][0]["content"]]
    assert ext_calls2 == []


# --- Viewpoint (c): Deduplication and conflict handling with trailing judgment ---


async def test_backstop_and_trailing_judgment_dedup_conflict_and_same_second_turns(tmp_path: Path) -> None:
    fixed_clock = ["2026-12-05T00:00:00Z"]
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result(
        "alice",
        {"居住地": "東京", "ペット": "猫", "趣味": "茶"},
        [],
        trigger="t",
        mode="m",
        merged_buf_items=0,
    )
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    eng = MemoryEngine(cfg, store, fake, now_fn=lambda: fixed_clock[0])

    # 1 & 2 & 3: Turn 1: trailing_judgment records 居住地=replace(大阪) and ペット=retract;
    # backstop emits exact match for ペット, conflict for 居住地 (大阪市), and rescue for 趣味 (コーヒー)
    fake.chat_reply = (
        f"了解です。\n{JUDGE_DELIMITER}\n"
        '{"corrections": [{"key": "居住地", "action": "replace", "value": "大阪"}, {"key": "ペット", "action": "retract"}]}'
    )
    fake.extract_corrections = [
        {"key": "居住地", "action": "replace", "value": "大阪市"},
        {"key": "ペット", "action": "retract"},
        {"key": "趣味", "action": "replace", "value": "コーヒー"},
    ]
    res1 = await eng.chat("alice", [{"role": "user", "content": "大阪に引っ越し、ペットは手放し、趣味はコーヒーです。"}])
    assert res1["x_cag_meta"]["backstop_flags_recorded"] == 1
    assert res1["x_cag_meta"]["backstop_flags_dropped"] == [
        {"key": "居住地", "action": "replace", "reason": "same_turn_conflict"},
        {"key": "ペット", "action": "retract", "reason": "same_turn_duplicate"},
    ]
    flags = store.list_pending_flags("alice")
    by_key = {f["key"]: f for f in flags}
    assert by_key["居住地"]["value"] == "大阪"
    assert by_key["居住地"]["source"] == "trailing_judgment"
    assert by_key["ペット"]["action"] == "retract"
    assert by_key["ペット"]["source"] == "trailing_judgment"
    assert by_key["趣味"]["value"] == "コーヒー"
    assert by_key["趣味"]["source"] == "extract_backstop"

    # 5. Consecutive Turn 2 within the SAME second (now_fn still 2026-12-05T00:00:00Z):
    # backstop updating 居住地 -> 名古屋 must NOT be blocked by Turn 1's same_turn_flags
    fake.chat_reply = "名古屋ですね。"
    fake.extract_corrections = [{"key": "居住地", "action": "replace", "value": "名古屋"}]
    res2 = await eng.chat("alice", [{"role": "user", "content": "実は名古屋になりました。"}])
    assert res2["x_cag_meta"]["backstop_flags_recorded"] == 1
    assert res2["x_cag_meta"]["backstop_flags_dropped"] == []

    # 4. Trailing judgment dropped by diff gate (same_value) does NOT block backstop retract on same key
    fake.chat_reply = f'了解。\n{JUDGE_DELIMITER}\n{{"corrections": [{{"key": "居住地", "action": "replace", "value": "名古屋"}}]}}'
    fake.extract_corrections = [{"key": "居住地", "action": "retract"}]
    res3 = await eng.chat("alice", [{"role": "user", "content": "居住地は記録しないで。"}])
    assert res3["x_cag_judgment"]["flags_recorded"] == 0
    assert res3["x_cag_meta"]["backstop_flags_recorded"] == 1


# --- Viewpoint (d): Streaming path ---


async def test_stream_backstop_turn_ts_and_pure_retract_idle_dream(tmp_path: Path) -> None:
    import asyncio

    clock = ["2026-12-05T01:00:00Z"]

    class AdvancingClockStreamLlama(FakeLlamaSlotClient):
        async def complete(self, messages: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
            if "JSON抽出器" in messages[0]["content"]:
                clock[0] = "2026-12-05T01:00:05Z"
            return await super().complete(messages, **kw)

    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京", "ペット": "猫"}, [], trigger="t", mode="m", merged_buf_items=0)
    fake = AdvancingClockStreamLlama(
        cfg.snapshot_dir,
        extract_facts=[{"key": "居住地", "value": "大阪"}],
        extract_corrections=[{"key": "居住地", "action": "replace", "value": "大阪"}],
    )
    eng = MemoryEngine(cfg, store, fake, now_fn=lambda: clock[0])

    chunks = [c async for c in eng.chat_stream("alice", [{"role": "user", "content": "大阪に引っ越しました。"}])]
    assert all(JUDGE_DELIMITER.encode() not in c for c in chunks)
    await eng.wait_background_tasks()

    buf = store.get_buffer("alice")
    flags = store.list_pending_flags("alice")
    assert len(buf) == 1
    assert len(flags) == 1
    assert flags[0]["source"] == "extract_backstop"
    assert buf[0]["ts"] == flags[0]["created_at"] == "2026-12-05T01:00:00Z"

    await eng.dream_compact("alice", trigger="manual")
    assert store.get_hot_base("alice")["居住地"] == "大阪"
    assert store.has_pending_flags("alice") is False

    # Pure retract in stream with idle_dream_sec=0.05 fires idle Dreaming even when buffer is empty
    sub2 = tmp_path / "stream_idle"
    cfg2 = make_config(sub2, idle_dream_sec=0.05)
    store2 = SQLiteMemoryStore(cfg2.data_dir / "m.db", cfg2.snapshot_dir)
    store2.commit_dream_result("bob", {"ペット": "猫"}, [], trigger="t", mode="m", merged_buf_items=0)
    fake2 = FakeLlamaSlotClient(
        cfg2.snapshot_dir,
        extract_facts=[],
        extract_corrections=[{"key": "ペット", "action": "retract"}],
    )
    eng2 = MemoryEngine(cfg2, store2, fake2)
    sched = DreamScheduler(eng2)

    _ = [c async for c in eng2.chat_stream("bob", [{"role": "user", "content": "猫はもう飼っていません。"}])]
    await eng2.wait_background_tasks()
    await asyncio.sleep(0.18)
    await sched.shutdown()
    assert "ペット" not in store2.get_hot_base("bob")
    assert store2.has_pending_flags("bob") is False


async def test_stream_failure_records_neither_flags_nor_buffer(tmp_path: Path) -> None:
    class FailingStreamLlama(FakeLlamaSlotClient):
        async def stream_chat(self, *args: Any, **kwargs: Any):  # type: ignore[override]
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            raise RuntimeError("upstream reset")

    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="m", merged_buf_items=0)
    fake = FailingStreamLlama(
        cfg.snapshot_dir,
        extract_facts=[{"key": "居住地", "value": "大阪"}],
        extract_corrections=[{"key": "居住地", "action": "replace", "value": "大阪"}],
    )
    eng = MemoryEngine(cfg, store, fake)
    with pytest.raises(RuntimeError, match="upstream reset"):
        _ = [c async for c in eng.chat_stream("alice", [{"role": "user", "content": "大阪"}])]
    await eng.wait_background_tasks()
    assert store.get_buffer("alice") == []
    assert store.has_pending_flags("alice") is False


# --- Viewpoint (e): Extraction output corruption tolerance ---


@pytest.mark.parametrize(
    ("raw", "expected_facts", "expected_corr"),
    [
        (
            '{"facts": [{"key": "居住地", "value": "大阪"}], "corrections": [{"key": "居住地", "action": "rep',
            [{"key": "居住地", "value": "大阪"}],
            [],
        ),
        (
            '{"facts": [{"key": "趣味", "value": "茶"}], "corrections": "not_a_list"}',
            [{"key": "趣味", "value": "茶"}],
            [],
        ),
        (
            '```json\n{\n  "facts": [{"key": "居住地", "value": "大阪"}],\n  "corrections": [{"key": "居住地", "action": "replace", "value": "大阪"}]\n}\n```',
            [{"key": "居住地", "value": "大阪"}],
            [{"key": "居住地", "action": "replace", "value": "大阪"}],
        ),
        (
            '[{"key": "居住地", "value": "東京"}]',
            [{"key": "居住地", "value": "東京"}],
            [],
        ),
        ("{broken", [], []),
        ("説明文のみ", [], []),
        (
            '{"facts": "broken", "corrections": [{"key": "ペット", "action": "retract"}]}',
            [],
            [{"key": "ペット", "action": "retract"}],
        ),
    ],
)
async def test_parse_extraction_output_and_extract_facts_and_corrections(
    tmp_path: Path,
    raw: str,
    expected_facts: list[dict[str, str]],
    expected_corr: list[dict[str, Any]],
) -> None:
    facts, corr, _warn = MemoryEngine._parse_extraction_output(raw)
    assert facts == expected_facts
    assert corr == expected_corr

    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir, extract_raw_reply=raw)
    eng = MemoryEngine(cfg, store, fake)
    got_facts, got_corr, _timings = await eng.extract_facts_and_corrections("テスト発言")
    assert got_facts == expected_facts
    assert got_corr == expected_corr


# --- Viewpoint (f): Context passing, prompt caching, and self-contamination isolation ---


async def test_extractor_receives_pre_turn_effective_state_and_static_prompt(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京", "ペット": "猫"}, [], trigger="t", mode="m", merged_buf_items=0)
    store.append_facts("alice", [{"key": "趣味", "value": "茶"}])

    fake = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        chat_reply=f'大阪ですね。\n{JUDGE_DELIMITER}\n{{"corrections": [{{"key": "居住地", "action": "replace", "value": "大阪"}}]}}',
    )
    eng = MemoryEngine(cfg, store, fake)
    await eng.chat("alice", [{"role": "user", "content": "大阪に引っ越しました。"}])

    ext_calls = [c for c in fake.calls if "JSON抽出器" in c["messages"][0]["content"]]
    assert len(ext_calls) == 1
    call = ext_calls[0]
    assert call["slot"] == cfg.extract_slot
    assert call["cache_prompt"] is True
    assert call["max_tokens"] == EXTRACT_MAX_TOKENS
    assert call["messages"][0]["content"] == EXTRACTOR_PROMPT
    user_payload = call["messages"][1]["content"]
    # Pre-turn state (東京, 猫, 茶) must be passed even though trailing judgment already flagged 居住地->大阪
    assert "- 居住地: 東京" in user_payload
    assert "- ペット: 猫" in user_payload
    assert "- 趣味: 茶" in user_payload
    assert "ユーザー発言: 大阪に引っ越しました。" in user_payload
    assert "大阪ですね" not in user_payload


# --- Viewpoint (g): Same-turn action-type conflict override & unknown value guards ---


async def test_retract_hobby_action_conflict_override_and_next_turn_context(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"趣味": "三国志"}, [], trigger="t", mode="m", merged_buf_items=0)

    fake = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        chat_reply=f'承知しました。\n{JUDGE_DELIMITER}\n{{"corrections": [{{"key": "趣味", "action": "replace", "value": "やめた"}}]}}',
        extract_facts=[],
        extract_corrections=[{"key": "趣味", "action": "retract"}],
    )
    eng = MemoryEngine(cfg, store, fake)
    res1 = await eng.chat("alice", [{"role": "user", "content": "趣味の三国志だけど、もう読むのをやめたから忘れて。"}])

    meta1 = res1["x_cag_meta"]
    assert meta1["backstop_flags_recorded"] == 1
    assert meta1["backstop_flags_overridden"] == [
        {
            "key": "趣味",
            "action": "retract",
            "superseded_action": "replace",
            "superseded_value": "やめた",
        }
    ]
    pending = store.list_pending_flags("alice")
    assert len(pending) == 1
    assert (pending[0]["key"], pending[0]["action"], pending[0]["source"]) == ("趣味", "retract", "extract_backstop")
    with closing(sqlite3.connect(store.db_path)) as conn:
        statuses = conn.execute("SELECT source, action, status FROM correction_flags WHERE user_id = 'alice' ORDER BY id ASC").fetchall()
    assert statuses == [
        ("trailing_judgment", "replace", "superseded"),
        ("extract_backstop", "retract", "pending"),
    ]

    # Before Dreaming, 趣味 must be gone from effective state and next-turn extractor context.
    assert "趣味" not in store.get_effective_state("alice")
    fake.chat_reply = "こんにちは！"
    fake.extract_corrections = []
    await eng.chat("alice", [{"role": "user", "content": "こんにちは"}])
    ext_calls = [c for c in fake.calls if "JSON抽出器" in c["messages"][0]["content"]]
    assert len(ext_calls) == 2
    assert "趣味" not in ext_calls[1]["messages"][1]["content"]

    await eng.dream_compact("alice", trigger="manual")
    assert "趣味" not in store.get_hot_base("alice")
    assert store.list_pending_flags("alice") == []


async def test_reverse_action_conflict_retract_overridden_by_replace_and_dream(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="m", merged_buf_items=0)

    fake = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        chat_reply=f'大阪ですね。\n{JUDGE_DELIMITER}\n{{"corrections": [{{"key": "居住地", "action": "retract"}}]}}',
        extract_facts=[{"key": "居住地", "value": "大阪"}],
        extract_corrections=[{"key": "居住地", "action": "replace", "value": "大阪"}],
    )
    eng = MemoryEngine(cfg, store, fake)
    res = await eng.chat("alice", [{"role": "user", "content": "東京にはもう住んでなくて、今は大阪だよ"}])

    assert res["x_cag_meta"]["backstop_flags_recorded"] == 1
    assert res["x_cag_meta"]["backstop_flags_overridden"] == [
        {
            "key": "居住地",
            "action": "replace",
            "superseded_action": "retract",
            "superseded_value": None,
        }
    ]
    pending = store.list_pending_flags("alice")
    assert [(f["key"], f["action"], f["value"]) for f in pending] == [("居住地", "replace", "大阪")]

    await eng.dream_compact("alice", trigger="manual")
    assert store.get_hot_base("alice")["居住地"] == "大阪"
    assert store.list_pending_flags("alice") == []


def test_reverse_action_conflict_same_pre_value_keeps_retract(store: SQLiteMemoryStore) -> None:
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="m", merged_buf_items=0)
    store.record_correction_flags("alice", [{"key": "居住地", "action": "retract"}], source="trailing_judgment")
    res = store.record_correction_flags(
        "alice",
        [{"key": "居住地", "action": "replace", "value": "東京"}],
        source="extract_backstop",
        same_turn_flags={"居住地": ("retract", None)},
    )
    assert res == {"recorded": 0, "dropped": [{"key": "居住地", "action": "replace", "reason": "same_value"}]}
    pending = store.list_pending_flags("alice")
    assert [(f["key"], f["action"]) for f in pending] == [("居住地", "retract")]


async def test_same_second_consecutive_turns_override_only_current_turn_flag(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="t", mode="m", merged_buf_items=0)
    same_ts = "2026-12-05T00:00:00Z"

    # Turn 1: replace(居住地, 大阪)
    store.record_correction_flags(
        "alice",
        [{"key": "居住地", "action": "replace", "value": "大阪"}],
        source="trailing_judgment",
        created_at=same_ts,
    )
    # Turn 2 (same second): trailing replace(居住地, 神戸) overridden by backstop retract(居住地)
    store.record_correction_flags(
        "alice",
        [{"key": "居住地", "action": "replace", "value": "神戸"}],
        source="trailing_judgment",
        created_at=same_ts,
    )
    res = store.record_correction_flags(
        "alice",
        [{"key": "居住地", "action": "retract"}],
        source="extract_backstop",
        created_at=same_ts,
        same_turn_flags={"居住地": ("replace", "神戸")},
    )
    assert res["recorded"] == 1
    with closing(sqlite3.connect(store.db_path)) as conn:
        rows = conn.execute("SELECT value, action, status FROM correction_flags WHERE user_id = 'alice' ORDER BY id ASC").fetchall()
    assert rows == [
        ("大阪", "replace", "pending"),
        ("神戸", "replace", "superseded"),
        (None, "retract", "pending"),
    ]
    assert "居住地" not in store.get_effective_state("alice")

    eng = MemoryEngine(cfg, store, FakeLlamaSlotClient(cfg.snapshot_dir))
    await eng.dream_compact("alice", trigger="manual")
    assert "居住地" not in store.get_hot_base("alice")


async def test_unknown_value_blocked_from_trailing_judgment_and_backstop(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"趣味": "三国志"}, [], trigger="t", mode="m", merged_buf_items=0)

    # 1) Recall question turn where trailing judgment invents 趣味/replace='不明'
    fake1 = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        chat_reply=f'趣味は三国志ですね。\n{JUDGE_DELIMITER}\n{{"corrections": [{{"key": "趣味", "action": "replace", "value": "不明"}}]}}',
        extract_facts=[],
        extract_corrections=[],
    )
    eng1 = MemoryEngine(cfg, store, fake1)
    res1 = await eng1.chat("alice", [{"role": "user", "content": "私の趣味は何でしたっけ？"}])
    assert res1["x_cag_judgment"]["flags_recorded"] == 0
    assert res1["x_cag_judgment"]["flags_dropped"] == [{"key": "趣味", "action": "replace", "reason": "unknown_value"}]
    assert store.list_pending_flags("alice") == []

    # 2) Backstop emits unknown fact + unknown replace alongside valid fact
    fake2 = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        chat_reply="エンジニアなんですね。",
        extract_facts=[{"key": "趣味", "value": "不明"}, {"key": "仕事", "value": "エンジニア"}],
        extract_corrections=[{"key": "趣味", "action": "replace", "value": "不明"}],
    )
    eng2 = MemoryEngine(cfg, store, fake2)
    res2 = await eng2.chat("alice", [{"role": "user", "content": "仕事はエンジニアです。"}])
    meta2 = res2["x_cag_meta"]
    assert [(b["key"], b["value"]) for b in store.get_buffer("alice")] == [("仕事", "エンジニア")]
    assert store.list_pending_flags("alice") == []
    assert meta2["backstop_flags_dropped"] == [{"key": "趣味", "action": "replace", "reason": "unknown_value"}]
    assert meta2["facts_dropped_count"] == 1


def test_unknown_replace_does_not_override_valid_retract(store: SQLiteMemoryStore) -> None:
    store.commit_dream_result("alice", {"趣味": "三国志"}, [], trigger="t", mode="m", merged_buf_items=0)
    store.record_correction_flags("alice", [{"key": "趣味", "action": "retract"}], source="trailing_judgment")
    res = store.record_correction_flags(
        "alice",
        [{"key": "趣味", "action": "replace", "value": "不明"}],
        source="extract_backstop",
        same_turn_flags={"趣味": ("retract", None)},
    )
    assert res == {"recorded": 0, "dropped": [{"key": "趣味", "action": "replace", "reason": "unknown_value"}]}
    pending = store.list_pending_flags("alice")
    assert [(f["key"], f["action"]) for f in pending] == [("趣味", "retract")]


async def test_all_unknown_facts_do_not_schedule_idle_dream(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=5.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    scheduled: list[str] = []
    fake = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        chat_reply="なるほど。",
        extract_facts=[{"key": "趣味", "value": "不明"}],
        extract_corrections=[],
    )
    eng = MemoryEngine(cfg, store, fake, on_schedule_idle=scheduled.append)
    res = await eng.chat("alice", [{"role": "user", "content": "テスト"}])
    assert store.get_buffer("alice") == []
    assert scheduled == []
    assert res["x_cag_meta"]["facts_dropped_count"] == 1


async def test_stream_blocks_unknown_facts_and_unknown_corrections(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    store.commit_dream_result("alice", {"趣味": "三国志"}, [], trigger="t", mode="m", merged_buf_items=0)
    fake = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        chat_reply="承知しました。",
        extract_facts=[{"key": "趣味", "value": "不明"}],
        extract_corrections=[{"key": "趣味", "action": "replace", "value": "unknown"}],
    )
    eng = MemoryEngine(cfg, store, fake)
    _ = [c async for c in eng.chat_stream("alice", [{"role": "user", "content": "テスト"}])]
    await eng.wait_background_tasks()
    assert store.get_buffer("alice") == []
    assert store.list_pending_flags("alice") == []
