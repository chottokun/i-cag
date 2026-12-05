from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cag_gateway.main import create_app
from cag_gateway.memory import MemoryEngine
from cag_gateway.scheduler import DreamScheduler
from cag_gateway.store import SQLiteMemoryStore
from tests.fakes import FakeLlamaSlotClient, make_config


def _setup_engine(
    tmp_path: Path,
    *,
    max_hot_keys: int = 30,
    fail_consolidate_json: bool = False,
    consolidate_output: dict[str, Any] | None = None,
) -> tuple[MemoryEngine, SQLiteMemoryStore, FakeLlamaSlotClient]:
    cfg = make_config(tmp_path, max_hot_keys=max_hot_keys, idle_dream_sec=0.0)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    fake = FakeLlamaSlotClient(
        cfg.snapshot_dir,
        fail_consolidate_json=fail_consolidate_json,
        consolidate_output=consolidate_output,
    )
    return MemoryEngine(cfg, store, fake), store, fake


async def test_guard_blocks_ungrounded_demotion_case_e(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    eng, store, fake = _setup_engine(tmp_path)
    store.commit_dream_result(
        "alice",
        {"名前": "タケシ", "ペット": "タロ(犬)"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.append_facts("alice", [{"key": "好み", "value": "メロンパンが好き"}])
    fake.consolidate_output = {
        "hot_base": {"名前": "タケシ", "好み": "メロンパンが好き"},
        "demote_to_rag": [{"key": "ペット", "value": "タロ(犬)"}],
    }

    with caplog.at_level(logging.WARNING, logger="cag_gateway.memory"):
        info = await eng.dream_compact("alice", trigger="manual")

    assert info["mode"] == "llm_consolidate"
    assert info["demotion_blocked"] == [{"key": "ペット", "value": "タロ(犬)", "origin": "demoted", "reason": "demotion_blocked"}]
    assert store.get_hot_base("alice") == {
        "名前": "タケシ",
        "好み": "メロンパンが好き",
        "ペット": "タロ(犬)",
    }
    assert store.get_cold_rag("alice") == []
    assert any("cag dream demotion_blocked" in rec.message for rec in caplog.records)


async def test_guard_blocks_ungrounded_drop_case_f(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path)
    store.commit_dream_result(
        "alice",
        {"名前": "タケシ", "居住地": "松江市", "ペット": "タロ(犬)"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.append_facts("alice", [{"key": "好み", "value": "メロンパン"}])
    fake.consolidate_output = {
        "hot_base": {"名前": "タケシ", "好み": "メロンパン"},
        "demote_to_rag": [],
    }

    info = await eng.dream_compact("alice", trigger="manual")

    assert store.get_hot_base("alice") == {
        "名前": "タケシ",
        "好み": "メロンパン",
        "居住地": "松江市",
        "ペット": "タロ(犬)",
    }
    assert store.get_cold_rag("alice") == []
    blocked = info["demotion_blocked"]
    assert len(blocked) == 2
    assert {r["key"] for r in blocked} == {"居住地", "ペット"}
    assert all(r["origin"] == "dropped" and r["reason"] == "demotion_blocked" for r in blocked)


@pytest.mark.parametrize("new_allergy_val", ["サーモン", "サーモンアレルギー"])
async def test_guard_allows_contradicted_deletion_case_b(tmp_path: Path, new_allergy_val: str) -> None:
    eng, store, fake = _setup_engine(tmp_path)
    store.commit_dream_result(
        "alice",
        {"名前": "タケシ", "好きな食べ物": "サーモン"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.append_facts("alice", [{"key": "アレルギー", "value": new_allergy_val}])
    fake.consolidate_output = {
        "hot_base": {"名前": "タケシ", "アレルギー": new_allergy_val},
        "demote_to_rag": [],
    }

    info = await eng.dream_compact("alice", trigger="manual")

    hot = store.get_hot_base("alice")
    assert "好きな食べ物" not in hot
    assert hot["アレルギー"] == new_allergy_val
    assert store.get_cold_rag("alice") == []
    assert "demotion_blocked" not in info


async def test_guard_allows_value_surviving_key_merge_and_protects_single_char(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path)
    store.commit_dream_result(
        "alice",
        {"名前": "タケシ", "趣味": "読書", "週末": "カフェ巡り", "血液型": "A"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.append_facts(
        "alice",
        [
            {"key": "趣味", "value": "読書・カフェ巡り"},
            {"key": "仕事", "value": "AI開発"},
        ],
    )
    fake.consolidate_output = {
        "hot_base": {"名前": "タケシ", "趣味": "読書・カフェ巡り", "仕事": "AI開発"},
        "demote_to_rag": [],
    }

    info = await eng.dream_compact("alice", trigger="manual")

    hot = store.get_hot_base("alice")
    assert "週末" not in hot
    assert hot["血液型"] == "A"
    assert info["demotion_blocked"] == [{"key": "血液型", "value": "A", "origin": "dropped", "reason": "demotion_blocked"}]


async def test_guard_allows_normal_update_case_a(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path)
    store.commit_dream_result(
        "alice",
        {"名前": "タケシ", "ペット": "猫のソラ"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.append_facts("alice", [{"key": "ペット", "value": "犬"}])
    fake.consolidate_output = {
        "hot_base": {"名前": "タケシ", "ペット": "犬"},
        "demote_to_rag": [],
    }

    info = await eng.dream_compact("alice", trigger="manual")

    assert store.get_hot_base("alice") == {"名前": "タケシ", "ペット": "犬"}
    assert store.get_cold_rag("alice") == []
    assert "demotion_blocked" not in info


async def test_guard_allows_legitimate_overflow_demotion(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path, max_hot_keys=3)
    store.commit_dream_result(
        "alice",
        {"A": "1", "B": "2", "C": "3"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.append_facts("alice", [{"key": "D", "value": "4"}])
    fake.consolidate_output = {
        "hot_base": {"A": "1", "B": "2", "D": "4"},
        "demote_to_rag": [{"key": "C", "value": "3"}],
    }

    info = await eng.dream_compact("alice", trigger="manual")

    assert store.get_hot_base("alice") == {"A": "1", "B": "2", "D": "4"}
    assert [r["key"] for r in store.get_cold_rag("alice")] == ["C"]
    assert "demotion_blocked" not in info


async def test_guard_dynamic_cap_on_excessive_ungrounded_demotion(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path, max_hot_keys=3)
    store.commit_dream_result(
        "alice",
        {"A": "1", "B": "2", "C": "3"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.append_facts("alice", [{"key": "D", "value": "4"}])
    fake.consolidate_output = {
        "hot_base": {"A": "1", "D": "4"},
        "demote_to_rag": [{"key": "B", "value": "2"}, {"key": "C", "value": "3"}],
    }

    info = await eng.dream_compact("alice", trigger="manual")

    hot = store.get_hot_base("alice")
    assert len(hot) == 3
    assert set(hot.keys()) == {"A", "D", "C"}
    assert [r["key"] for r in store.get_cold_rag("alice")] == ["B"]
    assert info["demotion_blocked"] == [{"key": "C", "value": "3", "origin": "demoted", "reason": "demotion_blocked"}]


async def test_guard_respects_pending_retract_flag_and_cleans_demoted(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path)
    store.commit_dream_result(
        "alice",
        {"名前": "タケシ", "ペット": "猫"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.record_correction_flags(
        "alice",
        [{"key": "ペット", "action": "retract"}],
        created_at="2026-12-05T00:00:00Z",
    )
    store.append_facts("alice", [{"key": "趣味", "value": "読書"}], created_at="2026-12-05T00:01:00Z")
    fake.consolidate_output = {
        "hot_base": {"名前": "タケシ", "趣味": "読書"},
        "demote_to_rag": [{"key": "ペット", "value": "猫"}],
    }

    info = await eng.dream_compact("alice", trigger="manual")

    assert "demotion_blocked" not in info
    assert "ペット" not in store.get_hot_base("alice")
    assert store.get_cold_rag("alice") == []
    assert not store.has_pending_flags("alice")


async def test_empty_buffer_without_flags_skips_consolidation(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, max_hot_keys=3, idle_dream_sec=0.0)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        store: SQLiteMemoryStore = app.state.store
        store.commit_dream_result(
            "alice",
            {"名前": "タケシ"},
            [],
            trigger="seed",
            mode="llm_consolidate",
            merged_buf_items=0,
        )
        logs_before = len(store.get_dream_logs())

        resp = client.post("/admin/dream/alice")
        assert resp.status_code == 200
        info = resp.json()

        assert info["mode"] == "skipped_empty"
        assert info["user_id"] == "alice"
        assert info["trigger"] == "manual_endpoint"
        assert info["merged_buf_items"] == 0
        assert info["hot_keys"] == ["名前"]
        assert info["demoted_to_rag"] == []
        assert fake.calls == []
        assert fake.slot_actions == []
        assert len(store.get_dream_logs()) == logs_before
        assert store.get_hot_base("alice") == {"名前": "タケシ"}


async def test_empty_buffer_with_hot_overflow_does_not_skip(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path, max_hot_keys=2)
    store.commit_dream_result(
        "alice",
        {"A": "1", "B": "2", "C": "3"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.commit_dream_result(
        "bob",
        {"X": "1", "Y": "2", "Z": "3"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )

    def _by_user(user_msg: str) -> dict[str, Any]:
        if '"A"' in user_msg:
            return {"hot_base": {"A": "1", "B": "2"}, "demote_to_rag": [{"key": "C", "value": "3"}]}
        return {"hot_base": {"X": "1", "Y": "2"}, "demote_to_rag": [{"key": "Z", "value": "3"}]}

    fake.consolidate_output = _by_user

    info_alice = await eng.dream_compact("alice", trigger="manual")
    assert info_alice["mode"] == "llm_consolidate"
    assert len(store.get_hot_base("alice")) == 2
    assert [r["key"] for r in store.get_cold_rag("alice")] == ["C"]

    scheduler = DreamScheduler(eng)
    batch_results = await scheduler.dream_all_pending(force=False)
    assert len(batch_results) == 1
    assert batch_results[0]["user_id"] == "bob"
    assert batch_results[0]["mode"] == "llm_consolidate"
    assert len(store.get_hot_base("bob")) == 2
    assert [r["key"] for r in store.get_cold_rag("bob")] == ["Z"]


async def test_empty_buffer_with_pending_flag_does_not_skip(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path, max_hot_keys=3)
    store.commit_dream_result(
        "alice",
        {"名前": "タケシ", "ペット": "猫"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.record_correction_flags("alice", [{"key": "ペット", "action": "retract"}])
    fake.consolidate_output = {
        "hot_base": {"名前": "タケシ", "ペット": "猫"},
        "demote_to_rag": [],
    }

    info = await eng.dream_compact("alice", trigger="manual")

    assert info["mode"] == "llm_consolidate"
    assert store.get_hot_base("alice") == {"名前": "タケシ"}
    assert not store.has_pending_flags("alice")


async def test_dream_all_force_bypasses_empty_skip(tmp_path: Path) -> None:
    eng, store, fake = _setup_engine(tmp_path, max_hot_keys=3)
    store.commit_dream_result(
        "alice",
        {"名前": "タケシ"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    fake.consolidate_output = {
        "hot_base": {"名前": "タケシ"},
        "demote_to_rag": [],
    }

    scheduler = DreamScheduler(eng)
    results = await scheduler.dream_all_pending(force=True)

    assert len(results) == 1
    assert results[0]["mode"] == "llm_consolidate"
    assert len(fake.calls) > 0


async def test_fallback_and_existing_behaviors_intact(tmp_path: Path) -> None:
    # 1) Deterministic fallback + overflow demotion
    eng, store, _fake = _setup_engine(tmp_path / "fb", max_hot_keys=2, fail_consolidate_json=True)
    store.commit_dream_result(
        "alice",
        {"A": "1", "B": "2"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store.append_facts("alice", [{"key": "C", "value": "3"}])

    info = await eng.dream_compact("alice", trigger="manual")

    assert info["mode"] == "deterministic_fallback"
    assert "demotion_blocked" not in info
    assert store.get_hot_base("alice") == {"B": "2", "C": "3"}
    assert [r["key"] for r in store.get_cold_rag("alice")] == ["A"]

    # 2) replace flag triggers overflow truncation in resolve_flags_for_base
    eng2, store2, fake2 = _setup_engine(tmp_path / "rep", max_hot_keys=2)
    store2.commit_dream_result(
        "alice",
        {"A": "1", "B": "2"},
        [],
        trigger="seed",
        mode="llm_consolidate",
        merged_buf_items=0,
    )
    store2.append_facts("alice", [{"key": "C", "value": "draft"}], created_at="2026-12-05T00:00:00Z")
    store2.append_facts("alice", [{"key": "B", "value": "2b"}], created_at="2026-12-05T00:02:00Z")
    res = store2.record_correction_flags(
        "alice",
        [{"key": "C", "action": "replace", "value": "3"}],
        created_at="2026-12-05T00:01:00Z",
    )
    assert res["recorded"] == 1
    fake2.consolidate_output = {
        "hot_base": {"A": "1", "B": "2b"},
        "demote_to_rag": [],
    }

    info2 = await eng2.dream_compact("alice", trigger="manual")

    assert info2["mode"] == "llm_consolidate"
    assert store2.get_hot_base("alice") == {"B": "2b", "C": "3"}
    assert [r["key"] for r in store2.get_cold_rag("alice")] == ["A"]
    assert not store2.has_pending_flags("alice")
