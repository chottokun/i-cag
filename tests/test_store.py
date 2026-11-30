from __future__ import annotations

import json

import pytest

from cag_gateway.store import SQLiteMemoryStore, sanitize_user_id


@pytest.fixture()
def store(tmp_path) -> SQLiteMemoryStore:
    return SQLiteMemoryStore(db_path=tmp_path / "db" / "m.db", snapshot_dir=tmp_path / "snap")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("alice", "alice"),
        ("../../etc/passwd", ".._.._etc_passwd"),
        ("a b/c\\d", "a_b_c_d"),
        ("", "default_user"),
        ("   ", "default_user"),
        ("ユーザー", "____"),
    ],
)
def test_sanitize_user_id(raw: str, expected: str) -> None:
    assert sanitize_user_id(raw) == expected


def test_snapshot_path_cannot_escape_snapshot_dir(store: SQLiteMemoryStore) -> None:
    p = store.snapshot_path("../../evil")
    assert p.parent == store.snapshot_dir
    assert "/" not in store.snapshot_name("../../evil")


def test_append_and_dream_commit_roundtrip(store: SQLiteMemoryStore) -> None:
    assert store.append_facts("alice", []) == 0
    assert store.append_facts("alice", [{"key": "居住地", "value": "松江市"}, {"key": "趣味", "value": "茶"}]) == 2
    buf = store.get_buffer("alice")
    assert [b["key"] for b in buf] == ["居住地", "趣味"]
    assert buf[0]["provenance"] == "user_stated"

    assert store.list_users_needing_dream(max_hot_keys=5) == ["alice"]

    info = store.commit_dream_result(
        "alice",
        {"居住地": "松江市"},
        [{"key": "趣味", "value": "茶"}],
        trigger="manual",
        mode="llm_consolidate",
        merged_buf_items=2,
    )
    assert info["hot_keys"] == ["居住地"]
    assert store.get_buffer("alice") == []
    assert store.get_hot_base("alice") == {"居住地": "松江市"}
    assert [c["key"] for c in store.get_cold_rag("alice")] == ["趣味"]
    assert store.list_users_needing_dream(max_hot_keys=5) == []
    assert store.list_all_users() == ["alice"]

    lines = store.export_cold_rag_jsonl("alice").splitlines()
    assert json.loads(lines[0])["value"] == "茶"
    assert store.export_cold_rag_jsonl("nobody") == ""

    logs = store.get_dream_logs()
    assert logs[0]["demoted_to_rag"][0]["key"] == "趣味"


def test_list_users_needing_dream_by_hot_overflow(store: SQLiteMemoryStore) -> None:
    store.commit_dream_result("bob", {"a": "1", "b": "2", "c": "3"}, [], trigger="t", mode="m", merged_buf_items=0)
    assert store.list_users_needing_dream(max_hot_keys=2) == ["bob"]
    assert store.list_users_needing_dream(max_hot_keys=3) == []


def test_dream_logs_limit_returns_latest_in_chronological_order(store: SQLiteMemoryStore) -> None:
    for i in range(5):
        store.commit_dream_result("u", {}, [], trigger=f"t{i}", mode="m", merged_buf_items=0)
    logs = store.get_dream_logs(limit=2)
    assert [log["trigger"] for log in logs] == ["t3", "t4"]


def test_user_isolation(store: SQLiteMemoryStore) -> None:
    store.append_facts("alice", [{"key": "k", "value": "secret"}])
    assert store.get_buffer("bob") == []
    assert store.get_hot_base("bob") == {}


def test_sanitize_user_id_truncates_long_ids() -> None:
    from cag_gateway.store import MAX_USER_ID_LEN

    long_a = "u" * 120 + "_a"
    long_b = "u" * 120 + "_b"
    sa = sanitize_user_id(long_a)
    sb = sanitize_user_id(long_b)
    assert len(sa) <= MAX_USER_ID_LEN
    assert len(sb) <= MAX_USER_ID_LEN
    assert sa != sb
