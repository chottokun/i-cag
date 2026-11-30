from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


MAX_USER_ID_LEN = 64


def sanitize_user_id(user_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", (user_id or "default_user").strip())
    if not cleaned:
        return "default_user"
    if len(cleaned) > MAX_USER_ID_LEN:
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]
        return f"{cleaned[:48]}_{digest}"
    return cleaned


class SQLiteMemoryStore:
    """SQLite (WAL mode) persistence for per-user hot memory, append buffer, Cold RAG archive, and Dream logs."""

    def __init__(self, db_path: Path, snapshot_dir: Path) -> None:
        self.db_path = db_path
        self.snapshot_dir = snapshot_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS hot_memory (
                    user_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, key)
                );

                CREATE TABLE IF NOT EXISTS append_buffer (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    provenance TEXT NOT NULL DEFAULT 'user_stated',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_append_buffer_user ON append_buffer (user_id, id);

                CREATE TABLE IF NOT EXISTS cold_rag_archive (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'dream_demotion',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cold_rag_user ON cold_rag_archive (user_id, id);

                CREATE TABLE IF NOT EXISTS dream_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    trigger TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    merged_buf_items INTEGER NOT NULL,
                    hot_keys_json TEXT NOT NULL,
                    demoted_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def snapshot_name(self, user_id: str) -> str:
        return f"user_{sanitize_user_id(user_id)}_current.bin"

    def snapshot_path(self, user_id: str) -> Path:
        return self.snapshot_dir / self.snapshot_name(user_id)

    def get_hot_base(self, user_id: str) -> dict[str, str]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value FROM hot_memory WHERE user_id = ? ORDER BY updated_at ASC, key ASC",
                (uid,),
            ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    def get_buffer(self, user_id: str) -> list[dict[str, Any]]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, key, value, provenance, created_at FROM append_buffer WHERE user_id = ? ORDER BY id ASC",
                (uid,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "key": r["key"],
                "value": r["value"],
                "provenance": r["provenance"],
                "ts": r["created_at"],
            }
            for r in rows
        ]

    def append_facts(self, user_id: str, facts: list[dict[str, str]], provenance: str = "user_stated") -> int:
        if not facts:
            return 0
        uid = sanitize_user_id(user_id)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO append_buffer (user_id, key, value, provenance, created_at) VALUES (?, ?, ?, ?, ?)",
                [(uid, str(f["key"]), str(f["value"]), provenance, now) for f in facts],
            )
        return len(facts)

    def get_cold_rag(self, user_id: str) -> list[dict[str, Any]]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, user_id, key, value, source, created_at FROM cold_rag_archive WHERE user_id = ? ORDER BY id ASC",
                (uid,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["created_at"],
                "user_id": r["user_id"],
                "key": r["key"],
                "value": r["value"],
                "source": r["source"],
            }
            for r in rows
        ]

    def export_cold_rag_jsonl(self, user_id: str) -> str:
        items = self.get_cold_rag(user_id)
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + ("\n" if items else "")

    def commit_dream_result(
        self,
        user_id: str,
        new_base: dict[str, str],
        demoted: list[dict[str, str]],
        *,
        trigger: str,
        mode: str,
        merged_buf_items: int,
    ) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        now = utc_now_iso()
        demoted_records = [
            {
                "ts": now,
                "user_id": uid,
                "key": str(d["key"]),
                "value": str(d["value"]),
                "source": "dream_demotion",
            }
            for d in demoted
        ]

        with self._connect() as conn:
            conn.execute("DELETE FROM hot_memory WHERE user_id = ?", (uid,))
            conn.executemany(
                "INSERT INTO hot_memory (user_id, key, value, updated_at) VALUES (?, ?, ?, ?)",
                [(uid, str(k), str(v), now) for k, v in new_base.items()],
            )
            conn.execute("DELETE FROM append_buffer WHERE user_id = ?", (uid,))
            if demoted_records:
                conn.executemany(
                    "INSERT INTO cold_rag_archive (user_id, key, value, source, created_at) VALUES (?, ?, ?, ?, ?)",
                    [(r["user_id"], r["key"], r["value"], r["source"], r["ts"]) for r in demoted_records],
                )
            hot_keys = list(new_base.keys())
            conn.execute(
                """
                INSERT INTO dream_logs (user_id, trigger, mode, merged_buf_items, hot_keys_json, demoted_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    trigger,
                    mode,
                    merged_buf_items,
                    json.dumps(hot_keys, ensure_ascii=False),
                    json.dumps(demoted_records, ensure_ascii=False),
                    now,
                ),
            )

        return {
            "ts": now,
            "user_id": uid,
            "trigger": trigger,
            "mode": mode,
            "merged_buf_items": merged_buf_items,
            "hot_keys": hot_keys,
            "demoted_to_rag": demoted_records,
        }

    def list_all_users(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT user_id FROM hot_memory
                UNION
                SELECT DISTINCT user_id FROM append_buffer
                ORDER BY user_id ASC
                """
            ).fetchall()
        return [r["user_id"] for r in rows]

    def list_users_needing_dream(self, max_hot_keys: int) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT user_id FROM append_buffer
                UNION
                SELECT user_id FROM hot_memory GROUP BY user_id HAVING COUNT(*) > ?
                ORDER BY user_id ASC
                """,
                (max_hot_keys,),
            ).fetchall()
        return [r["user_id"] for r in rows]

    def get_dream_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, trigger, mode, merged_buf_items, hot_keys_json, demoted_json, created_at
                FROM dream_logs ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["created_at"],
                "user_id": r["user_id"],
                "trigger": r["trigger"],
                "mode": r["mode"],
                "merged_buf_items": r["merged_buf_items"],
                "hot_keys": json.loads(r["hot_keys_json"]),
                "demoted_to_rag": json.loads(r["demoted_json"]),
            }
            for r in reversed(rows)
        ]
