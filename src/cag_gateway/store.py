from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

logger = logging.getLogger(__name__)


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _ts_gt(a: str, b: str) -> bool:
    """Compare two ISO-8601 UTC timestamps, tolerating mixed precision and naive/aware formats."""
    if not a or not b:
        return a > b
    try:
        dt_a = datetime.fromisoformat(a.replace("Z", "+00:00"))
        dt_b = datetime.fromisoformat(b.replace("Z", "+00:00"))
        if dt_a.tzinfo is None:
            dt_a = dt_a.replace(tzinfo=UTC)
        if dt_b.tzinfo is None:
            dt_b = dt_b.replace(tzinfo=UTC)
        return dt_a > dt_b
    except (ValueError, TypeError):
        return a > b


ScopeType = Literal["user", "channel"]
MAX_USER_ID_LEN = 64
MAX_CHANNEL_ID_LEN = 64

UNKNOWN_VALUE_MARKERS: frozenset[str] = frozenset(
    {
        # 日本語の未知・欠損マーカー（NFKC 正規化後）
        "不明",
        "不詳",
        "未確認",
        "未設定",
        "情報なし",
        "わからない",
        "分からない",
        "(不明)",  # 「（不明）」も NFKC で一致
        "(なし)",  # EXTRACTOR_PROMPT 入力テンプレートの「（なし）」エコー対策
        # 英語・JSON の欠損マーカー（casefold 後）
        "unknown",
        "n/a",
        "none",
        "null",
        "undefined",
        "nil",
        "unset",
        # 記号プレースホルダ（NFKC 正規化後）
        "?",  # 「？」も NFKC で一致
        "-",
        "--",
        "---",
        "—",
        "―",
    }
)


def is_unknown_value(value: str) -> bool:
    """Return True if value is empty or an exact-match unknown/placeholder marker."""
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    return not normalized or normalized in UNKNOWN_VALUE_MARKERS


def _sanitize_scope_token(raw: str, max_len: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw)
    has_non_ascii = any(ord(ch) > 127 for ch in raw)
    no_alnum = not any(ch.isalnum() for ch in cleaned)
    if has_non_ascii or no_alnum or len(cleaned) > max_len:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        prefix_limit = min(48, max(1, max_len - len(digest) - 1))
        return f"{cleaned[:prefix_limit]}_{digest}"
    return cleaned


def sanitize_user_id(user_id: str) -> str:
    raw = (user_id or "default_user").strip()
    if not raw:
        return "default_user"
    return _sanitize_scope_token(raw, MAX_USER_ID_LEN)


def sanitize_channel_id(channel_id: str | None) -> str | None:
    if not channel_id or not channel_id.strip():
        return None
    return _sanitize_scope_token(channel_id.strip(), MAX_CHANNEL_ID_LEN)


def _normalize_scope_id(scope_type: ScopeType, raw_id: str) -> str:
    if scope_type == "user":
        return sanitize_user_id(raw_id)
    if scope_type == "channel":
        cid = sanitize_channel_id(raw_id)
        if cid is None:
            raise ValueError("channel_id must not be empty")
        return cid
    raise ValueError(f"Unsupported scope_type: {scope_type!r}")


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
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS hot_memory (
                    scope_type TEXT NOT NULL DEFAULT 'user',
                    scope_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (scope_type, scope_id, key)
                );

                CREATE TABLE IF NOT EXISTS append_buffer (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    scope_type TEXT NOT NULL DEFAULT 'user',
                    scope_id TEXT NOT NULL DEFAULT '',
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    provenance TEXT NOT NULL DEFAULT 'user_stated',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_append_buffer_user ON append_buffer (user_id, id);

                CREATE TABLE IF NOT EXISTS cold_rag_archive (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    scope_type TEXT NOT NULL DEFAULT 'user',
                    scope_id TEXT NOT NULL DEFAULT '',
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'dream_demotion',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cold_rag_user ON cold_rag_archive (user_id, id);

                CREATE TABLE IF NOT EXISTS dream_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    scope_type TEXT NOT NULL DEFAULT 'user',
                    scope_id TEXT NOT NULL DEFAULT '',
                    trigger TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    merged_buf_items INTEGER NOT NULL,
                    hot_keys_json TEXT NOT NULL,
                    demoted_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS correction_flags (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    scope_type TEXT NOT NULL DEFAULT 'user',
                    scope_id TEXT NOT NULL DEFAULT '',
                    key TEXT NOT NULL,
                    action TEXT NOT NULL,
                    value TEXT,
                    source TEXT NOT NULL DEFAULT 'trailing_judgment',
                    evidence_text TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    applied_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_correction_flags_user ON correction_flags (user_id, status, id);

                CREATE TABLE IF NOT EXISTS knowledge_docs (
                    doc_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    prefix_hash TEXT NOT NULL,
                    snapshot_filename TEXT,
                    snapshot_bytes INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ready',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_mounts (
                    scope_type TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    mounted_at TEXT NOT NULL,
                    PRIMARY KEY (scope_type, scope_id),
                    FOREIGN KEY (doc_id) REFERENCES knowledge_docs(doc_id)
                );
                CREATE INDEX IF NOT EXISTS idx_knowledge_mounts_doc ON knowledge_mounts (doc_id);

                CREATE TABLE IF NOT EXISTS user_snapshot_meta (
                    user_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL DEFAULT '',
                    doc_id TEXT,
                    doc_prefix_hash TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, channel_id)
                );
                """
            )
            conn.execute("BEGIN")

            # 1) hot_memory primary key migration
            hot_cols = {row["name"] for row in conn.execute("PRAGMA table_info(hot_memory)").fetchall()}
            if "scope_type" not in hot_cols:
                conn.execute(
                    """
                    CREATE TABLE hot_memory_v2 (
                        scope_type TEXT NOT NULL DEFAULT 'user',
                        scope_id TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (scope_type, scope_id, key)
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO hot_memory_v2 (scope_type, scope_id, key, value, updated_at)
                    SELECT 'user', user_id, key, value, updated_at FROM hot_memory
                    """
                )
                conn.execute("DROP TABLE hot_memory")
                conn.execute("ALTER TABLE hot_memory_v2 RENAME TO hot_memory")

            # 2) append_buffer / cold_rag_archive / correction_flags / dream_logs migrations
            for table, update_sql in (
                ("append_buffer", "UPDATE append_buffer SET scope_id = user_id WHERE scope_id = ''"),
                ("cold_rag_archive", "UPDATE cold_rag_archive SET scope_id = user_id WHERE scope_id = ''"),
                ("correction_flags", "UPDATE correction_flags SET scope_id = user_id WHERE scope_id = ''"),
                ("dream_logs", "UPDATE dream_logs SET scope_id = user_id WHERE scope_id = ''"),
            ):
                t_cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if "scope_type" not in t_cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN scope_type TEXT NOT NULL DEFAULT 'user'")
                if "scope_id" not in t_cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN scope_id TEXT NOT NULL DEFAULT ''")
                if table == "correction_flags" and "evidence_text" not in t_cols:
                    conn.execute("ALTER TABLE correction_flags ADD COLUMN evidence_text TEXT")
                conn.execute(update_sql)

            conn.execute("CREATE INDEX IF NOT EXISTS idx_append_buffer_scope ON append_buffer (scope_type, scope_id, id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cold_rag_scope ON cold_rag_archive (scope_type, scope_id, id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_correction_flags_scope ON correction_flags (scope_type, scope_id, status, id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_dream_logs_scope ON dream_logs (scope_type, scope_id, id)")

            # 3) user_snapshot_meta migration
            meta_cols = {row["name"] for row in conn.execute("PRAGMA table_info(user_snapshot_meta)").fetchall()}
            if "channel_id" not in meta_cols:
                conn.execute(
                    """
                    CREATE TABLE user_snapshot_meta_v2 (
                        user_id TEXT NOT NULL,
                        channel_id TEXT NOT NULL DEFAULT '',
                        doc_id TEXT,
                        doc_prefix_hash TEXT,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (user_id, channel_id)
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO user_snapshot_meta_v2 (user_id, channel_id, doc_id, doc_prefix_hash, updated_at)
                    SELECT user_id, '', doc_id, doc_prefix_hash, updated_at FROM user_snapshot_meta
                    """
                )
                conn.execute("DROP TABLE user_snapshot_meta")
                conn.execute("ALTER TABLE user_snapshot_meta_v2 RENAME TO user_snapshot_meta")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_snapshot_meta_channel ON user_snapshot_meta (channel_id)")

    def snapshot_name(self, user_id: str, *, channel_id: str | None = None) -> str:
        uid = sanitize_user_id(user_id)
        cid = sanitize_channel_id(channel_id)
        if cid is None:
            return f"user_{uid}_current.bin"
        digest = hashlib.sha256(f"{uid}\x00{cid}".encode()).hexdigest()[:12]
        return f"chctx_{uid[:24]}_{cid[:24]}_{digest}_current.bin"

    def snapshot_path(self, user_id: str, *, channel_id: str | None = None) -> Path:
        return self.snapshot_dir / self.snapshot_name(user_id, channel_id=channel_id)

    def doc_snapshot_name(self, doc_id: str, prefix_hash: str) -> str:
        return f"doc_{doc_id}_{prefix_hash[:16]}.bin"

    def doc_snapshot_path(self, doc_id: str, prefix_hash: str) -> Path:
        return self.snapshot_dir / self.doc_snapshot_name(doc_id, prefix_hash)

    def get_hot_base(self, target_id: str, *, scope_type: ScopeType = "user") -> dict[str, str]:
        sid = _normalize_scope_id(scope_type, target_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value FROM hot_memory WHERE scope_type = ? AND scope_id = ? ORDER BY updated_at ASC, key ASC",
                (scope_type, sid),
            ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    def get_buffer(self, target_id: str, *, scope_type: ScopeType = "user") -> list[dict[str, Any]]:
        sid = _normalize_scope_id(scope_type, target_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, user_id, key, value, provenance, created_at FROM append_buffer WHERE scope_type = ? AND scope_id = ? ORDER BY id ASC",
                (scope_type, sid),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item: dict[str, Any] = {
                "id": r["id"],
                "key": r["key"],
                "value": r["value"],
                "provenance": r["provenance"],
                "ts": r["created_at"],
            }
            if scope_type == "channel":
                item["user_id"] = r["user_id"]
            result.append(item)
        return result

    def append_facts(
        self,
        target_id: str,
        facts: list[dict[str, str]],
        provenance: str = "user_stated",
        *,
        created_at: str | None = None,
        scope_type: ScopeType = "user",
        actor_user_id: str | None = None,
    ) -> int:
        if not facts:
            return 0
        sid = _normalize_scope_id(scope_type, target_id)
        uid_col = sid if scope_type == "user" else (sanitize_user_id(actor_user_id) if actor_user_id and actor_user_id.strip() else "")
        now = created_at or utc_now_iso()
        valid_rows: list[tuple[str, str, str, str, str, str, str]] = []
        for f in facts:
            key = str(f["key"]).strip()
            val = str(f["value"]).strip()
            if not key or is_unknown_value(val):
                logger.info("append_facts dropped unknown_value scope=%s:%s key=%s value=%r", scope_type, sid, key, val)
                continue
            valid_rows.append((uid_col, scope_type, sid, key, val, provenance, now))
        if not valid_rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO append_buffer (user_id, scope_type, scope_id, key, value, provenance, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                valid_rows,
            )
        return len(valid_rows)

    def get_cold_rag(self, target_id: str, *, scope_type: ScopeType = "user") -> list[dict[str, Any]]:
        sid = _normalize_scope_id(scope_type, target_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, user_id, scope_type, scope_id, key, value, source, created_at FROM cold_rag_archive WHERE scope_type = ? AND scope_id = ? ORDER BY id ASC",
                (scope_type, sid),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item: dict[str, Any] = {
                "id": r["id"],
                "ts": r["created_at"],
                "user_id": r["user_id"],
                "key": r["key"],
                "value": r["value"],
                "source": r["source"],
            }
            if scope_type == "channel":
                item["scope_type"] = r["scope_type"]
                item["scope_id"] = r["scope_id"]
            result.append(item)
        return result

    def export_cold_rag_jsonl(self, target_id: str, *, scope_type: ScopeType = "user") -> str:
        items = self.get_cold_rag(target_id, scope_type=scope_type)
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + ("\n" if items else "")

    def commit_dream_result(
        self,
        target_id: str,
        new_base: dict[str, str],
        demoted: list[dict[str, str]],
        *,
        trigger: str,
        mode: str,
        merged_buf_items: int,
        scope_type: ScopeType = "user",
    ) -> dict[str, Any]:
        sid = _normalize_scope_id(scope_type, target_id)
        uid_col = sid if scope_type == "user" else ""
        now = utc_now_iso()
        demoted_records = [
            {
                "ts": now,
                "user_id": uid_col,
                "key": str(d["key"]),
                "value": str(d["value"]),
                "source": "dream_demotion",
            }
            for d in demoted
        ]

        with self._connect() as conn:
            hot_keys = self._write_dream_result_on_conn(
                conn,
                scope_type=scope_type,
                sid=sid,
                uid_col=uid_col,
                new_base=new_base,
                demoted_records=demoted_records,
                trigger=trigger,
                mode=mode,
                merged_buf_items=merged_buf_items,
                now=now,
            )

        res: dict[str, Any] = {
            "ts": now,
            "user_id": sid if scope_type == "user" else None,
            "scope_type": scope_type,
            "scope_id": sid,
            "trigger": trigger,
            "mode": mode,
            "merged_buf_items": merged_buf_items,
            "hot_keys": hot_keys,
            "demoted_to_rag": demoted_records,
        }
        if scope_type == "channel":
            res["channel_id"] = sid
        return res

    @staticmethod
    def _write_dream_result_on_conn(
        conn: sqlite3.Connection,
        *,
        scope_type: ScopeType,
        sid: str,
        uid_col: str,
        new_base: dict[str, str],
        demoted_records: list[dict[str, str]],
        trigger: str,
        mode: str,
        merged_buf_items: int,
        now: str,
    ) -> list[str]:
        conn.execute("DELETE FROM hot_memory WHERE scope_type = ? AND scope_id = ?", (scope_type, sid))
        conn.executemany(
            "INSERT INTO hot_memory (scope_type, scope_id, key, value, updated_at) VALUES (?, ?, ?, ?, ?)",
            [(scope_type, sid, str(k), str(v), now) for k, v in new_base.items()],
        )
        conn.execute("DELETE FROM append_buffer WHERE scope_type = ? AND scope_id = ?", (scope_type, sid))
        if demoted_records:
            conn.executemany(
                "INSERT INTO cold_rag_archive (user_id, scope_type, scope_id, key, value, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(r["user_id"], scope_type, sid, r["key"], r["value"], r["source"], r["ts"]) for r in demoted_records],
            )
        hot_keys = list(new_base.keys())
        conn.execute(
            """
            INSERT INTO dream_logs (user_id, scope_type, scope_id, trigger, mode, merged_buf_items, hot_keys_json, demoted_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid_col,
                scope_type,
                sid,
                trigger,
                mode,
                merged_buf_items,
                json.dumps(hot_keys, ensure_ascii=False),
                json.dumps(demoted_records, ensure_ascii=False),
                now,
            ),
        )
        return hot_keys

    def commit_dream_with_flags(
        self,
        target_id: str,
        new_base: dict[str, str],
        buf: list[dict[str, Any]],
        max_hot_keys: int,
        demoted: list[dict[str, str]],
        *,
        trigger: str,
        mode: str,
        merged_buf_items: int,
        scope_type: ScopeType = "user",
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        """Atomically resolve pending correction flags and commit the consolidated Dreaming result."""
        sid = _normalize_scope_id(scope_type, target_id)
        uid_col = sid if scope_type == "user" else ""
        now = utc_now_iso()
        with self._connect() as conn:
            applied, skipped = self._resolve_flags_on_conn(
                conn,
                scope_type=scope_type,
                sid=sid,
                new_base=new_base,
                buf=buf,
                max_hot_keys=max_hot_keys,
                demoted=demoted,
                now=now,
            )
            demoted_records = [
                {
                    "ts": now,
                    "user_id": uid_col,
                    "key": str(d["key"]),
                    "value": str(d["value"]),
                    "source": "dream_demotion",
                }
                for d in demoted
            ]
            hot_keys = self._write_dream_result_on_conn(
                conn,
                scope_type=scope_type,
                sid=sid,
                uid_col=uid_col,
                new_base=new_base,
                demoted_records=demoted_records,
                trigger=trigger,
                mode=mode,
                merged_buf_items=merged_buf_items,
                now=now,
            )
        res: dict[str, Any] = {
            "ts": now,
            "user_id": sid if scope_type == "user" else None,
            "scope_type": scope_type,
            "scope_id": sid,
            "trigger": trigger,
            "mode": mode,
            "merged_buf_items": merged_buf_items,
            "hot_keys": hot_keys,
            "demoted_to_rag": demoted_records,
        }
        if scope_type == "channel":
            res["channel_id"] = sid
        return res, applied, skipped

    def list_all_users(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT scope_id AS user_id FROM hot_memory WHERE scope_type = 'user'
                UNION
                SELECT DISTINCT scope_id AS user_id FROM append_buffer WHERE scope_type = 'user'
                ORDER BY user_id ASC
                """
            ).fetchall()
        return [r["user_id"] for r in rows]

    def list_users_needing_dream(self, max_hot_keys: int) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT scope_id AS user_id FROM append_buffer WHERE scope_type = 'user'
                UNION
                SELECT scope_id AS user_id FROM hot_memory WHERE scope_type = 'user' GROUP BY scope_id HAVING COUNT(*) > ?
                UNION
                SELECT DISTINCT scope_id AS user_id FROM correction_flags WHERE scope_type = 'user' AND status = 'pending'
                ORDER BY user_id ASC
                """,
                (max_hot_keys,),
            ).fetchall()
        return [r["user_id"] for r in rows]

    def list_all_scopes(self) -> list[tuple[ScopeType, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT scope_type, scope_id FROM hot_memory
                UNION
                SELECT DISTINCT scope_type, scope_id FROM append_buffer
                ORDER BY scope_type ASC, scope_id ASC
                """
            ).fetchall()
        return [(cast(ScopeType, r["scope_type"]), str(r["scope_id"])) for r in rows]

    def list_scopes_needing_dream(self, max_hot_keys: int) -> list[tuple[ScopeType, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT scope_type, scope_id FROM append_buffer
                UNION
                SELECT scope_type, scope_id FROM hot_memory GROUP BY scope_type, scope_id HAVING COUNT(*) > ?
                UNION
                SELECT DISTINCT scope_type, scope_id FROM correction_flags WHERE status = 'pending'
                ORDER BY scope_type ASC, scope_id ASC
                """,
                (max_hot_keys,),
            ).fetchall()
        return [(cast(ScopeType, r["scope_type"]), str(r["scope_id"])) for r in rows]

    def list_channels(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT scope_id FROM hot_memory WHERE scope_type = 'channel'
                UNION
                SELECT DISTINCT scope_id FROM append_buffer WHERE scope_type = 'channel'
                UNION
                SELECT DISTINCT scope_id FROM cold_rag_archive WHERE scope_type = 'channel'
                UNION
                SELECT DISTINCT scope_id FROM correction_flags WHERE scope_type = 'channel'
                ORDER BY scope_id ASC
                """
            ).fetchall()
        return [str(r["scope_id"]) for r in rows]

    def get_dream_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, scope_type, scope_id, trigger, mode, merged_buf_items, hot_keys_json, demoted_json, created_at
                FROM dream_logs ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["created_at"],
                "user_id": r["user_id"],
                "scope_type": r["scope_type"],
                "scope_id": r["scope_id"],
                "trigger": r["trigger"],
                "mode": r["mode"],
                "merged_buf_items": r["merged_buf_items"],
                "hot_keys": json.loads(r["hot_keys_json"]),
                "demoted_to_rag": json.loads(r["demoted_json"]),
            }
            for r in reversed(rows)
        ]

    # --- correction flags (trailing-judgment review loop) ---
    @staticmethod
    def _fold_effective_state(
        base: dict[str, str],
        buf: list[dict[str, Any]],
        pending: list[dict[str, Any]],
        *,
        exclude_flag_id: int | None = None,
    ) -> dict[str, str]:
        effective: dict[str, str] = dict(base)
        for item in buf:
            effective[str(item["key"])] = str(item["value"])
        for f in pending:
            if exclude_flag_id is not None and f["id"] == exclude_flag_id:
                continue
            if f["action"] == "retract":
                effective.pop(f["key"], None)
            elif f["action"] == "replace" and f["value"]:
                effective[f["key"]] = f["value"]
        return effective

    def get_effective_state(self, target_id: str, *, scope_type: ScopeType = "user") -> dict[str, str]:
        """Return the effective memory state: hot_base overridden by append_buffer and pending flags."""
        sid = _normalize_scope_id(scope_type, target_id)
        return self._fold_effective_state(
            self.get_hot_base(sid, scope_type=scope_type),
            self.get_buffer(sid, scope_type=scope_type),
            self.list_pending_flags(sid, scope_type=scope_type),
        )

    def record_correction_flags(
        self,
        target_id: str,
        corrections: list[dict[str, Any]],
        source: str = "trailing_judgment",
        *,
        evidence_text: str | None = None,
        created_at: str | None = None,
        same_turn_flags: dict[str, tuple[str, str | None]] | None = None,
        scope_type: ScopeType = "user",
        actor_user_id: str | None = None,
    ) -> dict[str, Any]:
        sid = _normalize_scope_id(scope_type, target_id)
        uid_col = sid if scope_type == "user" else (sanitize_user_id(actor_user_id) if actor_user_id and actor_user_id.strip() else "")
        now = created_at or utc_now_iso()
        rows = []
        for c in corrections:
            if not isinstance(c, dict):
                continue
            raw_key = c.get("key")
            action = c.get("action")
            if not isinstance(raw_key, str) or not isinstance(action, str):
                continue
            key = raw_key.strip()
            action = action.strip()
            if not key or action not in ("retract", "replace"):
                continue
            value: str | None = None
            if action == "replace":
                raw_val = c.get("value")
                if not isinstance(raw_val, str):
                    continue
                value = raw_val.strip()
                if not value:
                    continue
            rows.append((uid_col, scope_type, sid, key, action, value, source, evidence_text, now))
        if not rows:
            return {"recorded": 0, "dropped": []}
        # Diff gate (design A): a correction that changes nothing is a
        # restatement, not a correction. Compare against the effective
        # state = hot memory overridden by the latest buffer values, with
        # already-pending flags folded in (in order), so sequential
        # corrections across turns are gated against the latest intent.
        base = self.get_hot_base(sid, scope_type=scope_type)
        buf = self.get_buffer(sid, scope_type=scope_type)
        pending = self.list_pending_flags(sid, scope_type=scope_type)
        effective = self._fold_effective_state(base, buf, pending)
        kept = []
        dropped: list[dict[str, Any]] = []
        supersede_ids: list[int] = []
        overridden: list[dict[str, Any]] = []
        handled_same_turn_keys: set[str] = set()
        for row in rows:
            key, action, value = row[3], row[4], row[5]
            if action == "replace" and value is not None and is_unknown_value(value):
                dropped.append({"key": key, "action": "replace", "reason": "unknown_value"})
                logger.info(
                    "correction_flag dropped unknown_value scope=%s:%s source=%s key=%s value=%r",
                    scope_type,
                    sid,
                    source,
                    key,
                    value,
                )
                continue
            if same_turn_flags is not None and key in same_turn_flags and key not in handled_same_turn_keys:
                first_action, first_value = same_turn_flags[key]
                if (action, value) == (first_action, first_value):
                    dropped.append({"key": key, "action": action, "reason": "same_turn_duplicate"})
                    continue
                if action == first_action:
                    dropped.append({"key": key, "action": action, "reason": "same_turn_conflict"})
                    logger.info(
                        "correction_flag same_turn_conflict scope=%s:%s key=%s first=(%s, %r) backstop=(%s, %r)",
                        scope_type,
                        sid,
                        key,
                        first_action,
                        first_value,
                        action,
                        value,
                    )
                    continue
                target_flag = next(
                    (f for f in reversed(pending) if f["key"] == key and f["action"] == first_action and f["value"] == first_value),
                    None,
                )
                if target_flag is not None:
                    pre_cur = self._fold_effective_state(
                        base,
                        buf,
                        pending,
                        exclude_flag_id=target_flag["id"],
                    ).get(key)
                else:
                    pre_cur = effective.get(key)
                if pre_cur is None:
                    dropped.append({"key": key, "action": action, "reason": "key_absent"})
                    continue
                if action == "replace" and pre_cur == value:
                    dropped.append({"key": key, "action": action, "reason": "same_value"})
                    continue
                if target_flag is not None:
                    supersede_ids.append(int(target_flag["id"]))
                kept.append(row)
                if action == "retract":
                    effective.pop(key, None)
                else:
                    effective[key] = str(value)
                handled_same_turn_keys.add(key)
                overridden.append(
                    {
                        "key": key,
                        "action": action,
                        "superseded_action": first_action,
                        "superseded_value": first_value,
                    }
                )
                logger.info(
                    "correction_flag same_turn_action_override scope=%s:%s key=%s superseded=(id=%s, %s, %r) adopted=(%s, %r)",
                    scope_type,
                    sid,
                    key,
                    target_flag["id"] if target_flag is not None else None,
                    first_action,
                    first_value,
                    action,
                    value,
                )
                continue
            cur = effective.get(key)
            if cur is None:
                dropped.append({"key": key, "action": action, "reason": "key_absent"})
                continue
            if action == "replace" and cur == value:
                dropped.append({"key": key, "action": action, "reason": "same_value"})
                continue
            kept.append(row)
            if action == "retract":
                effective.pop(key, None)
            else:
                effective[key] = str(value)
        if supersede_ids or kept:
            with self._connect() as conn:
                if supersede_ids:
                    conn.executemany(
                        "UPDATE correction_flags SET status = 'superseded' WHERE id = ?",
                        [(fid,) for fid in supersede_ids],
                    )
                if kept:
                    conn.executemany(
                        "INSERT INTO correction_flags (user_id, scope_type, scope_id, key, action, value, source, evidence_text, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
                        kept,
                    )
        result: dict[str, Any] = {"recorded": len(kept), "dropped": dropped}
        if overridden:
            result["overridden"] = overridden
        return result

    def has_pending_flags(self, target_id: str, *, scope_type: ScopeType = "user") -> bool:
        sid = _normalize_scope_id(scope_type, target_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM correction_flags WHERE scope_type = ? AND scope_id = ? AND status = 'pending' LIMIT 1",
                (scope_type, sid),
            ).fetchone()
        return row is not None

    def list_pending_flags(self, target_id: str, *, scope_type: ScopeType = "user") -> list[dict[str, Any]]:
        sid = _normalize_scope_id(scope_type, target_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, key, action, value, source, evidence_text, created_at FROM correction_flags WHERE scope_type = ? AND scope_id = ? AND status = 'pending' ORDER BY id ASC",
                (scope_type, sid),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _resolve_flags_on_conn(
        conn: sqlite3.Connection,
        *,
        scope_type: ScopeType,
        sid: str,
        new_base: dict[str, str],
        buf: list[dict[str, Any]],
        max_hot_keys: int,
        demoted: list[dict[str, str]],
        now: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rows = conn.execute(
            "SELECT id, key, action, value, source, evidence_text, created_at FROM correction_flags WHERE scope_type = ? AND scope_id = ? AND status = 'pending' ORDER BY id ASC",
            (scope_type, sid),
        ).fetchall()
        pending = [dict(r) for r in rows]
        if not pending:
            return [], []
        latest_buf_ts: dict[str, str] = {}
        for item in buf:
            k = str(item["key"])
            ts = str(item.get("ts", ""))
            if _ts_gt(ts, latest_buf_ts.get(k, "")):
                latest_buf_ts[k] = ts
        applied: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        status_updates: list[tuple[str, str | None, int]] = []
        for f in pending:
            key = f["key"]
            if _ts_gt(latest_buf_ts.get(key, ""), str(f["created_at"])):
                skipped.append({"key": key, "action": f["action"], "reason": "superseded_by_newer_append"})
                status_updates.append(("superseded", None, f["id"]))
                continue
            if f["action"] == "retract":
                new_base.pop(key, None)
                demoted[:] = [d for d in demoted if d.get("key") != key]
            elif f["action"] == "replace" and f["value"]:
                new_base[key] = f["value"]
                demoted[:] = [d for d in demoted if d.get("key") != key]
            else:
                skipped.append({"key": key, "action": f["action"], "reason": "invalid_flag"})
                status_updates.append(("superseded", None, f["id"]))
                continue
            applied.append({"key": key, "action": f["action"], "value": f["value"]})
            status_updates.append(("applied", now, f["id"]))
        while len(new_base) > max_hot_keys:
            old_k = next(iter(new_base))
            demoted.append({"key": old_k, "value": new_base.pop(old_k)})
        conn.executemany(
            "UPDATE correction_flags SET status = ?, applied_at = ? WHERE id = ?",
            status_updates,
        )
        return applied, skipped

    def resolve_flags_for_base(
        self,
        target_id: str,
        new_base: dict[str, str],
        buf: list[dict[str, Any]],
        max_hot_keys: int,
        demoted: list[dict[str, str]],
        *,
        scope_type: ScopeType = "user",
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Dreaming review phase: fold pending correction flags into the
        consolidated base BEFORE it is committed, so the dream log and the
        stored state stay consistent.

        A flag is superseded (skipped) when the buffer being consolidated
        holds a NEWER statement about the same key than the flag itself:
        the user's later words win over an older correction. Mutates
        new_base and demoted in place; returns (applied, skipped).
        """
        sid = _normalize_scope_id(scope_type, target_id)
        now = utc_now_iso()
        with self._connect() as conn:
            return self._resolve_flags_on_conn(
                conn,
                scope_type=scope_type,
                sid=sid,
                new_base=new_base,
                buf=buf,
                max_hot_keys=max_hot_keys,
                demoted=demoted,
                now=now,
            )

    # ------------------------------------------------------------------
    # Knowledge document registry, mounts, and user snapshot metadata
    # ------------------------------------------------------------------

    def upsert_doc(
        self,
        doc_id: str,
        content: str,
        prefix_hash: str,
        snapshot_filename: str | None,
        snapshot_bytes: int,
        status: str = "ready",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at FROM knowledge_docs WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            created_at = existing["created_at"] if existing is not None else now
            conn.execute(
                """
                INSERT INTO knowledge_docs (
                    doc_id, content, prefix_hash, snapshot_filename,
                    snapshot_bytes, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    content = excluded.content,
                    prefix_hash = excluded.prefix_hash,
                    snapshot_filename = excluded.snapshot_filename,
                    snapshot_bytes = excluded.snapshot_bytes,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (doc_id, content, prefix_hash, snapshot_filename, snapshot_bytes, status, created_at, now),
            )
        doc = self.get_doc(doc_id)
        assert doc is not None
        return doc

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT doc_id, content, prefix_hash, snapshot_filename,
                       snapshot_bytes, status, created_at, updated_at
                FROM knowledge_docs
                WHERE doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_docs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, LENGTH(content) AS content_chars, prefix_hash,
                       snapshot_filename, snapshot_bytes, status, created_at, updated_at
                FROM knowledge_docs
                ORDER BY created_at ASC, doc_id ASC
                """
            ).fetchall()
            mount_rows = conn.execute(
                """
                SELECT doc_id, scope_id
                FROM knowledge_mounts
                WHERE scope_type = 'user'
                ORDER BY scope_id ASC
                """
            ).fetchall()
        mounts_by_doc: dict[str, list[str]] = {}
        for m in mount_rows:
            mounts_by_doc.setdefault(m["doc_id"], []).append(m["scope_id"])
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["mounted_users"] = mounts_by_doc.get(r["doc_id"], [])
            result.append(item)
        return result

    def delete_doc(self, doc_id: str, *, cascade_mounts: bool = False) -> bool:
        with self._connect() as conn:
            if cascade_mounts:
                conn.execute("DELETE FROM knowledge_mounts WHERE doc_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM knowledge_docs WHERE doc_id = ?", (doc_id,))
        return cur.rowcount > 0

    def total_doc_snapshot_bytes(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(SUM(snapshot_bytes), 0) AS total FROM knowledge_docs").fetchone()
        return int(row["total"]) if row is not None else 0

    def set_mount(self, user_id: str, doc_id: str, *, scope_type: str = "user") -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_mounts (scope_type, scope_id, doc_id, mounted_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(scope_type, scope_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    mounted_at = excluded.mounted_at
                """,
                (scope_type, uid, doc_id, now),
            )
        return {
            "scope_type": scope_type,
            "scope_id": uid,
            "doc_id": doc_id,
            "mounted_at": now,
        }

    def get_mount(self, user_id: str, *, scope_type: str = "user") -> dict[str, Any] | None:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT scope_type, scope_id, doc_id, mounted_at
                FROM knowledge_mounts
                WHERE scope_type = ? AND scope_id = ?
                """,
                (scope_type, uid),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_mounted_doc(self, user_id: str, *, scope_type: str = "user") -> dict[str, Any] | None:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT d.doc_id, d.content, d.prefix_hash, d.snapshot_filename,
                       d.snapshot_bytes, d.status, d.created_at, d.updated_at,
                       m.mounted_at
                FROM knowledge_mounts m
                JOIN knowledge_docs d ON m.doc_id = d.doc_id
                WHERE m.scope_type = ? AND m.scope_id = ?
                """,
                (scope_type, uid),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_mounts(self, *, scope_type: str = "user") -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.scope_id AS user_id, m.doc_id, m.mounted_at,
                       d.prefix_hash, d.status AS snapshot_status
                FROM knowledge_mounts m
                JOIN knowledge_docs d ON m.doc_id = d.doc_id
                WHERE m.scope_type = ?
                ORDER BY m.mounted_at ASC, m.scope_id ASC
                """,
                (scope_type,),
            ).fetchall()
        return [
            {
                "user_id": r["user_id"],
                "mounted": True,
                "doc_id": r["doc_id"],
                "prefix_hash": r["prefix_hash"],
                "snapshot_status": r["snapshot_status"],
                "mounted_at": r["mounted_at"],
            }
            for r in rows
        ]

    def list_users_mounting_doc(self, doc_id: str, *, scope_type: str = "user") -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT scope_id
                FROM knowledge_mounts
                WHERE scope_type = ? AND doc_id = ?
                ORDER BY scope_id ASC
                """,
                (scope_type, doc_id),
            ).fetchall()
        return [str(r["scope_id"]) for r in rows]

    def delete_mount(self, user_id: str, *, scope_type: str = "user") -> str | None:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT doc_id FROM knowledge_mounts WHERE scope_type = ? AND scope_id = ?",
                (scope_type, uid),
            ).fetchone()
            if row is None:
                return None
            doc_id = str(row["doc_id"])
            conn.execute(
                "DELETE FROM knowledge_mounts WHERE scope_type = ? AND scope_id = ?",
                (scope_type, uid),
            )
            return doc_id

    def get_user_snapshot_meta(self, user_id: str, *, channel_id: str | None = None) -> dict[str, Any] | None:
        uid = sanitize_user_id(user_id)
        cid = sanitize_channel_id(channel_id) or ""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, channel_id, doc_id, doc_prefix_hash, updated_at FROM user_snapshot_meta WHERE user_id = ? AND channel_id = ?",
                (uid, cid),
            ).fetchone()
        return dict(row) if row is not None else None

    def upsert_user_snapshot_meta(self, user_id: str, doc_key: tuple[str, str] | None, *, channel_id: str | None = None) -> None:
        uid = sanitize_user_id(user_id)
        cid = sanitize_channel_id(channel_id) or ""
        doc_id, doc_prefix_hash = doc_key if doc_key is not None else (None, None)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_snapshot_meta (user_id, channel_id, doc_id, doc_prefix_hash, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, channel_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    doc_prefix_hash = excluded.doc_prefix_hash,
                    updated_at = excluded.updated_at
                """,
                (uid, cid, doc_id, doc_prefix_hash, now),
            )

    def delete_user_snapshot_meta(self, user_id: str, *, channel_id: str | None = None) -> None:
        uid = sanitize_user_id(user_id)
        cid = sanitize_channel_id(channel_id) or ""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM user_snapshot_meta WHERE user_id = ? AND channel_id = ?",
                (uid, cid),
            )

    def list_user_snapshot_channels(self, user_id: str) -> list[str]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT channel_id FROM user_snapshot_meta WHERE user_id = ? AND channel_id != '' ORDER BY channel_id ASC",
                (uid,),
            ).fetchall()
        return [str(r["channel_id"]) for r in rows]

    def list_channel_snapshot_users(self, channel_id: str) -> list[str]:
        cid = sanitize_channel_id(channel_id)
        if cid is None:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT user_id FROM user_snapshot_meta WHERE channel_id = ? ORDER BY user_id ASC",
                (cid,),
            ).fetchall()
        return [str(r["user_id"]) for r in rows]

    def list_all_channel_snapshot_pairs(self) -> list[tuple[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT user_id, channel_id FROM user_snapshot_meta WHERE channel_id != '' ORDER BY user_id ASC, channel_id ASC"
            ).fetchall()
        return [(str(r["user_id"]), str(r["channel_id"])) for r in rows]
