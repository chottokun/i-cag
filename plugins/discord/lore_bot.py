#!/usr/bin/env python3
"""
Lore librarian Discord bridge for i-cag compiled knowledge shelves.

Architecture:
- Enforces single instance via a host pidfile (and optional targeted cleanup of
  stale LORE_BOT_WORKER=1 processes when delegating the Discord worker to a
  Docker container).
- Loads the Discord bot token from LORE_BOT_TOKEN or LORE_BOT_TOKEN_FILE
  (never printed; redacted in logs).
- Scores incoming questions with a configurable topic-scoring module
  (LORE_DELEGATE_SCRIPT), restores the matching compiled shelf snapshot into
  the i-cag gateway container (LORE_GATEWAY_CONTAINER), queries the librarian
  persona (LORE_PERSONA_FILE), and erases slot 0 / deletes the temporary
  snapshot after each turn.
- Serializes all turns with a threading.Lock and an fcntl.flock file lock
  (LORE_SLOT_LOCK_FILE) to prevent KV-slot contention with other bots.
- Connects to Discord directly when discord.py is installed locally, or spawns
  a lightweight IPC worker inside LORE_DOCKER_CONTAINER over stdin/stdout JSON
  lines (no secrets on CLI args, no temp files in the container).
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import fcntl
import importlib.util
import json
import logging
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import uuid
from collections.abc import Callable
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_TOKEN_FILE = "~/.secrets/librarian-bot/token.txt"  # noqa: S105
DEFAULT_PERSONA_FILE = str(ROOT / "persona-librarian.txt")
DEFAULT_PID_FILE = str(ROOT / "lore_bot.pid")
DEFAULT_SLOT_LOCK_FILE = str(pathlib.Path(tempfile.gettempdir()) / "cag-slot0-turn.lock")
DEFAULT_GATEWAY_CONTAINER = "cag-memory-gateway"
DEFAULT_GATEWAY_SNAPSHOT_DIR = "/snapshots"
DEFAULT_DOCKER_PYTHON = "python3"
DEFAULT_MAX_TOKENS = 220
DEFAULT_REQUEST_TIMEOUT_SECONDS = 180
DEFAULT_SHELF_SLOT = 0
DEFAULT_STAGING_MODE = "auto"
VALID_STAGING_MODES: frozenset[str] = frozenset({"auto", "direct", "persistent", "ephemeral"})
DEFAULT_DEEP_LLAMA_URL = "http://127.0.0.1:8086"
DEFAULT_DEEP_LLAMA_SLOT = 1
DEFAULT_DEEP_MAX_STEPS = 4
DEFAULT_DEEP_MODE = "map"
DEFAULT_DEEP_MAP_SEEDS = 3
DEFAULT_DEEP_MAP_HOPS = 2
DEFAULT_DEEP_MAP_MAX_NODES = 40
DEFAULT_DEEP_MAP_MAX_EDGES = 60
DEFAULT_DEEP_MAP_MIN_SCORE = 6.0
DEFAULT_DEEP_MAP_MIN_COVERAGE = 0.30

GREETING_PATTERNS = [
    r"^(こんにちは|こんばんは|おはよう|おはようございます|はじめまして|お疲れ様|おつかれさま|よろしく)",
    r"^(hi|hello|hey|good morning|good evening)\b",
]
OUT_OF_KNOWLEDGE_REPLY = "所蔵資料には記載がございません。確認できませんでした。"
GREETING_REPLY = "こんにちは。お調べ司書でございます。所蔵資料に関することがございましたら、どうぞお尋ねください。"
ERROR_FALLBACK_REPLY = "申し訳ございません。お調べ中にエラーが発生いたしました。少し待ってからもう一度お尋ねください。"
DEEP_NOT_CONFIGURED_REPLY = "詳細調査モード（!deep）は現在設定されていません。LORE_DEEP_KB_ROOT を設定してください。"
DEEP_EMPTY_QUERY_REPLY = "調査したい内容を指定してください（例: `!deep KVキャッシュの仕組み`）。"
MAP_NOT_CONFIGURED_REPLY = "関係マップモード（!map）は現在設定されていません。LORE_DEEP_KB_ROOT を設定してください。"
MAP_EMPTY_QUERY_REPLY = "関係マップを表示したい内容を指定してください（例: `!map KVキャッシュ`）。"
CONCEPTS_NOT_CONFIGURED_REPLY = "概念一覧モード（!concepts）は現在設定されていません。LORE_DEEP_KB_ROOT を設定してください。"
CONCEPTS_EMPTY_QUERY_REPLY = "概念一覧を表示したい内容を指定してください（例: `!concepts KVキャッシュ`）。"
COMMAND_FOOTER_MARKER = "\n\n---\n💡"
COMMAND_HELP_FOOTER = (
    "\n\n---\n💡 表示切替（このメッセージへの返信 or キーワード指定）: "
    "`!deep`（上位10・`!deepall`で全件） / `!map`（関係上位10・`!map20`/`!mapall`） / `!concepts`（概念名のみ） / `!help`"
)
HELP_REPLY = (
    "**📖 Lora コマンド一覧**\n"
    "- `!deep <キーワード>` — 中心概念（全文）・周辺概念 Top 10・分野 Top 10・参照概念 Top 10\n"
    "- `!deepall <キーワード>` — 周辺概念・分野・参照概念を全件表示\n"
    "- `!map <キーワード>` — 関係マップ（既定 Top 10）\n"
    "- `!map<N> <キーワード>` / `!mapall <キーワード>` — 関係マップを上位 N 件または全件表示（例: `!map20` / `!map100` / `!mapall`）\n"
    "- `!concepts <キーワード>` — 関連概念名のみ一覧表示\n"
    "- `!help` — このヘルプを表示（別名: `/help`, `!ヘルプ`）\n"
    "\n"
    "**↩️ 返信コマンドの流れ**\n"
    "1. ユーザー発言や Lora の回答へ **コマンド単体で返信**（例: `!map`）すると、その質問に対して表示を切り替えます。\n"
    "2. Lora の回答へ返信した場合は、1 つ前のユーザー質問を自動で取得します。\n"
    "3. スレッド内でコマンド単体を送ると、**スレッド先頭の質問** を使います（特定メッセージへの返信を優先）。\n"
    "4. コマンドにキーワードを添えると、返信先より **キーワード指定を優先** します。\n"
    "\n"
    "**💡 使用例**\n"
    "- `!deep ハイエントロピー合金`\n"
    "- `!deepall ハイエントロピー合金`\n"
    "- `!map20 Prefix Caching`\n"
    "- `!mapall ハイエントロピー合金`\n"
    "- `!concepts KVキャッシュ`\n"
    "- （返信で）`!map` / `!concepts` / `!deepall`"
)

DEEP_COMMAND_RE = re.compile(r"^(?:[!！/]deep|[!！]調査)(all)?(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
MAP_COMMAND_RE = re.compile(r"^(?:[!！/]map|[!！]関係)(\d+|all)?(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
CONCEPTS_COMMAND_RE = re.compile(r"^(?:[!！/]concepts?|[!！]概念)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
HELP_COMMAND_RE = re.compile(r"^(?:[!！/]help|[!！]ヘルプ)$", re.IGNORECASE)

IPC_PREFIX = "__LORE_IPC__"

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("lore_bot")


def parse_id_set(raw: str) -> frozenset[int]:
    """Parse a comma-separated string of Discord snowflake IDs into a frozenset."""
    ids: set[int] = set()
    for part in (raw or "").split(","):
        token = part.strip()
        if not token:
            continue
        try:
            ids.add(int(token))
        except ValueError as exc:
            raise ValueError(f"Invalid Discord ID {token!r}; expected integer") from exc
    return frozenset(ids)


def parse_optional_channel_id(raw: str) -> int | None:
    """Parse an optional dedicated channel ID environment variable."""
    token = (raw or "").strip()
    if not token:
        return None
    try:
        return int(token)
    except ValueError:
        logger.warning("Ignoring invalid LORE_CHANNEL_ID=%r (must be integer)", raw)
        return None


def parse_positive_int(raw: str, default: int, name: str = "value") -> int:
    """Parse an optional positive integer environment variable with a default."""
    token = (raw or "").strip()
    if not token:
        return default
    try:
        value = int(token)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {token!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def parse_non_negative_int(raw: str, default: int, name: str = "value") -> int:
    """Parse an optional non-negative integer environment variable with a default."""
    token = (raw or "").strip()
    if not token:
        return default
    try:
        value = int(token)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {token!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def parse_non_negative_float(raw: str, default: float, name: str = "value") -> float:
    """Parse an optional non-negative float environment variable with a default."""
    token = (raw or "").strip()
    if not token:
        return default
    try:
        value = float(token)
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {token!r}") from exc
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def parse_kb_roots_env(raw: str) -> list[pathlib.Path]:
    """Parse one or more KB roots from a ``:``/``,``-delimited environment variable."""
    roots: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for part in (raw or "").replace(",", os.pathsep).split(os.pathsep):
        token = part.strip()
        if not token:
            continue
        path = pathlib.Path(token).expanduser()
        if path not in seen:
            seen.add(path)
            roots.append(path)
    return roots


def parse_bool_env(raw: str | None, default: bool = False) -> bool:
    """Parse a boolean environment variable ('1'/'true'/'yes'/'on' vs '0'/'false'/'no'/'off')."""
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def parse_deep_command_with_all(content: str) -> tuple[bool, str, bool, bool]:
    """Detect opt-in deep research commands (`!deep`, `!deepall`, `/deep`, `!調査`).

    Supports an optional leading `--debug` flag right after the command.
    Returns ``(is_deep, query, debug_override, show_all)``.
    """
    cleaned = (content or "").strip()
    match = DEEP_COMMAND_RE.match(cleaned)
    if match is None:
        return False, cleaned, False, False
    show_all = (match.group(1) or "").lower() == "all"
    rest = (match.group(2) or "").strip()
    debug_override = False
    if rest == "--debug":
        return True, "", True, show_all
    if rest.startswith("--debug "):
        debug_override = True
        rest = rest[len("--debug ") :].strip()
    return True, rest, debug_override, show_all


def parse_deep_command(content: str) -> tuple[bool, str, bool]:
    """Detect opt-in deep research commands (`!deep`, `/deep`, `!調査`).

    Supports an optional leading `--debug` flag right after the command.
    Returns ``(is_deep, query, debug_override)``.
    """
    is_deep, query, debug_override, _show_all = parse_deep_command_with_all(content)
    return is_deep, query, debug_override


def parse_map_command_with_limit(content: str) -> tuple[bool, str, int | None]:
    """Detect relation-map commands (`!map`, `!map20`, `!map100`, `!mapall`, `/map`, `!関係`).

    Returns ``(is_map, query, max_relations)`` where ``max_relations=None`` means all pairs.
    """
    cleaned = (content or "").strip()
    match = MAP_COMMAND_RE.match(cleaned)
    if match is None:
        return False, cleaned, 10
    suffix = (match.group(1) or "").strip().lower()
    if suffix == "all":
        limit: int | None = None
    elif suffix.isdigit():
        parsed = int(suffix)
        limit = parsed if parsed > 0 else 10
    else:
        limit = 10
    return True, (match.group(2) or "").strip(), limit


def parse_map_command(content: str) -> tuple[bool, str]:
    """Detect relation-map commands (`!map`, `/map`, `!関係`).

    Returns ``(is_map, query)``.
    """
    is_map, query, _limit = parse_map_command_with_limit(content)
    return is_map, query


def parse_concepts_command(content: str) -> tuple[bool, str]:
    """Detect concept-list commands (`!concepts`, `/concepts`, `!concept`, `!概念`).

    Returns ``(is_concepts, query)``.
    """
    cleaned = (content or "").strip()
    match = CONCEPTS_COMMAND_RE.match(cleaned)
    if match is None:
        return False, cleaned
    return True, (match.group(1) or "").strip()


def parse_help_command(content: str) -> bool:
    """Detect help commands (`!help`, `/help`, `！help`, `!ヘルプ`)."""
    cleaned = (content or "").strip()
    return HELP_COMMAND_RE.match(cleaned) is not None


def strip_command_footer(text: str) -> str:
    """Strip the appended command-help footer so replies never reuse it as a query."""
    cleaned = (text or "").strip()
    idx = cleaned.find(COMMAND_FOOTER_MARKER)
    if idx != -1:
        cleaned = cleaned[:idx].strip()
    return cleaned


def normalize_replied_query(text: str) -> str:
    """Normalize a replied message into a clean fallback query for view commands.

    Strips any appended command-help footer and any leading view-command prefix
    (e.g. ``!deep``, ``!map``, ``!concepts``) so replying ``!map`` to Lora's
    ``!deep foo`` answer searches for ``foo``.
    """
    cleaned = strip_command_footer(text)
    if not cleaned:
        return ""
    is_deep, deep_q, _dbg, _all = parse_deep_command_with_all(cleaned)
    if is_deep:
        return deep_q
    is_map, map_q, _lim = parse_map_command_with_limit(cleaned)
    if is_map:
        return map_q
    is_concepts, concepts_q = parse_concepts_command(cleaned)
    if is_concepts:
        return concepts_q
    return cleaned


def append_command_footer(answer: str, limit: int = 1900) -> tuple[str, list[str]]:
    """Append ``COMMAND_HELP_FOOTER`` without ever splitting the footer mid-line."""
    body = (answer or "").strip()
    full = body + COMMAND_HELP_FOOTER
    if len(full) <= limit:
        return full, [full]
    body_chunks = split_discord_message(body, limit=limit)
    footer_text = COMMAND_HELP_FOOTER.lstrip("\n")
    if body_chunks and len(body_chunks[-1]) + 2 + len(footer_text) <= limit:
        body_chunks[-1] = body_chunks[-1] + COMMAND_HELP_FOOTER
    else:
        body_chunks.append(footer_text)
    return full, body_chunks


def _load_react_agent_package() -> dict[str, types.ModuleType]:
    """Load sibling ``plugins/react-agent`` modules via importlib without mutating sys.path."""
    pkg_dir = ROOT.parent / "react-agent"
    pkg_name = "react_agent"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg

    module_map: dict[str, types.ModuleType] = {}
    for mod_name, filename in (
        (f"{pkg_name}._kb_loader", "_kb_loader.py"),
        (f"{pkg_name}.events", "events.py"),
        (f"{pkg_name}.tools", "tools.py"),
        (f"{pkg_name}.graph_map", "graph_map.py"),
        (f"{pkg_name}.llm", "llm.py"),
        (f"{pkg_name}.agent", "agent.py"),
    ):
        existing = sys.modules.get(mod_name)
        if existing is not None:
            module_map[mod_name] = existing
            continue
        mod_path = pkg_dir / filename
        spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load {mod_name} from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        module_map[mod_name] = mod
    return module_map


def _load_knowledge_shelf_package() -> dict[str, types.ModuleType]:
    """Load sibling ``plugins/knowledge-shelf`` bake/shelf modules via importlib without mutating sys.path."""
    pkg_dir = ROOT.parent / "knowledge-shelf"
    pkg_name = "knowledge_shelf"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg

    module_map: dict[str, types.ModuleType] = {}
    for mod_name, filename in (
        (f"{pkg_name}.bake", "bake.py"),
        (f"{pkg_name}.shelf", "shelf.py"),
        (f"{pkg_name}.wait_switch", "wait_switch.py"),
        (f"{pkg_name}.broker", "broker.py"),
        (f"{pkg_name}.failures", "failures.py"),
    ):
        existing = sys.modules.get(mod_name)
        if existing is not None:
            module_map[mod_name] = existing
            continue
        mod_path = pkg_dir / filename
        spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load {mod_name} from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        module_map[mod_name] = mod
    return module_map


class DeepDisplaySession:
    """Convert ReACT StepEvents into Discord display operations.

    In edit-in-place mode (default), events accumulate into a single progress
    message (`edit_or_send`) until reaching Discord's length limit, at which
    point overflow is cleanly sent as follow-up messages.
    In `post_per_step=True` mode, each event is sent as its own message(s).
    """

    def __init__(
        self,
        *,
        post_per_step: bool = False,
        debug: bool = False,
        limit: int = 1900,
    ) -> None:
        self.post_per_step = post_per_step
        self.debug = debug
        self.limit = limit
        self._buffer = ""
        mods = _load_react_agent_package()
        events_mod = mods["react_agent.events"]
        self._format_fn = events_mod.format_event_debug if debug else events_mod.format_event_user

    def consume_event(self, event: Any) -> list[dict[str, str]]:
        text = str(self._format_fn(event) or "").strip()
        if not text:
            return []

        if self.post_per_step:
            return [{"op": "send", "text": chunk} for chunk in split_discord_message(text, limit=self.limit)]

        if getattr(event, "kind", "") == "final_answer":
            if not self._buffer:
                chunks = split_discord_message(text, limit=self.limit)
                if len(chunks) == 1:
                    self._buffer = chunks[0]
                    return [{"op": "edit_or_send", "text": chunks[0]}]
                return [{"op": "send", "text": chunk} for chunk in chunks]
            combined = f"{self._buffer}\n\n{text}"
            if len(combined) <= self.limit:
                self._buffer = combined
                return [{"op": "edit_or_send", "text": combined}]
            return [{"op": "send", "text": chunk} for chunk in split_discord_message(text, limit=self.limit)]

        if not self._buffer:
            chunks = split_discord_message(text, limit=self.limit)
            ops = [{"op": "send_new_progress", "text": c} for c in chunks[:-1]]
            self._buffer = chunks[-1]
            ops.append({"op": "edit_or_send", "text": self._buffer})
            return ops

        candidate = f"{self._buffer}\n{text}"
        if len(candidate) <= self.limit:
            self._buffer = candidate
            return [{"op": "edit_or_send", "text": self._buffer}]

        chunks = split_discord_message(text, limit=self.limit)
        ops = [{"op": "send_new_progress", "text": c} for c in chunks]
        self._buffer = chunks[-1]
        return ops


def is_greeting(text: str) -> bool:
    """Return True if text starts with a recognized greeting pattern."""
    normalized = text.strip().lower()
    return any(re.search(pat, normalized) for pat in GREETING_PATTERNS)


def strip_bot_mention(content: str, bot_id: int) -> str:
    """Remove direct mentions (<@id> or <@!id>) for bot_id and collapse whitespace."""
    cleaned = re.sub(rf"<@!?{bot_id}>", "", content)
    return re.sub(r"\s+", " ", cleaned).strip()


def should_lore_respond(
    *,
    author_id: int,
    author_is_bot: bool,
    bot_id: int,
    channel_id: int,
    content: str,
    mention_ids: set[int] | frozenset[int],
    dedicated_channel_id: int | None = None,
    allowed_bot_ids: frozenset[int] | set[int] = frozenset(),
) -> bool:
    """
    Pure routing decision for Lore.

    Responds when:
    - Message is not from Lore itself
    - Author is human, or a bot explicitly listed in allowed_bot_ids
    - Lore is mentioned, OR the message is in the optional dedicated_channel_id
    """
    if author_id == bot_id:
        return False

    if author_is_bot and author_id not in allowed_bot_ids:
        return False

    mentioned = bot_id in mention_ids or f"<@{bot_id}>" in content or f"<@!{bot_id}>" in content
    in_dedicated = dedicated_channel_id is not None and channel_id == dedicated_channel_id
    return mentioned or in_dedicated


def split_discord_message(text: str, limit: int = 1900) -> list[str]:
    """Split a reply into chunks safe for Discord's 2000-character message limit."""
    if not text:
        return []
    if limit <= 0:
        raise ValueError(f"limit must be > 0, got {limit}")
    return [text[i : i + limit] for i in range(0, len(text), limit)]


def sanitize_topic_token(topic: str) -> str:
    """Sanitize a topic identifier for safe inclusion in a temporary snapshot filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", topic).strip("._-")
    return cleaned or "topic"


def load_config(env: dict[str, str] | os._Environ[str] | None = None) -> dict[str, Any]:
    """Load runtime configuration from environment variables."""
    source = os.environ if env is None else env
    shelf_dir_raw = source.get("LORE_SHELF_DIR", "").strip()
    shelf_dir = pathlib.Path(shelf_dir_raw).expanduser() if shelf_dir_raw else None
    manifest_raw = source.get("LORE_MANIFEST_PATH", "").strip()
    manifest_path = (
        pathlib.Path(manifest_raw).expanduser() if manifest_raw else (shelf_dir / "manifest.json" if shelf_dir is not None else None)
    )
    delegate_raw = source.get("LORE_DELEGATE_SCRIPT", "").strip()
    delegate_path = pathlib.Path(delegate_raw).expanduser() if delegate_raw else None
    persona_raw = source.get("LORE_PERSONA_FILE", DEFAULT_PERSONA_FILE).strip() or DEFAULT_PERSONA_FILE
    token_file_raw = source.get("LORE_BOT_TOKEN_FILE", DEFAULT_TOKEN_FILE).strip() or DEFAULT_TOKEN_FILE
    pid_raw = source.get("LORE_PID_FILE", DEFAULT_PID_FILE).strip() or DEFAULT_PID_FILE
    lock_raw = source.get("LORE_SLOT_LOCK_FILE", DEFAULT_SLOT_LOCK_FILE).strip() or DEFAULT_SLOT_LOCK_FILE

    deep_kb_roots_raw = source.get("LORE_DEEP_KB_ROOTS", "").strip()
    deep_kb_raw = source.get("LORE_DEEP_KB_ROOT", "").strip() or source.get("REACT_KB_ROOT", "").strip()
    deep_kb_roots = parse_kb_roots_env(deep_kb_roots_raw or deep_kb_raw)
    deep_kb_root = deep_kb_roots[0] if deep_kb_roots else None
    deep_llama_url = (
        source.get("LORE_DEEP_LLAMA_URL", "").strip() or source.get("REACT_LLAMA_URL", "").strip() or DEFAULT_DEEP_LLAMA_URL
    ).rstrip("/")
    deep_slot_raw = source.get("LORE_DEEP_LLAMA_SLOT", "").strip() or source.get("REACT_LLAMA_SLOT", "").strip()
    deep_trace_raw = source.get("LORE_DEEP_TRACE_FILE", "").strip()
    deep_trace_file = pathlib.Path(deep_trace_raw).expanduser() if deep_trace_raw else None

    llama_url = source.get("LORE_LLAMA_URL", "").strip().rstrip("/")
    snapshot_dir_raw = source.get("LORE_SNAPSHOT_DIR", "").strip()
    snapshot_dir = pathlib.Path(snapshot_dir_raw).expanduser() if snapshot_dir_raw else None
    contract_raw = source.get("LORE_CONTRACT_FILE", "").strip()
    contract_file = pathlib.Path(contract_raw).expanduser() if contract_raw else None
    staging_mode = source.get("LORE_STAGING_MODE", "").strip().lower() or DEFAULT_STAGING_MODE
    if staging_mode not in VALID_STAGING_MODES:
        raise ValueError(f"Invalid LORE_STAGING_MODE={staging_mode!r}; expected one of {sorted(VALID_STAGING_MODES)}")
    shelf_slot = parse_non_negative_int(source.get("LORE_SHELF_SLOT", ""), DEFAULT_SHELF_SLOT, "LORE_SHELF_SLOT")
    shelf_dedicated_slot = parse_bool_env(source.get("LORE_SHELF_DEDICATED_SLOT"), default=False)
    if shelf_dedicated_slot and shelf_slot == 0:
        raise ValueError("LORE_SHELF_DEDICATED_SLOT=1 cannot be used with LORE_SHELF_SLOT=0 (shared chat slot)")

    return {
        "token_file": pathlib.Path(token_file_raw).expanduser(),
        "dedicated_channel_id": parse_optional_channel_id(source.get("LORE_CHANNEL_ID", "")),
        "allowed_bot_ids": parse_id_set(source.get("LORE_ALLOWED_BOT_IDS", "")),
        "delegate_script": delegate_path,
        "shelf_dir": shelf_dir,
        "manifest_path": manifest_path,
        "persona_file": pathlib.Path(persona_raw).expanduser(),
        "pid_file": pathlib.Path(pid_raw).expanduser(),
        "slot_lock_file": pathlib.Path(lock_raw).expanduser(),
        "gateway_container": source.get("LORE_GATEWAY_CONTAINER", DEFAULT_GATEWAY_CONTAINER).strip() or DEFAULT_GATEWAY_CONTAINER,
        "gateway_snapshot_dir": source.get("LORE_GATEWAY_SNAPSHOT_DIR", DEFAULT_GATEWAY_SNAPSHOT_DIR).strip()
        or DEFAULT_GATEWAY_SNAPSHOT_DIR,
        "llama_url": llama_url,
        "snapshot_dir": snapshot_dir,
        "contract_file": contract_file,
        "staging_mode": staging_mode,
        "shelf_slot": shelf_slot,
        "shelf_dedicated_slot": shelf_dedicated_slot,
        "max_tokens": parse_positive_int(source.get("LORE_MAX_TOKENS", ""), DEFAULT_MAX_TOKENS, "LORE_MAX_TOKENS"),
        "timeout_seconds": parse_positive_int(
            source.get("LORE_REQUEST_TIMEOUT_SECONDS", ""),
            DEFAULT_REQUEST_TIMEOUT_SECONDS,
            "LORE_REQUEST_TIMEOUT_SECONDS",
        ),
        "docker_container": source.get("LORE_DOCKER_CONTAINER", "").strip(),
        "docker_python": source.get("LORE_DOCKER_PYTHON", DEFAULT_DOCKER_PYTHON).strip() or DEFAULT_DOCKER_PYTHON,
        "deep_kb_root": deep_kb_root,
        "deep_kb_roots": deep_kb_roots,
        "deep_llama_url": deep_llama_url,
        "deep_llama_slot": parse_non_negative_int(deep_slot_raw, DEFAULT_DEEP_LLAMA_SLOT, "LORE_DEEP_LLAMA_SLOT"),
        "deep_max_steps": parse_positive_int(source.get("LORE_DEEP_MAX_STEPS", ""), DEFAULT_DEEP_MAX_STEPS, "LORE_DEEP_MAX_STEPS"),
        "deep_enable_thinking": parse_bool_env(source.get("LORE_DEEP_ENABLE_THINKING"), default=False),
        "deep_debug": parse_bool_env(source.get("LORE_DEEP_DEBUG"), default=False),
        "deep_post_per_step": parse_bool_env(source.get("LORE_DEEP_POST_PER_STEP"), default=False),
        "deep_mode": (
            source.get("LORE_DEEP_MODE", "").strip().lower()
            if source.get("LORE_DEEP_MODE", "").strip().lower() in {"map", "react"}
            else DEFAULT_DEEP_MODE
        ),
        "deep_map_seeds": parse_positive_int(source.get("LORE_DEEP_MAP_SEEDS", ""), DEFAULT_DEEP_MAP_SEEDS, "LORE_DEEP_MAP_SEEDS"),
        "deep_map_hops": parse_positive_int(source.get("LORE_DEEP_MAP_HOPS", ""), DEFAULT_DEEP_MAP_HOPS, "LORE_DEEP_MAP_HOPS"),
        "deep_map_max_nodes": parse_positive_int(
            source.get("LORE_DEEP_MAP_MAX_NODES", ""), DEFAULT_DEEP_MAP_MAX_NODES, "LORE_DEEP_MAP_MAX_NODES"
        ),
        "deep_map_max_edges": parse_positive_int(
            source.get("LORE_DEEP_MAP_MAX_EDGES", ""), DEFAULT_DEEP_MAP_MAX_EDGES, "LORE_DEEP_MAP_MAX_EDGES"
        ),
        "deep_map_min_score": parse_non_negative_float(
            source.get("LORE_DEEP_MAP_MIN_SCORE", ""),
            DEFAULT_DEEP_MAP_MIN_SCORE if len(deep_kb_roots) > 1 else 0.0,
            "LORE_DEEP_MAP_MIN_SCORE",
        ),
        "deep_map_min_coverage": parse_non_negative_float(
            source.get("LORE_DEEP_MAP_MIN_COVERAGE", ""),
            DEFAULT_DEEP_MAP_MIN_COVERAGE if len(deep_kb_roots) > 1 else 0.0,
            "LORE_DEEP_MAP_MIN_COVERAGE",
        ),
        "deep_map_auto_thread": parse_bool_env(source.get("LORE_DEEP_MAP_AUTO_THREAD"), default=True),
        "deep_trace_file": deep_trace_file,
        "wait_switch_enabled": parse_bool_env(source.get("LORE_WAIT_SWITCH"), default=True),
        "shelf_ttl_sec": (
            parse_non_negative_float(source.get("LORE_SHELF_TTL_SECONDS", ""), 0.0, "LORE_SHELF_TTL_SECONDS")
            if source.get("LORE_SHELF_TTL_SECONDS", "").strip()
            else None
        ),
        "expected_kb_version": source.get("LORE_EXPECTED_KB_VERSION", "").strip() or None,
        "failures_file": (
            pathlib.Path(source.get("LORE_FAILURES_FILE", "").strip()).expanduser()
            if source.get("LORE_FAILURES_FILE", "").strip()
            else None
        ),
    }


class SecretRedactingFilter(logging.Filter):
    """Ensure secret values never appear in logs."""

    def __init__(self, secrets: list[str]):
        super().__init__()
        self._secrets = [s for s in secrets if s and len(s) >= 8]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        msg = record.getMessage()
        redacted = msg
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        if redacted != msg:
            record.msg = redacted
            record.args = ()
        return True


def _read_token(token_file: pathlib.Path) -> str:
    env_tok = os.environ.get("LORE_BOT_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if token_file.exists():
        val = token_file.read_text(encoding="utf-8").strip()
        if not val:
            raise ValueError(f"Token file is empty: {token_file}")
        return val
    raise FileNotFoundError(f"Librarian bot token not found at {token_file} or LORE_BOT_TOKEN environment variable")


def _has_discord_deps() -> bool:
    try:
        import aiohttp  # noqa: F401
        import discord  # noqa: F401

        return True
    except ImportError:
        return False


def _load_delegate_module(delegate_script: pathlib.Path) -> Any:
    if not delegate_script.exists():
        raise FileNotFoundError(
            f"Topic-scoring delegate script not found at {delegate_script}. Set LORE_DELEGATE_SCRIPT to a valid Python module path."
        )
    spec = importlib.util.spec_from_file_location("lore_delegate", str(delegate_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load delegate module spec from {delegate_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pid_is_lore_host(pid: int) -> bool:
    try:
        cmdline = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return False
    return "lore_bot.py" in cmdline


def _cleanup_stale_host_pid(pid_file: pathlib.Path) -> None:
    my_pid = os.getpid()
    if not pid_file.exists():
        return
    try:
        old_pid = int(pid_file.read_text(encoding="utf-8").strip())
    except Exception:
        pid_file.unlink(missing_ok=True)
        return
    if old_pid <= 0 or old_pid == my_pid or not _pid_is_lore_host(old_pid):
        return
    logger.info("Terminating stale lore_bot host pid=%s", old_pid)
    try:
        os.kill(old_pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(25):
        if not _pid_is_lore_host(old_pid):
            return
        time.sleep(0.2)
    try:
        os.kill(old_pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _resolve_docker_bin() -> str:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise FileNotFoundError("docker executable not found in PATH")
    return docker_bin


def _cleanup_stale_container_workers(container: str, python_bin: str) -> int:
    """Kill only container python processes tagged with LORE_BOT_WORKER=1 (never Sara)."""
    script = r"""
import glob, os, signal, time
my_pid = os.getpid()
targets = []
for env_path in glob.glob("/proc/[0-9]*/environ"):
    pid = int(env_path.split("/")[2])
    if pid == my_pid:
        continue
    try:
        raw = open(env_path, "rb").read()
    except OSError:
        continue
    entries = dict(item.split(b"=", 1) for item in raw.split(b"\x00") if b"=" in item)
    if entries.get(b"LORE_BOT_WORKER") == b"1" and b"SARA_BOT_TOKEN" not in entries:
        targets.append(pid)

for pid in targets:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass

if targets:
    time.sleep(0.8)
    for pid in targets:
        try:
            os.kill(pid, 0)
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
print(len(targets))
"""
    proc = subprocess.run(  # noqa: S603
        [_resolve_docker_bin(), "exec", "-i", container, python_bin, "-"],
        input=script,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        logger.warning("Failed to inspect stale container workers: %s", proc.stderr.strip())
        return 0
    try:
        killed = int(proc.stdout.strip().splitlines()[-1])
    except Exception:
        killed = 0
    if killed:
        logger.info("Cleaned up %s stale Lore worker(s) in container '%s'", killed, container)
    return killed


def _write_pidfile(pid_file: pathlib.Path) -> None:
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    def _remove() -> None:
        with contextlib.suppress(OSError):
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)

    atexit.register(_remove)


def _resolve_contained_shelf_path(
    base_dir: pathlib.Path,
    rel_path: str | pathlib.Path,
    *,
    label: str,
) -> pathlib.Path:
    rel_str = str(rel_path).strip()
    if not rel_str:
        raise ValueError(f"{label} must not be empty")
    raw_path = pathlib.Path(rel_str)
    if raw_path.is_absolute():
        raise ValueError(f"{label} must be relative to shelf_dir: {rel_path!r}")
    resolved_base = base_dir.expanduser().resolve()
    candidate = (resolved_base / raw_path).resolve()
    if not candidate.is_relative_to(resolved_base):
        raise ValueError(f"{label} escapes shelf_dir: {rel_path!r}")
    return candidate


def ask_librarian_direct(
    item: dict[str, Any],
    question: str,
    persona_text: str,
    contract_text: str,
    *,
    shelf_dir: pathlib.Path,
    llama_url: str,
    snapshot_dir: pathlib.Path,
    slot: int,
    staging_mode: str,
    dedicated_slot: bool,
    max_tokens: int,
    timeout: int,
    expected_kb_version: str | None = None,
    ttl_sec: float | None = None,
) -> dict[str, Any]:
    """Restore shelf snapshot and query llama-server directly via knowledge_shelf.shelf."""
    mods = _load_knowledge_shelf_package()
    shelf_mod = mods["knowledge_shelf.shelf"]
    return shelf_mod.restore_and_query(
        item,
        question,
        persona_text,
        contract_text,
        shelf_dir=shelf_dir,
        llama_url=llama_url,
        snapshot_dir=snapshot_dir,
        slot=slot,
        max_tokens=max_tokens,
        timeout=timeout,
        staging_mode=staging_mode,
        erase_after=not dedicated_slot,
        skip_restore_if_loaded=dedicated_slot,
        expected_kb_version=expected_kb_version,
        ttl_sec=ttl_sec,
    )


def ask_librarian_standalone(
    delegate_mod: Any,
    item: dict[str, Any],
    question: str,
    persona_text: str,
    *,
    shelf_dir: pathlib.Path,
    gateway_container: str,
    gateway_snapshot_dir: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Restore shelf snapshot, query librarian using local persona, erase slot & delete temp snap."""
    topic = item["topic"]
    safe_topic = sanitize_topic_token(str(topic))
    snap_src = _resolve_contained_shelf_path(shelf_dir, item["snapshot_file"], label="snapshot_file")
    excerpt_path = _resolve_contained_shelf_path(shelf_dir, item["excerpt_file"], label="excerpt_file")
    docker_bin = _resolve_docker_bin()
    tmp_snap = f"lore_bot_{safe_topic}_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}.bin"
    dest_path = f"{gateway_snapshot_dir.rstrip('/')}/{tmp_snap}"

    t0 = time.perf_counter()
    cp = subprocess.run(  # noqa: S603
        [docker_bin, "cp", str(snap_src), f"{gateway_container}:{dest_path}"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    copy_ms = (time.perf_counter() - t0) * 1000.0
    if cp.returncode != 0:
        raise RuntimeError(f"docker cp failed: {cp.stderr}")

    succeeded = False
    try:
        payload = {
            "persona_text": persona_text.strip(),
            "topic": topic,
            "excerpt_text": excerpt_path.read_text(encoding="utf-8").strip(),
            "snap_name": tmp_snap,
            "question": question,
            "max_tokens": max_tokens,
        }
        inner = delegate_mod.LIBRARIAN_INNER_SCRIPT.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
        t1 = time.perf_counter()
        proc = subprocess.run(  # noqa: S603
            [docker_bin, "exec", "-i", gateway_container, "python3", "-"],
            input=inner,
            capture_output=True,
            text=True,
            timeout=300,
        )
        exec_wall_s = time.perf_counter() - t1
        if proc.returncode != 0:
            raise RuntimeError(f"Librarian exec failed (rc={proc.returncode}):\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        data: dict[str, Any] = json.loads(proc.stdout)
        succeeded = True
    finally:
        if not succeeded:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(  # noqa: S603
                    [docker_bin, "exec", gateway_container, "rm", "-f", dest_path],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )

    data["copy_ms"] = round(copy_ms, 2)
    data["exec_wall_s"] = round(exec_wall_s, 4)
    return data


class LoreEngine:
    """Thread-safe serialized topic scorer + compiled shelf librarian runner."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        delegate_script: pathlib.Path | None = cfg["delegate_script"]
        if delegate_script is None:
            raise ValueError("LORE_DELEGATE_SCRIPT must be set to a topic-scoring Python script path")
        self.delegate_mod = _load_delegate_module(delegate_script)

        persona_file: pathlib.Path = cfg["persona_file"]
        if not persona_file.exists():
            raise FileNotFoundError(f"Librarian persona file not found at {persona_file}. Set LORE_PERSONA_FILE.")
        self.persona_text = persona_file.read_text(encoding="utf-8").strip()

        shelf_dir: pathlib.Path | None = cfg["shelf_dir"]
        if shelf_dir is None:
            shelf_dir = getattr(self.delegate_mod, "SHELF_DIR", None)
        if shelf_dir is None:
            raise ValueError("LORE_SHELF_DIR must be set (or provided as SHELF_DIR by the delegate module)")
        self.shelf_dir = pathlib.Path(shelf_dir).expanduser()

        manifest_path: pathlib.Path | None = cfg["manifest_path"]
        if manifest_path is None:
            manifest_path = getattr(self.delegate_mod, "MANIFEST_PATH", None)
        if manifest_path is None:
            manifest_path = self.shelf_dir / "manifest.json"
        self.manifest_path = pathlib.Path(manifest_path).expanduser()

        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.items_by_topic = {item["topic"]: item for item in self.manifest["items"]}
        self.slot_lock_file: pathlib.Path = cfg["slot_lock_file"]
        self.gateway_container: str = cfg["gateway_container"]
        self.gateway_snapshot_dir: str = cfg["gateway_snapshot_dir"]
        self.direct_llama_url: str = str(cfg.get("llama_url") or "").strip().rstrip("/")
        raw_snap_dir = cfg.get("snapshot_dir")
        self.direct_snapshot_dir: pathlib.Path | None = pathlib.Path(raw_snap_dir).expanduser() if raw_snap_dir is not None else None
        raw_contract_file = cfg.get("contract_file")
        if raw_contract_file is not None:
            self.contract_text = pathlib.Path(raw_contract_file).expanduser().read_text(encoding="utf-8").strip()
        else:
            self.contract_text = str(getattr(self.delegate_mod, "SHARED_CONTRACT", "") or "").strip()
        self.staging_mode: str = str(cfg.get("staging_mode") or DEFAULT_STAGING_MODE).strip().lower()
        if self.staging_mode not in VALID_STAGING_MODES:
            raise ValueError(f"Invalid staging_mode={self.staging_mode!r}; expected one of {sorted(VALID_STAGING_MODES)}")
        self.shelf_slot: int = int(cfg.get("shelf_slot", DEFAULT_SHELF_SLOT))
        self.shelf_dedicated_slot: bool = bool(cfg.get("shelf_dedicated_slot", False))
        if self.shelf_dedicated_slot and self.shelf_slot == 0:
            raise ValueError("LORE_SHELF_DEDICATED_SLOT=1 cannot be used with LORE_SHELF_SLOT=0 (shared chat slot)")
        self.max_tokens: int = cfg["max_tokens"]
        self.timeout_seconds: int = int(cfg.get("timeout_seconds", DEFAULT_REQUEST_TIMEOUT_SECONDS))
        self.deep_kb_root: pathlib.Path | None = cfg.get("deep_kb_root")
        raw_roots = cfg.get("deep_kb_roots")
        if raw_roots:
            self.deep_kb_roots: list[pathlib.Path] = [pathlib.Path(p).expanduser() for p in raw_roots]
        elif self.deep_kb_root is not None:
            self.deep_kb_roots = [self.deep_kb_root]
        else:
            self.deep_kb_roots = []
        if self.deep_kb_root is None and self.deep_kb_roots:
            self.deep_kb_root = self.deep_kb_roots[0]
        self.deep_llama_url: str = str(cfg.get("deep_llama_url") or DEFAULT_DEEP_LLAMA_URL).rstrip("/")
        self.deep_llama_slot: int = int(cfg.get("deep_llama_slot", DEFAULT_DEEP_LLAMA_SLOT))
        self.deep_max_steps: int = int(cfg.get("deep_max_steps", DEFAULT_DEEP_MAX_STEPS))
        self.deep_enable_thinking: bool = bool(cfg.get("deep_enable_thinking", False))
        self.deep_debug: bool = bool(cfg.get("deep_debug", False))
        self.deep_post_per_step: bool = bool(cfg.get("deep_post_per_step", False))
        deep_mode_raw = str(cfg.get("deep_mode", DEFAULT_DEEP_MODE) or DEFAULT_DEEP_MODE).strip().lower()
        self.deep_mode: str = deep_mode_raw if deep_mode_raw in {"map", "react"} else DEFAULT_DEEP_MODE
        self.deep_map_seeds: int = int(cfg.get("deep_map_seeds", DEFAULT_DEEP_MAP_SEEDS))
        self.deep_map_hops: int = int(cfg.get("deep_map_hops", DEFAULT_DEEP_MAP_HOPS))
        self.deep_map_max_nodes: int = int(cfg.get("deep_map_max_nodes", DEFAULT_DEEP_MAP_MAX_NODES))
        self.deep_map_max_edges: int = int(cfg.get("deep_map_max_edges", DEFAULT_DEEP_MAP_MAX_EDGES))
        default_min_score = DEFAULT_DEEP_MAP_MIN_SCORE if len(self.deep_kb_roots) > 1 else 0.0
        default_min_cov = DEFAULT_DEEP_MAP_MIN_COVERAGE if len(self.deep_kb_roots) > 1 else 0.0
        self.deep_map_min_score: float = float(cfg.get("deep_map_min_score", default_min_score))
        self.deep_map_min_coverage: float = float(cfg.get("deep_map_min_coverage", default_min_cov))
        self.deep_map_auto_thread: bool = bool(cfg.get("deep_map_auto_thread", True))
        deep_trace_raw = cfg.get("deep_trace_file")
        self.deep_trace_file: pathlib.Path | None = pathlib.Path(deep_trace_raw).expanduser() if deep_trace_raw else None
        self.wait_switch_enabled: bool = bool(cfg.get("wait_switch_enabled", True))
        shelf_ttl_raw = cfg.get("shelf_ttl_sec")
        self.shelf_ttl_sec: float | None = float(shelf_ttl_raw) if shelf_ttl_raw is not None else None
        exp_ver_raw = str(cfg.get("expected_kb_version") or "").strip()
        self.expected_kb_version: str | None = exp_ver_raw or None
        failures_raw = cfg.get("failures_file")
        self.failures_file: pathlib.Path | None = pathlib.Path(failures_raw).expanduser() if failures_raw else None
        if self.shelf_dedicated_slot and self.shelf_slot == self.deep_llama_slot and self.deep_kb_roots and self.deep_mode == "react":
            logger.warning(
                "LORE_SHELF_DEDICATED_SLOT=1 with LORE_SHELF_SLOT=%s conflicts with !deep ReACT slot=%s",
                self.shelf_slot,
                self.deep_llama_slot,
            )
        self._deep_toolkit: Any = None
        self._deep_toolkits: dict[str, Any] | None = None
        self._deep_registry: Any = None
        self._deep_lock = threading.Lock()
        self._lock = threading.Lock()
        logger.info(
            "LoreEngine initialized: %s shelf topics from %s (shelf_dir=%s, shelf_mode=%s, shelf_slot=%s, dedicated=%s, deep_kbs=%s, deep_slot=%s)",
            len(self.items_by_topic),
            self.manifest_path,
            self.shelf_dir,
            "direct" if (self.direct_llama_url and self.direct_snapshot_dir is not None) else "docker",
            self.shelf_slot,
            self.shelf_dedicated_slot,
            [p.name for p in self.deep_kb_roots] or "-",
            self.deep_llama_slot,
        )

    def _ensure_deep_toolkit(self) -> tuple[Any, Any]:
        if self._deep_toolkit is not None and self._deep_registry is not None:
            return self._deep_toolkit, self._deep_registry
        assert self.deep_kb_root is not None
        mods = _load_react_agent_package()
        tools_mod = mods["react_agent.tools"]
        toolkit = tools_mod.OkfKbToolkit(self.deep_kb_root, exclude_fto=True)
        registry = tools_mod.ToolRegistry()
        toolkit.register_tools(registry)
        self._deep_toolkit = toolkit
        self._deep_registry = registry
        return toolkit, registry

    def _ensure_deep_toolkits(self) -> dict[str, Any]:
        if self._deep_toolkits is not None:
            return self._deep_toolkits
        mods = _load_react_agent_package()
        tools_mod = mods["react_agent.tools"]
        toolkits: dict[str, Any] = {}
        for root in self.deep_kb_roots:
            resolved = root.expanduser().resolve()
            toolkits[resolved.name] = tools_mod.OkfKbToolkit(resolved, exclude_fto=True)
        self._deep_toolkits = toolkits
        return toolkits

    def _run_deep_map_unlocked(
        self,
        query: str,
        *,
        debug_enabled: bool,
        show_all: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        mods = _load_react_agent_package()
        gm_mod = mods["react_agent.graph_map"]

        toolkits = self._ensure_deep_toolkits()
        gm_cfg = gm_mod.GraphMapConfig(
            seed_top_k=self.deep_map_seeds,
            hops=self.deep_map_hops,
            max_nodes=200 if show_all else self.deep_map_max_nodes,
            max_edges=self.deep_map_max_edges,
            compact_max_periphery=200 if show_all else 10,
            compact_max_fields=200 if show_all else 10,
            compact_max_refs=200 if show_all else 10,
            compact_show_all=show_all,
            min_seed_score=self.deep_map_min_score,
            min_seed_coverage=self.deep_map_min_coverage,
        )
        if len(toolkits) > 1 and hasattr(gm_mod, "build_multi_kb_graph_map"):
            gm_result = gm_mod.build_multi_kb_graph_map(toolkits, query, gm_cfg)
        else:
            only_tk = next(iter(toolkits.values()))
            gm_result = gm_mod.build_graph_map(only_tk, query, gm_cfg)

        if self.deep_trace_file is not None:
            self.deep_trace_file.parent.mkdir(parents=True, exist_ok=True)
            with self.deep_trace_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(gm_result.to_dict(), ensure_ascii=False) + "\n")

        if getattr(gm_result, "below_threshold", False) or not gm_result.seed_ids:
            logger.info(
                "Deep graph_map below threshold: top_score=%.3f top_cov=%.3f latency=%.3fs query=%s",
                getattr(gm_result, "top_seed_score", 0.0),
                getattr(gm_result, "top_seed_coverage", 0.0),
                time.perf_counter() - t0,
                query[:80],
            )
            return {
                "mode": "deep_graph_map",
                "topic": None,
                "kb": None,
                "reply": OUT_OF_KNOWLEDGE_REPLY,
                "reply_chunks": [OUT_OF_KNOWLEDGE_REPLY],
                "citations": [],
                "visited_concepts": [],
                "stop_reason": "below_threshold",
                "total_steps": 1,
                "progress_delivered": False,
                "slot_erased": None,
                "latency_s": round(time.perf_counter() - t0, 3),
                "attachment": None,
                "thread_title": "",
                "thread_chunks": [],
            }

        reply = gm_result.compact_card.strip() or gm_result.markdown.strip() or OUT_OF_KNOWLEDGE_REPLY
        max_msgs = 20 if show_all else 2
        reply_chunks = gm_mod.split_card_messages(reply, max_chars=1900, max_messages=max_msgs)
        logger.info(
            "Deep graph_map reply: kb=%s seeds=%s nodes=%s/%s unique_edges=%s/%s card_chars=%s reply_chunks=%s show_all=%s latency=%.3fs debug=%s",
            getattr(gm_result, "kb_name", ""),
            gm_result.seed_ids,
            len(gm_result.citations),
            gm_result.total_nodes_found,
            gm_result.unique_edges_found,
            gm_result.total_edges_found,
            len(reply),
            len(reply_chunks),
            show_all,
            time.perf_counter() - t0,
            debug_enabled,
        )
        return {
            "mode": "deep_graph_map",
            "topic": None,
            "kb": getattr(gm_result, "kb_name", "") or None,
            "reply": reply,
            "reply_chunks": reply_chunks,
            "citations": gm_result.citations,
            "visited_concepts": gm_result.citations,
            "stop_reason": "graph_map",
            "total_steps": 1,
            "progress_delivered": False,
            "slot_erased": None,
            "latency_s": round(time.perf_counter() - t0, 3),
            "attachment": None,
            "thread_title": "",
            "thread_chunks": [],
            "evidence_summary": dict(getattr(gm_result, "evidence_summary", None) or {}),
            "broker_context": str(getattr(gm_result, "broker_context", "") or ""),
        }

    def _run_deep_agent_unlocked(
        self,
        query: str,
        *,
        debug_enabled: bool,
        on_progress: Callable[[dict[str, str]], None] | None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        mods = _load_react_agent_package()
        agent_mod = mods["react_agent.agent"]
        events_mod = mods["react_agent.events"]
        llm_mod = mods["react_agent.llm"]

        toolkit, registry = self._ensure_deep_toolkit()
        llm_client = llm_mod.LlamaHttpClient(
            base_url=self.deep_llama_url,
            slot=self.deep_llama_slot,
            enable_thinking=self.deep_enable_thinking,
            timeout_sec=float(self.timeout_seconds),
        )
        react_agent = agent_mod.ReactAgent(
            llm_client,
            registry,
            agent_mod.AgentConfig(
                max_steps=self.deep_max_steps,
                total_timeout_sec=float(self.timeout_seconds),
                persona_text=self.persona_text,
            ),
            kb_concept_count=toolkit.concept_count,
            concepts=toolkit.concepts,
        )
        display = DeepDisplaySession(post_per_step=self.deep_post_per_step, debug=debug_enabled)
        delivered = False

        def _emit(event: Any) -> None:
            nonlocal delivered
            if on_progress is not None:
                for op in display.consume_event(event):
                    on_progress(op)
                    delivered = True

        if self.deep_trace_file is not None:
            with events_mod.JsonlTraceWriter(self.deep_trace_file) as writer:

                def _emit_with_trace(event: Any) -> None:
                    _emit(event)
                    writer(event)

                result = react_agent.run(query, on_event=_emit_with_trace)
        else:
            result = react_agent.run(query, on_event=_emit)

        logger.info(
            "Deep reply: steps=%s stop=%s citations=%s latency=%.2fs slot=%s debug=%s",
            result.total_steps,
            result.stop_reason,
            result.citations,
            time.perf_counter() - t0,
            self.deep_llama_slot,
            debug_enabled,
        )
        return {
            "mode": "deep_answer",
            "topic": None,
            "reply": result.answer.strip() or OUT_OF_KNOWLEDGE_REPLY,
            "citations": result.citations,
            "visited_concepts": result.visited_concepts,
            "stop_reason": result.stop_reason,
            "total_steps": result.total_steps,
            "progress_delivered": delivered,
            "slot_erased": None,
            "latency_s": round(time.perf_counter() - t0, 3),
            "wait_switch": dict(getattr(result, "wait_switch", None) or {}),
            "broker_conflicts": list(getattr(result, "broker_conflicts", None) or []),
            "needs_reaudit_ids": list(getattr(result, "needs_reaudit_ids", None) or []),
            "domain_conflict_ids": list(getattr(result, "domain_conflict_ids", None) or []),
        }

    def _run_map_unlocked(self, query: str, *, map_limit: int | None = 10) -> dict[str, Any]:
        t0 = time.perf_counter()
        mods = _load_react_agent_package()
        gm_mod = mods["react_agent.graph_map"]

        toolkits = self._ensure_deep_toolkits()
        eff_max_edges = 2000 if map_limit is None else max(self.deep_map_max_edges, map_limit)
        gm_cfg = gm_mod.GraphMapConfig(
            seed_top_k=self.deep_map_seeds,
            hops=self.deep_map_hops,
            max_nodes=self.deep_map_max_nodes,
            max_edges=eff_max_edges,
            compact_max_relations=map_limit,
            min_seed_score=self.deep_map_min_score,
            min_seed_coverage=self.deep_map_min_coverage,
        )
        if len(toolkits) > 1 and hasattr(gm_mod, "build_multi_kb_graph_map"):
            gm_result = gm_mod.build_multi_kb_graph_map(toolkits, query, gm_cfg)
        else:
            only_tk = next(iter(toolkits.values()))
            gm_result = gm_mod.build_graph_map(only_tk, query, gm_cfg)

        if self.deep_trace_file is not None:
            self.deep_trace_file.parent.mkdir(parents=True, exist_ok=True)
            with self.deep_trace_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(gm_result.to_dict(), ensure_ascii=False) + "\n")

        if getattr(gm_result, "below_threshold", False) or not gm_result.seed_ids:
            logger.info(
                "Relation map below threshold: top_score=%.3f top_cov=%.3f latency=%.3fs query=%s",
                getattr(gm_result, "top_seed_score", 0.0),
                getattr(gm_result, "top_seed_coverage", 0.0),
                time.perf_counter() - t0,
                query[:80],
            )
            return {
                "mode": "relation_map",
                "topic": None,
                "kb": None,
                "reply": OUT_OF_KNOWLEDGE_REPLY,
                "reply_chunks": [OUT_OF_KNOWLEDGE_REPLY],
                "citations": [],
                "visited_concepts": [],
                "stop_reason": "below_threshold",
                "total_steps": 1,
                "progress_delivered": False,
                "slot_erased": None,
                "latency_s": round(time.perf_counter() - t0, 3),
                "attachment": None,
                "thread_title": "",
                "thread_chunks": [],
            }

        reply = gm_result.relation_card.strip() or OUT_OF_KNOWLEDGE_REPLY
        max_msgs = 2 if (map_limit is not None and map_limit <= 10) else 20
        reply_chunks = gm_mod.split_card_messages(reply, max_chars=1900, max_messages=max_msgs)
        logger.info(
            "Relation map reply: kb=%s seeds=%s limit=%s unique_edges=%s/%s card_chars=%s reply_chunks=%s latency=%.3fs",
            getattr(gm_result, "kb_name", ""),
            gm_result.seed_ids,
            "all" if map_limit is None else map_limit,
            gm_result.unique_edges_found,
            gm_result.total_edges_found,
            len(reply),
            len(reply_chunks),
            time.perf_counter() - t0,
        )
        return {
            "mode": "relation_map",
            "topic": None,
            "kb": getattr(gm_result, "kb_name", "") or None,
            "reply": reply,
            "reply_chunks": reply_chunks,
            "citations": gm_result.citations,
            "visited_concepts": gm_result.citations,
            "stop_reason": "relation_map",
            "total_steps": 1,
            "progress_delivered": False,
            "slot_erased": None,
            "latency_s": round(time.perf_counter() - t0, 3),
            "attachment": None,
            "thread_title": "",
            "thread_chunks": [],
        }

    def _handle_map_query(
        self,
        query: str,
        *,
        author: str,
        author_id: int,
        channel_id: int,
        map_limit: int | None = 10,
    ) -> dict[str, Any]:
        if not query:
            return {
                "mode": "map_usage",
                "topic": None,
                "reply": MAP_EMPTY_QUERY_REPLY,
                "citations": [],
                "progress_delivered": False,
                "slot_erased": None,
            }
        if not self.deep_kb_roots:
            return {
                "mode": "map_not_configured",
                "topic": None,
                "reply": MAP_NOT_CONFIGURED_REPLY,
                "citations": [],
                "progress_delivered": False,
                "slot_erased": None,
            }

        logger.info(
            "Processing relation map turn from %s (%s) ch=%s limit=%s: %s",
            author,
            author_id,
            channel_id,
            "all" if map_limit is None else map_limit,
            query[:80],
        )
        with self._deep_lock:
            return self._run_map_unlocked(query, map_limit=map_limit)

    def _run_concepts_unlocked(self, query: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        mods = _load_react_agent_package()
        gm_mod = mods["react_agent.graph_map"]

        toolkits = self._ensure_deep_toolkits()
        gm_cfg = gm_mod.GraphMapConfig(
            seed_top_k=self.deep_map_seeds,
            hops=self.deep_map_hops,
            max_nodes=self.deep_map_max_nodes,
            max_edges=self.deep_map_max_edges,
            min_seed_score=self.deep_map_min_score,
            min_seed_coverage=self.deep_map_min_coverage,
        )
        if len(toolkits) > 1 and hasattr(gm_mod, "build_multi_kb_graph_map"):
            gm_result = gm_mod.build_multi_kb_graph_map(toolkits, query, gm_cfg)
        else:
            only_tk = next(iter(toolkits.values()))
            gm_result = gm_mod.build_graph_map(only_tk, query, gm_cfg)

        if self.deep_trace_file is not None:
            self.deep_trace_file.parent.mkdir(parents=True, exist_ok=True)
            with self.deep_trace_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(gm_result.to_dict(), ensure_ascii=False) + "\n")

        if getattr(gm_result, "below_threshold", False) or not gm_result.seed_ids:
            logger.info(
                "Concepts list below threshold: top_score=%.3f top_cov=%.3f latency=%.3fs query=%s",
                getattr(gm_result, "top_seed_score", 0.0),
                getattr(gm_result, "top_seed_coverage", 0.0),
                time.perf_counter() - t0,
                query[:80],
            )
            return {
                "mode": "concepts_list",
                "topic": None,
                "kb": None,
                "reply": OUT_OF_KNOWLEDGE_REPLY,
                "reply_chunks": [OUT_OF_KNOWLEDGE_REPLY],
                "citations": [],
                "visited_concepts": [],
                "stop_reason": "below_threshold",
                "total_steps": 1,
                "progress_delivered": False,
                "slot_erased": None,
                "latency_s": round(time.perf_counter() - t0, 3),
                "attachment": None,
                "thread_title": "",
                "thread_chunks": [],
            }

        reply = gm_result.concepts_card.strip() or OUT_OF_KNOWLEDGE_REPLY
        reply_chunks = gm_mod.split_card_messages(reply, max_chars=1900, max_messages=2)
        logger.info(
            "Concepts list reply: kb=%s seeds=%s nodes=%s/%s card_chars=%s latency=%.3fs",
            getattr(gm_result, "kb_name", ""),
            gm_result.seed_ids,
            len(gm_result.citations),
            gm_result.total_nodes_found,
            len(reply),
            time.perf_counter() - t0,
        )
        return {
            "mode": "concepts_list",
            "topic": None,
            "kb": getattr(gm_result, "kb_name", "") or None,
            "reply": reply,
            "reply_chunks": reply_chunks,
            "citations": gm_result.citations,
            "visited_concepts": gm_result.citations,
            "stop_reason": "concepts_list",
            "total_steps": 1,
            "progress_delivered": False,
            "slot_erased": None,
            "latency_s": round(time.perf_counter() - t0, 3),
            "attachment": None,
            "thread_title": "",
            "thread_chunks": [],
        }

    def _handle_concepts_query(
        self,
        query: str,
        *,
        author: str,
        author_id: int,
        channel_id: int,
    ) -> dict[str, Any]:
        if not query:
            return {
                "mode": "concepts_usage",
                "topic": None,
                "reply": CONCEPTS_EMPTY_QUERY_REPLY,
                "citations": [],
                "progress_delivered": False,
                "slot_erased": None,
            }
        if not self.deep_kb_roots:
            return {
                "mode": "concepts_not_configured",
                "topic": None,
                "reply": CONCEPTS_NOT_CONFIGURED_REPLY,
                "citations": [],
                "progress_delivered": False,
                "slot_erased": None,
            }

        logger.info(
            "Processing concepts list turn from %s (%s) ch=%s: %s",
            author,
            author_id,
            channel_id,
            query[:80],
        )
        with self._deep_lock:
            return self._run_concepts_unlocked(query)

    def _handle_deep_query(
        self,
        query: str,
        *,
        author: str,
        author_id: int,
        channel_id: int,
        debug_override: bool,
        show_all: bool = False,
        on_progress: Callable[[dict[str, str]], None] | None,
    ) -> dict[str, Any]:
        if not query:
            return {
                "mode": "deep_usage",
                "topic": None,
                "reply": DEEP_EMPTY_QUERY_REPLY,
                "citations": [],
                "progress_delivered": False,
                "slot_erased": None,
            }
        if not self.deep_kb_roots:
            return {
                "mode": "deep_not_configured",
                "topic": None,
                "reply": DEEP_NOT_CONFIGURED_REPLY,
                "citations": [],
                "progress_delivered": False,
                "slot_erased": None,
            }

        debug_enabled = self.deep_debug or debug_override
        logger.info(
            "Processing deep turn from %s (%s) ch=%s slot=%s debug=%s show_all=%s: %s",
            author,
            author_id,
            channel_id,
            self.deep_llama_slot,
            debug_enabled,
            show_all,
            query[:80],
        )

        with self._deep_lock:
            if self.deep_mode == "map":
                return self._run_deep_map_unlocked(query, debug_enabled=debug_enabled, show_all=show_all)
            if self.deep_llama_slot == 0:
                with self._lock:
                    self.slot_lock_file.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.slot_lock_file, "a+", encoding="utf-8") as lock_fh:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                        try:
                            return self._run_deep_agent_unlocked(query, debug_enabled=debug_enabled, on_progress=on_progress)
                        finally:
                            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            return self._run_deep_agent_unlocked(query, debug_enabled=debug_enabled, on_progress=on_progress)

    def handle_query(
        self,
        content: str,
        author: str,
        author_id: int,
        channel_id: int,
        mentioned: bool,
        replied_query: str = "",
        thread_query: str = "",
        *,
        on_progress: Callable[[dict[str, str]], None] | None = None,
    ) -> dict[str, Any]:
        cleaned = content.strip()
        if not cleaned:
            return {
                "mode": "greeting",
                "topic": None,
                "reply": GREETING_REPLY,
                "citations": [],
                "slot_erased": None,
            }

        if parse_help_command(cleaned):
            return {
                "mode": "help",
                "topic": None,
                "reply": HELP_REPLY,
                "citations": [],
                "slot_erased": None,
                "attachment": None,
                "thread_title": "",
                "thread_chunks": [],
                "reply_chunks": split_discord_message(HELP_REPLY),
            }

        fallback_query = normalize_replied_query(replied_query) or normalize_replied_query(thread_query)

        is_concepts, concepts_query = parse_concepts_command(cleaned)
        if is_concepts:
            return self._handle_concepts_query(
                concepts_query or fallback_query,
                author=author,
                author_id=author_id,
                channel_id=channel_id,
            )

        is_map, map_query, map_limit = parse_map_command_with_limit(cleaned)
        if is_map:
            return self._handle_map_query(
                map_query or fallback_query,
                author=author,
                author_id=author_id,
                channel_id=channel_id,
                map_limit=map_limit,
            )

        is_deep, deep_query, debug_override, show_all = parse_deep_command_with_all(cleaned)
        if is_deep:
            return self._handle_deep_query(
                deep_query or fallback_query,
                author=author,
                author_id=author_id,
                channel_id=channel_id,
                debug_override=debug_override,
                show_all=show_all,
                on_progress=on_progress,
            )

        if self._lock.locked():
            logger.info(
                "Queued turn from %s (%s) in channel %s waiting for lock",
                author,
                author_id,
                channel_id,
            )

        with self._lock:
            if self.shelf_slot == 0:
                self.slot_lock_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.slot_lock_file, "a+", encoding="utf-8") as lock_fh:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                    try:
                        res = self._handle_query_locked(cleaned, author, author_id, channel_id, mentioned)
                    finally:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            else:
                res = self._handle_query_locked(cleaned, author, author_id, channel_id, mentioned)
        if res.get("_escalate_thinking"):
            return self._handle_wait_switch_escalation(
                cleaned,
                topic=str(res.get("topic") or ""),
                ws_info=dict(res.get("wait_switch") or {}),
                t0=float(res.get("t0") or time.perf_counter()),
                author=author,
                author_id=author_id,
                channel_id=channel_id,
                on_progress=on_progress,
            )
        return res

    def record_failure(self, *, query: str, got: str, expected: str, cause: str) -> dict[str, Any]:
        """Append one minimal failure record to ``self.failures_file``."""
        if self.failures_file is None:
            raise ValueError("LORE_FAILURES_FILE is not configured")
        mods = _load_knowledge_shelf_package()
        failures_mod = mods["knowledge_shelf.failures"]
        return failures_mod.record_failure(
            self.failures_file,
            query=query,
            got=got,
            expected=expected,
            cause=cause,
        )

    def _evaluate_shelf_wait_switch(
        self,
        content: str,
        topic: str,
        item: dict[str, Any],
        sres: dict[str, Any],
    ) -> dict[str, Any]:
        mods = _load_knowledge_shelf_package()
        ws_mod = mods["knowledge_shelf.wait_switch"]
        retrieved_items: list[dict[str, Any]] = []
        cog_flags = item.get("cognitive_flags") if isinstance(item.get("cognitive_flags"), dict) else {}
        if (
            bool(item.get("needs_reaudit"))
            or bool(item.get("flag_domain_conflict"))
            or bool(cog_flags.get("needs_reaudit"))
            or bool(cog_flags.get("flag_domain_conflict"))
        ):
            retrieved_items.append(
                {
                    "concept_id": str(topic),
                    "needs_reaudit": bool(item.get("needs_reaudit") or cog_flags.get("needs_reaudit")),
                    "flag_domain_conflict": bool(item.get("flag_domain_conflict") or cog_flags.get("flag_domain_conflict")),
                }
            )
        for key in ("concepts", "included_concepts"):
            embedded = item.get(key)
            if isinstance(embedded, list):
                for entry in embedded:
                    if isinstance(entry, dict):
                        retrieved_items.append(entry)
        if self.deep_kb_roots:
            # Do not acquire _deep_lock while _lock is held (avoids AB-BA inversion when deep_llama_slot == 0).
            try:
                toolkits = self._ensure_deep_toolkits()
            except Exception as exc:
                logger.warning("Failed to load deep toolkits during Wait Switch check: %s", exc)
                toolkits = {}
            raw_cids = item.get("concept_ids")
            explicit_cids = [str(c) for c in raw_cids if c] if isinstance(raw_cids, list) else []
            for tk in toolkits.values():
                if explicit_cids:
                    for cid in explicit_cids:
                        concept = tk.concepts.get(cid)
                        if isinstance(concept, dict):
                            retrieved_items.append(concept)
                else:
                    try:
                        ranked, _ = tk._search.rank_bm25(tk.bm25_index, content)
                    except Exception:
                        ranked = []
                    for cid, _score, _matched in ranked[:3]:
                        concept = tk.concepts.get(cid)
                        if isinstance(concept, dict):
                            retrieved_items.append(concept)
        stale = False
        if self.expected_kb_version is not None or self.shelf_ttl_sec is not None:
            stale = bool(
                ws_mod.is_shelf_stale(
                    item,
                    expected_kb_version=self.expected_kb_version,
                    ttl_sec=self.shelf_ttl_sec,
                )
            )
        ws_res = ws_mod.evaluate_wait_switch(
            ws_mod.WaitSwitchInput(
                query=content,
                retrieved_items=retrieved_items,
                shelf_version_stale=stale,
            )
        )
        return ws_mod.apply_wait_switch_to_route(sres, ws_res)

    def _handle_wait_switch_escalation(
        self,
        query: str,
        *,
        topic: str,
        ws_info: dict[str, Any],
        t0: float,
        author: str,
        author_id: int,
        channel_id: int,
        on_progress: Callable[[dict[str, str]], None] | None,
    ) -> dict[str, Any]:
        reasons = [str(r) for r in (ws_info.get("reasons") or []) if r]
        reasons_txt = ", ".join(reasons) if reasons else "policy"
        if self.deep_kb_roots:
            deep_res = self._handle_deep_query(
                query,
                author=author,
                author_id=author_id,
                channel_id=channel_id,
                debug_override=False,
                show_all=False,
                on_progress=on_progress,
            )
            deep_res["escalated_from"] = "shelf"
            deep_res["escalated_topic"] = topic or None
            deep_res["bypass_reflex"] = True
            deep_res["wait_switch"] = ws_info
            if deep_res.get("mode") == "deep_graph_map" and deep_res.get("stop_reason") != "below_threshold":
                banner = f"⚡ Wait Switch ({reasons_txt}) により一次根拠・熟考経路へ切り替えました"
                reply_body = str(deep_res.get("reply") or "").strip()
                combined = f"{banner}\n\n{reply_body}" if reply_body else banner
                mods = _load_react_agent_package()
                gm_mod = mods["react_agent.graph_map"]
                deep_res["reply"] = combined
                deep_res["reply_chunks"] = gm_mod.split_card_messages(combined, max_chars=1900, max_messages=3)
            return deep_res

        banner = (
            f"⚡ Wait Switch ({reasons_txt}) により Compiled Shelf の即時応答を停止しました。"
            "一次根拠・熟考経路（LORE_DEEP_KB_ROOT）が未設定のため、未検証または古い可能性があるスナップショットでは回答しません。"
        )
        return {
            "mode": "thinking_required",
            "topic": topic or None,
            "escalated_from": "shelf",
            "escalated_topic": topic or None,
            "bypass_reflex": True,
            "wait_switch": ws_info,
            "reply": banner,
            "reply_chunks": split_discord_message(banner, limit=1900),
            "citations": [],
            "slot_erased": None,
            "latency_s": round(time.perf_counter() - t0, 3),
        }

    def _handle_query_locked(
        self,
        content: str,
        author: str,
        author_id: int,
        channel_id: int,
        mentioned: bool,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        logger.info(
            "Processing turn from %s (%s) ch=%s mentioned=%s: %s",
            author,
            author_id,
            channel_id,
            mentioned,
            content[:80],
        )

        if is_greeting(content) and len(content) <= 24:
            logger.info("Fast greeting reply (%.1f ms)", (time.perf_counter() - t0) * 1000.0)
            return {
                "mode": "greeting",
                "topic": None,
                "reply": GREETING_REPLY,
                "citations": [],
                "slot_erased": None,
            }

        scoring_out = self.delegate_mod.score_utterances(self.manifest, [content])
        sres = scoring_out["results"][0]
        route = sres["route"]
        topic = sres["selected_topic"]
        logger.info(
            "Topic score: route=%s topic=%s hybrid=%.4f bm25=%.3f emb=%.4f best=%s score_ms=%.1f",
            route,
            topic or "-",
            sres["best_hybrid_score"],
            sres["best_bm25_max"],
            sres["best_emb_max"],
            sres["best_candidate"],
            sres["score_ms"],
        )

        if route == "delegate" and topic is not None and topic in self.items_by_topic:
            item = self.items_by_topic[topic]
            ws_info: dict[str, Any] = {"should_wait": False, "mode": "reflex", "reasons": []}
            if self.wait_switch_enabled:
                routed = self._evaluate_shelf_wait_switch(content, topic, item, sres)
                ws_info = dict(routed.get("wait_switch") or ws_info)
                if ws_info.get("should_wait"):
                    logger.info(
                        "Wait Switch escalating shelf turn: topic=%s reasons=%s",
                        topic,
                        ws_info.get("reasons"),
                    )
                    return {
                        "_escalate_thinking": True,
                        "topic": topic,
                        "wait_switch": ws_info,
                        "t0": t0,
                    }
            if self.direct_llama_url and self.direct_snapshot_dir is not None:
                lib = ask_librarian_direct(
                    item,
                    content,
                    self.persona_text,
                    self.contract_text,
                    shelf_dir=self.shelf_dir,
                    llama_url=self.direct_llama_url,
                    snapshot_dir=self.direct_snapshot_dir,
                    slot=self.shelf_slot,
                    staging_mode=self.staging_mode,
                    dedicated_slot=self.shelf_dedicated_slot,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout_seconds,
                    expected_kb_version=self.expected_kb_version,
                    ttl_sec=self.shelf_ttl_sec,
                )
            else:
                lib = ask_librarian_standalone(
                    self.delegate_mod,
                    item,
                    content,
                    self.persona_text,
                    shelf_dir=self.shelf_dir,
                    gateway_container=self.gateway_container,
                    gateway_snapshot_dir=self.gateway_snapshot_dir,
                    max_tokens=self.max_tokens,
                )
            answer = lib["answer"].strip() or OUT_OF_KNOWLEDGE_REPLY
            cids = self.delegate_mod.extract_concept_ids(answer)
            logger.info(
                "Shelf reply: topic=%s stage=%s restore_skipped=%s restore=%.1fms cache_n=%s gen=%.2fs total=%.2fs erased=%s deleted=%s citations=%s",
                topic,
                lib.get("stage_mode", "docker"),
                lib.get("restore_skipped", False),
                lib.get("restore_ms", 0.0),
                lib.get("cache_n", 0),
                lib.get("gen_s", 0.0),
                lib.get("total_s", 0.0),
                lib.get("slot_erased"),
                lib.get("temp_snap_deleted"),
                cids,
            )
            reply_with_footer, reply_chunks = append_command_footer(answer, limit=1900)
            return {
                "mode": "shelf_answer",
                "topic": topic,
                "reply": reply_with_footer,
                "reply_chunks": reply_chunks,
                "citations": cids,
                "slot_erased": lib.get("slot_erased"),
                "temp_snap_deleted": lib.get("temp_snap_deleted"),
                "latency_s": round(time.perf_counter() - t0, 3),
                "wait_switch": ws_info,
            }

        if is_greeting(content):
            return {
                "mode": "greeting",
                "topic": None,
                "reply": GREETING_REPLY,
                "citations": [],
                "slot_erased": None,
                "latency_s": round(time.perf_counter() - t0, 3),
            }

        return {
            "mode": "out_of_knowledge",
            "topic": None,
            "reply": OUT_OF_KNOWLEDGE_REPLY,
            "citations": [],
            "slot_erased": None,
            "latency_s": round(time.perf_counter() - t0, 3),
        }


# Optional IPC worker script executed inside LORE_DOCKER_CONTAINER when
# discord.py is not installed on the host.
CONTAINER_WORKER_CODE = r"""
import asyncio
import io
import json
import logging
import os
import re
import signal
import sys
import threading

import discord

IPC_PREFIX = "__LORE_IPC__"
ALLOWED_BOT_IDS = frozenset(
    int(part.strip())
    for part in os.environ.get("LORE_ALLOWED_BOT_IDS", "").split(",")
    if part.strip().isdigit()
)
RAW_CHANNEL_ID = os.environ.get("LORE_CHANNEL_ID", "").strip()
DEDICATED_CHANNEL_ID = int(RAW_CHANNEL_ID) if RAW_CHANNEL_ID.isdigit() else None
TIMEOUT_SECONDS = float(os.environ.get("LORE_REQUEST_TIMEOUT_SECONDS", "180"))
TOKEN = os.environ.get("LORE_BOT_TOKEN", "").strip()

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] lore_worker: %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("lore_worker")

class RedactFilter(logging.Filter):
    def __init__(self, secret):
        super().__init__()
        self.secret = secret
    def filter(self, record):
        if self.secret and len(self.secret) >= 8:
            msg = record.getMessage()
            if self.secret in msg:
                record.msg = msg.replace(self.secret, "[REDACTED]")
                record.args = ()
        return True

logging.getLogger().addFilter(RedactFilter(TOKEN))

if not TOKEN:
    log.error("LORE_BOT_TOKEN is empty")
    sys.exit(2)

def emit(obj):
    sys.stdout.write(IPC_PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

def strip_bot_mention(content, bot_id):
    cleaned = re.sub(rf"<@!?{bot_id}>", "", content)
    return re.sub(r"\s+", " ", cleaned).strip()

async def resolve_replied_query(message, bot_id):
    ref = getattr(message, "reference", None)
    if ref is None:
        return ""
    ref_msg = getattr(ref, "resolved", None)
    if ref_msg is None or not hasattr(ref_msg, "author"):
        ref_id = getattr(ref, "message_id", None)
        fetch_fn = getattr(message.channel, "fetch_message", None)
        if ref_id and fetch_fn is not None:
            try:
                ref_msg = await fetch_fn(ref_id)
            except Exception:
                ref_msg = None
    if ref_msg is None or not hasattr(ref_msg, "author"):
        return ""
    # If replying to the bot's own reply, step one hop back to recover the original user query.
    if getattr(ref_msg.author, "id", None) == bot_id:
        parent_ref = getattr(ref_msg, "reference", None)
        parent_msg = getattr(parent_ref, "resolved", None) if parent_ref is not None else None
        if (parent_msg is None or not hasattr(parent_msg, "author")) and parent_ref is not None:
            p_id = getattr(parent_ref, "message_id", None)
            fetch_fn = getattr(message.channel, "fetch_message", None)
            if p_id and fetch_fn is not None:
                try:
                    parent_msg = await fetch_fn(p_id)
                except Exception:
                    parent_msg = None
        if parent_msg is not None and hasattr(parent_msg, "content"):
            ref_msg = parent_msg
    raw = getattr(ref_msg, "content", "") or ""
    return strip_bot_mention(raw, bot_id)

async def resolve_thread_top_query(message, bot_id):
    channel = getattr(message, "channel", None)
    if not isinstance(channel, discord.Thread):
        return ""
    starter = getattr(channel, "starter_message", None)
    if starter is None:
        parent = getattr(channel, "parent", None)
        if parent is not None and hasattr(parent, "fetch_message"):
            try:
                starter = await parent.fetch_message(channel.id)
            except Exception:
                starter = None
    if starter is None and hasattr(channel, "history"):
        try:
            async for item in channel.history(limit=3, oldest_first=True):
                if getattr(item, "content", ""):
                    starter = item
                    break
        except Exception:
            starter = None
    if starter is None:
        return ""
    raw = getattr(starter, "content", "") or ""
    return strip_bot_mention(raw, bot_id)

intents = discord.Intents.default()
intents.message_content = True
intents.messages = True
intents.guilds = True

client = discord.Client(intents=intents)
pending = {}
req_seq = 0
loop_ref = {"loop": None}
turn_lock = asyncio.Lock()

def stdin_reader():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            log.warning("Invalid IPC line from host: %s", exc)
            continue
        rid = msg.get("id")
        loop = loop_ref["loop"]
        if rid is not None and loop is not None:
            q = pending.get(rid)
            if q is not None:
                loop.call_soon_threadsafe(q.put_nowait, msg)
    log.info("Host stdin closed; exiting worker")
    os._exit(0)

def _sig_handler(sig, _frame):
    log.info("Worker received signal %s, shutting down", sig)
    os._exit(0)

signal.signal(signal.SIGINT, _sig_handler)
signal.signal(signal.SIGTERM, _sig_handler)

@client.event
async def on_ready():
    assert client.user is not None
    loop_ref["loop"] = asyncio.get_running_loop()
    log.info(
        "Lore bot logged in as %s (ID: %s) | dedicated_channel=%s | allowed_bot_ids=%s",
        client.user,
        client.user.id,
        DEDICATED_CHANNEL_ID,
        sorted(ALLOWED_BOT_IDS),
    )
    emit({
        "type": "ready",
        "user": str(client.user),
        "user_id": client.user.id,
        "dedicated_channel_id": DEDICATED_CHANNEL_ID,
    })

@client.event
async def on_message(message):
    global req_seq
    if client.user is None:
        return
    if message.author.id == client.user.id:
        return
    if message.author.bot and message.author.id not in ALLOWED_BOT_IDS:
        return

    mentioned = (
        client.user in message.mentions
        or f"<@{client.user.id}>" in message.content
        or f"<@!{client.user.id}>" in message.content
    )
    in_dedicated = DEDICATED_CHANNEL_ID is not None and message.channel.id == DEDICATED_CHANNEL_ID
    if not mentioned and not in_dedicated:
        return

    raw_content = message.clean_content if hasattr(message, "clean_content") else message.content
    content = strip_bot_mention(message.content, client.user.id) if mentioned else raw_content.strip()
    if mentioned and not content:
        content = raw_content.replace(f"@{client.user.display_name}", "").strip()

    author_name = (
        getattr(message.author, "display_name", None)
        or getattr(message.author, "name", None)
        or "User"
    ).strip()

    async with message.channel.typing():
        async with turn_lock:
            replied_query = await resolve_replied_query(message, client.user.id)
            thread_query = await resolve_thread_top_query(message, client.user.id)
            req_seq += 1
            rid = req_seq
            q = asyncio.Queue()
            pending[rid] = q
            emit({
                "type": "message",
                "id": rid,
                "channel_id": message.channel.id,
                "channel_name": getattr(message.channel, "name", str(message.channel.id)),
                "author": author_name,
                "author_id": message.author.id,
                "mentioned": mentioned,
                "in_dedicated": in_dedicated,
                "replied_query": replied_query,
                "thread_query": thread_query,
                "content": content,
            })
            progress_msg = None
            resp = None
            try:
                while True:
                    frame = await asyncio.wait_for(q.get(), timeout=TIMEOUT_SECONDS)
                    ftype = frame.get("type", "final")
                    if ftype == "progress":
                        op = frame.get("op")
                        text = (frame.get("text") or "").strip()
                        if not text:
                            continue
                        if op == "edit_or_send":
                            if progress_msg is None:
                                progress_msg = await message.channel.send(text)
                            else:
                                await progress_msg.edit(content=text)
                        elif op == "send_new_progress":
                            progress_msg = await message.channel.send(text)
                        else:
                            await message.channel.send(text)
                        continue
                    resp = frame
                    break
            except asyncio.TimeoutError:
                log.warning("Timed out waiting for host reply on req_id=%s", rid)
                await message.channel.send("申し訳ございません。お調べがタイムアウトいたしました。")
                return
            finally:
                pending.pop(rid, None)

            if resp is not None and not resp.get("progress_delivered"):
                reply = (resp.get("reply") or "").strip()
                attachment = resp.get("attachment")
                thread_title = (resp.get("thread_title") or "").strip()
                thread_chunks = resp.get("thread_chunks") or []
                is_thread = isinstance(message.channel, discord.Thread)
                file_obj = None
                if isinstance(attachment, dict) and attachment.get("filename") and attachment.get("content"):
                    file_obj = discord.File(
                        io.BytesIO(str(attachment["content"]).encode("utf-8")),
                        filename=str(attachment["filename"]),
                    )
                sent_msg = None
                if reply:
                    resp_chunks = resp.get("reply_chunks")
                    if isinstance(resp_chunks, list) and resp_chunks:
                        chunks = [str(c) for c in resp_chunks if str(c).strip()]
                    else:
                        chunks = [reply[i:i+1900] for i in range(0, len(reply), 1900)]
                    for idx, chunk in enumerate(chunks):
                        if idx == 0 and file_obj is not None:
                            sent_msg = await message.channel.send(chunk, file=file_obj)
                        else:
                            sent_msg = await message.channel.send(chunk)
                elif file_obj is not None:
                    sent_msg = await message.channel.send(file=file_obj)

                if thread_chunks:
                    target = message.channel if is_thread else None
                    if target is None and sent_msg is not None and thread_title:
                        try:
                            target = await sent_msg.create_thread(name=thread_title[:95])
                        except Exception as exc:
                            log.warning("Failed to create detail thread: %s", exc)
                    if target is not None:
                        for tchunk in thread_chunks:
                            text = str(tchunk or "").strip()
                            for i in range(0, len(text), 1900):
                                await target.send(text[i:i+1900])

threading.Thread(target=stdin_reader, daemon=True).start()
client.run(TOKEN, log_handler=None)
"""


def _run_direct(cfg: dict[str, Any], token: str, engine: LoreEngine) -> int:
    """Run Lore directly in-process when discord.py is installed locally."""
    import discord

    dedicated_channel_id: int | None = cfg["dedicated_channel_id"]
    allowed_bot_ids: frozenset[int] = cfg["allowed_bot_ids"]

    intents = discord.Intents.default()
    intents.message_content = True
    intents.messages = True
    intents.guilds = True

    client = discord.Client(intents=intents)
    turn_lock = asyncio.Lock()

    @client.event
    async def on_ready() -> None:
        assert client.user is not None
        logger.info(
            "Lore bot logged in as %s (ID: %s) | dedicated_channel=%s | allowed_bot_ids=%s",
            client.user,
            client.user.id,
            dedicated_channel_id,
            sorted(allowed_bot_ids),
        )

    @client.event
    async def on_message(message: discord.Message) -> None:
        if client.user is None:
            return
        mention_ids = {u.id for u in message.mentions}
        if not should_lore_respond(
            author_id=message.author.id,
            author_is_bot=bool(message.author.bot),
            bot_id=client.user.id,
            channel_id=message.channel.id,
            content=message.content,
            mention_ids=mention_ids,
            dedicated_channel_id=dedicated_channel_id,
            allowed_bot_ids=allowed_bot_ids,
        ):
            return

        mentioned = client.user.id in mention_ids or f"<@{client.user.id}>" in message.content or f"<@!{client.user.id}>" in message.content
        raw_content = message.clean_content if hasattr(message, "clean_content") else message.content
        content = strip_bot_mention(message.content, client.user.id) if mentioned else raw_content.strip()
        if mentioned and not content:
            content = raw_content.replace(f"@{client.user.display_name}", "").strip()

        author_name = (getattr(message.author, "display_name", None) or getattr(message.author, "name", None) or "User").strip()

        async with message.channel.typing():
            async with turn_lock:
                loop = asyncio.get_running_loop()
                progress_msg: discord.Message | None = None

                async def _apply_progress_op(op_dict: dict[str, str]) -> None:
                    nonlocal progress_msg
                    op = op_dict.get("op")
                    text = (op_dict.get("text") or "").strip()
                    if not text:
                        return
                    if op == "edit_or_send":
                        if progress_msg is None:
                            progress_msg = await message.channel.send(text)
                        else:
                            await progress_msg.edit(content=text)
                    elif op == "send_new_progress":
                        progress_msg = await message.channel.send(text)
                    else:
                        await message.channel.send(text)

                def _on_progress(op_dict: dict[str, str]) -> None:
                    asyncio.run_coroutine_threadsafe(_apply_progress_op(op_dict), loop).result(timeout=30)

                progress_delivered = False
                replied_query = ""
                ref = getattr(message, "reference", None)
                if ref is not None:
                    ref_msg = getattr(ref, "resolved", None)
                    if (ref_msg is None or not hasattr(ref_msg, "author")) and getattr(ref, "message_id", None):
                        with contextlib.suppress(Exception):
                            ref_msg = await message.channel.fetch_message(ref.message_id)
                    if ref_msg is not None and hasattr(ref_msg, "author"):
                        if ref_msg.author.id == client.user.id and getattr(ref_msg, "reference", None) is not None:
                            pref = ref_msg.reference
                            pmsg = getattr(pref, "resolved", None)
                            if (pmsg is None or not hasattr(pmsg, "author")) and getattr(pref, "message_id", None):
                                with contextlib.suppress(Exception):
                                    pmsg = await message.channel.fetch_message(pref.message_id)
                            if pmsg is not None and hasattr(pmsg, "content"):
                                ref_msg = pmsg
                        replied_query = strip_bot_mention(getattr(ref_msg, "content", "") or "", client.user.id)
                thread_query = ""
                if isinstance(message.channel, discord.Thread):
                    starter = getattr(message.channel, "starter_message", None)
                    if starter is None:
                        parent = getattr(message.channel, "parent", None)
                        if parent is not None and hasattr(parent, "fetch_message"):
                            with contextlib.suppress(Exception):
                                starter = await parent.fetch_message(message.channel.id)
                    if starter is None and hasattr(message.channel, "history"):
                        with contextlib.suppress(Exception):
                            async for item in message.channel.history(limit=3, oldest_first=True):
                                if getattr(item, "content", ""):
                                    starter = item
                                    break
                    if starter is not None:
                        thread_query = strip_bot_mention(getattr(starter, "content", "") or "", client.user.id)
                try:
                    res = await asyncio.to_thread(
                        engine.handle_query,
                        content,
                        author_name,
                        message.author.id,
                        message.channel.id,
                        mentioned,
                        replied_query,
                        thread_query,
                        on_progress=_on_progress,
                    )
                    reply = str(res["reply"]).strip()
                    progress_delivered = bool(res.get("progress_delivered", False))
                    logger.info(
                        "Delivered mode=%s topic=%s erased=%s progress_delivered=%s reply=%s",
                        res.get("mode"),
                        res.get("topic") or "-",
                        res.get("slot_erased"),
                        progress_delivered,
                        reply[:60],
                    )
                except Exception as exc:
                    logger.error("Error handling message: %s", exc, exc_info=True)
                    reply = ERROR_FALLBACK_REPLY

                if not progress_delivered:
                    import io

                    attachment = res.get("attachment")
                    thread_title = (res.get("thread_title") or "").strip()
                    thread_chunks = res.get("thread_chunks") or []
                    file_obj = None
                    if isinstance(attachment, dict) and attachment.get("filename") and attachment.get("content"):
                        file_obj = discord.File(
                            io.BytesIO(str(attachment["content"]).encode("utf-8")),
                            filename=str(attachment["filename"]),
                        )
                    resp_chunks = res.get("reply_chunks")
                    chunks = (
                        [str(c) for c in resp_chunks if str(c).strip()]
                        if isinstance(resp_chunks, list) and resp_chunks
                        else split_discord_message(reply)
                    )
                    sent_msg = None
                    if chunks:
                        for idx, chunk in enumerate(chunks):
                            if idx == 0 and file_obj is not None:
                                sent_msg = await message.channel.send(chunk, file=file_obj)
                            else:
                                sent_msg = await message.channel.send(chunk)
                    elif file_obj is not None:
                        sent_msg = await message.channel.send(file=file_obj)

                    if thread_chunks:
                        target = message.channel if isinstance(message.channel, discord.Thread) else None
                        if target is None and sent_msg is not None and thread_title:
                            with contextlib.suppress(Exception):
                                target = await sent_msg.create_thread(name=thread_title[:95])
                        if target is not None:
                            for tchunk in thread_chunks:
                                for piece in split_discord_message(str(tchunk or "").strip()):
                                    await target.send(piece)

    client.run(token, log_handler=None)
    return 0


def _run_with_container_worker(cfg: dict[str, Any], token: str, engine: LoreEngine) -> int:
    """Spawn the Discord gateway worker inside LORE_DOCKER_CONTAINER over JSON-lines IPC."""
    container: str = cfg["docker_container"]
    python_bin: str = cfg["docker_python"]
    dedicated_channel_id: int | None = cfg["dedicated_channel_id"]
    allowed_bot_ids: frozenset[int] = cfg["allowed_bot_ids"]

    _cleanup_stale_container_workers(container, python_bin)

    forwarded_env = {
        "LORE_BOT_TOKEN": token,
        "LORE_BOT_WORKER": "1",
        "LORE_ALLOWED_BOT_IDS": ",".join(str(bid) for bid in sorted(allowed_bot_ids)),
        "LORE_CHANNEL_ID": str(dedicated_channel_id) if dedicated_channel_id is not None else "",
        "LORE_REQUEST_TIMEOUT_SECONDS": str(cfg["timeout_seconds"]),
        "PYTHONUNBUFFERED": "1",
    }
    env = os.environ.copy()
    env.update(forwarded_env)

    cmd = [_resolve_docker_bin(), "exec", "-i"]
    for key in forwarded_env:
        cmd.extend(["-e", key])
    cmd.extend(
        [
            container,
            python_bin,
            "-u",
            "-c",
            "import json, sys; exec(compile(json.loads(sys.stdin.readline()), '<lore_worker>', 'exec'))",
        ]
    )

    logger.info(
        "Starting Lore Discord worker in container '%s' (dedicated_channel=%s, allowed_bot_ids=%s)",
        container,
        dedicated_channel_id,
        sorted(allowed_bot_ids),
    )
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        env=env,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None

    stdin_lock = threading.Lock()
    stopping = threading.Event()

    def _send_to_worker(obj: dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        with stdin_lock:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.write(line)
                proc.stdin.flush()

    def _shutdown(sig: int | None = None, _frame: object = None) -> None:
        if stopping.is_set():
            return
        stopping.set()
        if sig is not None:
            logger.info("Received signal %s, shutting down Lore bot...", sig)
        with contextlib.suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            with contextlib.suppress(OSError):
                proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    proc.stdin.write(json.dumps(CONTAINER_WORKER_CODE) + "\n")
    proc.stdin.flush()

    def _handle_event(ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "ready":
            logger.info(
                "Lore bot ready: user=%s id=%s dedicated_channel=%s",
                ev.get("user"),
                ev.get("user_id"),
                ev.get("dedicated_channel_id"),
            )
            return
        if etype == "message":
            rid = ev["id"]

            def _send_progress(op_dict: dict[str, str], _rid: Any = rid) -> None:
                _send_to_worker({"id": _rid, "type": "progress", "op": op_dict["op"], "text": op_dict["text"]})

            progress_delivered = False
            final_extra: dict[str, Any] = {}
            try:
                res = engine.handle_query(
                    content=ev.get("content", ""),
                    author=ev.get("author", "User"),
                    author_id=int(ev.get("author_id", 0)),
                    channel_id=int(ev.get("channel_id", 0)),
                    mentioned=bool(ev.get("mentioned", False)),
                    replied_query=str(ev.get("replied_query") or ""),
                    thread_query=str(ev.get("thread_query") or ""),
                    on_progress=_send_progress,
                )
                reply = res["reply"]
                progress_delivered = bool(res.get("progress_delivered", False))
                if res.get("reply_chunks"):
                    final_extra["reply_chunks"] = res["reply_chunks"]
                if res.get("attachment"):
                    final_extra["attachment"] = res["attachment"]
                if res.get("thread_title"):
                    final_extra["thread_title"] = res["thread_title"]
                if res.get("thread_chunks"):
                    final_extra["thread_chunks"] = res["thread_chunks"]
                logger.info(
                    "Delivered req_id=%s mode=%s topic=%s erased=%s progress_delivered=%s reply=%s",
                    rid,
                    res.get("mode"),
                    res.get("topic") or "-",
                    res.get("slot_erased"),
                    progress_delivered,
                    reply[:60],
                )
            except Exception as exc:
                logger.error("Error handling req_id=%s: %s", rid, exc, exc_info=True)
                reply = ERROR_FALLBACK_REPLY
            frame_out: dict[str, Any] = {"id": rid, "type": "final", "reply": reply, "progress_delivered": progress_delivered}
            frame_out.update(final_extra)
            _send_to_worker(frame_out)

    try:
        for line in proc.stdout:
            if line.startswith(IPC_PREFIX):
                raw = line[len(IPC_PREFIX) :].strip()
                try:
                    ev = json.loads(raw)
                except Exception as exc:
                    logger.warning("Failed to parse worker IPC JSON: %s", exc)
                    continue
                threading.Thread(target=_handle_event, args=(ev,), daemon=True).start()
            else:
                sys.stdout.write(line)
                sys.stdout.flush()
    except KeyboardInterrupt:
        _shutdown(signal.SIGINT)
    finally:
        rc = proc.wait()
        logger.info("Lore worker exited with code %s", rc)
    return proc.returncode or 0


def run_host() -> int:
    cfg = load_config()
    try:
        token = _read_token(cfg["token_file"])
    except Exception as exc:
        logger.error("Failed to load credentials: %s", exc)
        return 1

    redactor = SecretRedactingFilter([token])
    root_logger = logging.getLogger()
    root_logger.addFilter(redactor)
    for handler in root_logger.handlers:
        handler.addFilter(redactor)

    _cleanup_stale_host_pid(cfg["pid_file"])
    _write_pidfile(cfg["pid_file"])

    engine = LoreEngine(cfg)

    if _has_discord_deps():
        return _run_direct(cfg, token, engine)

    container: str = cfg["docker_container"]
    if container:
        return _run_with_container_worker(cfg, token, engine)

    logger.error(
        "discord.py and aiohttp are not installed. Install them with "
        "'pip install -r plugins/discord/requirements.txt' or set LORE_DOCKER_CONTAINER."
    )
    return 1


if __name__ == "__main__":
    sys.exit(run_host())
