#!/usr/bin/env python3
"""
Sara Discord chat bridge for i-cag.

Connects a Discord bot to an OpenAI-compatible i-cag gateway endpoint.
All deployment-specific values (tokens, channel IDs, peer bot IDs, gateway URL,
API key file, timeouts, and optional container delegation) are configured via
environment variables.

When discord.py/aiohttp are not installed locally, the script can optionally
re-exec inside a configured Docker container (SARA_DOCKER_CONTAINER) while
passing credentials via environment variables only (never CLI args or logs).
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Literal
from urllib.parse import quote

DEFAULT_API_URL = "http://localhost:8090/v1/chat/completions"
DEFAULT_MODEL_NAME = "gemma-4-e4b-cag-bot"
DEFAULT_MAX_TOKENS = 200
DEFAULT_HISTORY_TURNS = 6
DEFAULT_HISTORY_MAX_CHARS = 2400
DEFAULT_HISTORY_MAX_TOKENS = 1500
DEFAULT_REQUEST_TIMEOUT_SECONDS = 180
DEFAULT_LORE_RECORD_MAX_CHARS = 300
DEFAULT_CONTEXT_RETRY_MAX_ATTEMPTS = 4
DEFAULT_MESSAGE_OVERHEAD_TOKENS = 4
DEFAULT_TOKEN_FILE = "~/.secrets/sara-bot/token.txt"  # noqa: S105
DEFAULT_API_KEY_FILE = "~/.secrets/i-cag/api-key.txt"
DEFAULT_DOCKER_PYTHON = "python3"

CONTEXT_OVERFLOW_MARKERS = (
    "400 bad request",
    "exceeds the available context",
    "context size",
    "context length",
    "context_length_exceeded",
    "maximum context",
)

TIMEOUT_FALLBACK_MSG = "ごめんね、応答がタイムアウトしちゃった。少し待ってからもう一度話しかけてみてね。"
ERROR_FALLBACK_MSG = "ごめんね、うまくお返事できなかった。少し待ってから試してみてね。"

SaraAction = Literal["ignore", "record_lore", "reply"]

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sara_bot")


def parse_id_tuple(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated string of Discord snowflake IDs into a tuple of ints."""
    ids: list[int] = []
    for part in (raw or "").split(","):
        token = part.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid Discord ID {token!r}; expected integer") from exc
        if value not in ids:
            ids.append(value)
    return tuple(ids)


def parse_optional_int(raw: str, name: str = "value") -> int | None:
    """Parse an optional integer environment variable."""
    token = (raw or "").strip()
    if not token:
        return None
    try:
        return int(token)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {token!r}") from exc


def parse_positive_int(raw: str, default: int, name: str = "value") -> int:
    """Parse an optional positive integer environment variable with a default."""
    token = (raw or "").strip()
    if not token:
        return default
    try:
        val = int(token)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {token!r}") from exc
    if val <= 0:
        raise ValueError(f"{name} must be > 0, got {val}")
    return val


def parse_bool_env(raw: str | None, default: bool = True) -> bool:
    """Parse a boolean environment variable ('1'/'true'/'yes'/'on' vs '0'/'false'/'no'/'off')."""
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def strip_bot_mention(content: str, bot_id: int) -> str:
    """Remove direct mentions (<@id> or <@!id>) for bot_id and collapse whitespace."""
    cleaned = re.sub(rf"<@!?{bot_id}>", "", content)
    return re.sub(r"\s+", " ", cleaned).strip()


def message_mentions_id(content: str, mention_ids: set[int] | frozenset[int], target_id: int | None) -> bool:
    """Return True if target_id is in mention_ids or appears as a raw mention in content."""
    if target_id is None:
        return False
    return target_id in mention_ids or f"<@{target_id}>" in content or f"<@!{target_id}>" in content


def decide_sara_action(
    *,
    channel_id: int,
    allowed_channel_ids: tuple[int, ...] | set[int] | frozenset[int],
    author_id: int,
    author_is_bot: bool,
    bot_id: int,
    mention_ids: set[int] | frozenset[int],
    content: str,
    mention_only: bool = True,
    lore_bot_id: int | None = None,
    allowed_bot_ids: tuple[int, ...] | set[int] | frozenset[int] = (),
    is_thread: bool = False,
    parent_channel_id: int | None = None,
    thread_support: bool = False,
    replied_to_sara: bool = False,
) -> SaraAction:
    """
    Pure routing decision for an incoming Discord message.

    Returns:
      - "ignore": do nothing
      - "record_lore": append message to channel history as Lore context without replying
      - "reply": send message to the i-cag gateway and reply
    """
    in_allowed_channel = channel_id in allowed_channel_ids
    in_allowed_thread = bool(thread_support and is_thread and parent_channel_id is not None and parent_channel_id in allowed_channel_ids)
    if not in_allowed_channel and not in_allowed_thread:
        return "ignore"

    if author_id == bot_id:
        return "ignore"

    if lore_bot_id is not None and author_id == lore_bot_id:
        return "record_lore"

    if author_is_bot and author_id not in allowed_bot_ids:
        return "ignore"

    mentioned_sara = message_mentions_id(content, mention_ids, bot_id)
    mentioned_lore = message_mentions_id(content, mention_ids, lore_bot_id)

    # A reply to Sara counts as a mention-equivalent trigger. Callers only set
    # replied_to_sara when the corresponding opt-in is enabled.
    triggered = mentioned_sara or replied_to_sara

    # Stay silent when a message targets Lore unless Sara is also addressed.
    if mentioned_lore and not triggered:
        return "ignore"

    # Inside a supported thread Sara only speaks when addressed, even when
    # the parent channel would otherwise be always-on.
    if thread_support and is_thread and not triggered:
        return "ignore"

    if mention_only and not triggered:
        return "ignore"

    return "reply"


def estimate_tokens(text: str) -> int:
    """Conservatively estimate token count for mixed ASCII and CJK/emoji text."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return math.ceil(ascii_chars / 3.5 + non_ascii_chars * 1.1)


def trim_history_to_budget(
    history: deque[dict[str, str]] | list[dict[str, str]],
    *,
    max_chars: int = DEFAULT_HISTORY_MAX_CHARS,
    max_tokens: int = DEFAULT_HISTORY_MAX_TOKENS,
    current_content: str = "",
) -> list[dict[str, str]]:
    """
    Keep the newest history entries that fit within total char and estimated token budgets.

    Always drops oldest messages first so recent conversation continuity is preserved.
    """
    if max_chars <= 0 or max_tokens <= 0:
        return []
    current_tokens = estimate_tokens(current_content) + DEFAULT_MESSAGE_OVERHEAD_TOKENS
    used_chars = 0
    used_tokens = current_tokens
    kept_rev: list[dict[str, str]] = []
    for entry in reversed(list(history)):
        content = str(entry.get("content", ""))
        entry_chars = len(content)
        entry_tokens = estimate_tokens(content) + DEFAULT_MESSAGE_OVERHEAD_TOKENS
        if used_chars + entry_chars > max_chars or used_tokens + entry_tokens > max_tokens:
            break
        kept_rev.append(dict(entry))
        used_chars += entry_chars
        used_tokens += entry_tokens
    kept_rev.reverse()
    return kept_rev


def next_trimmed_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop the oldest messages from history, keeping the newest half (or empty when len <= 1)."""
    if len(history) <= 1:
        return []
    keep = len(history) // 2
    return [dict(entry) for entry in history[-keep:]]


def is_context_overflow_error(status: int, body: str) -> bool:
    """Return True for HTTP 400 or gateway-wrapped 502 upstream 400/context-overflow errors."""
    if status == 400:
        return True
    if status == 502:
        lowered = (body or "").lower()
        return any(marker in lowered for marker in CONTEXT_OVERFLOW_MARKERS)
    return False


async def post_with_context_retry(
    send_once: Callable[[list[dict[str, str]]], Awaitable[tuple[int, str, str | None]]],
    history: deque[dict[str, str]] | list[dict[str, str]],
    current_content: str,
    *,
    max_chars: int = DEFAULT_HISTORY_MAX_CHARS,
    max_tokens: int = DEFAULT_HISTORY_MAX_TOKENS,
    max_retries: int = DEFAULT_CONTEXT_RETRY_MAX_ATTEMPTS,
) -> tuple[str, bool, list[dict[str, str]]]:
    """
    Send chat payload with budget-trimmed history and retry with progressively shorter history
    on upstream 400 / context overflow errors.

    `send_once(messages)` returns `(status_code, body_or_error_text, reply_text_or_none)`.
    Returns `(reply_text, is_error, history_used)`.
    """
    active_history = trim_history_to_budget(
        history,
        max_chars=max_chars,
        max_tokens=max_tokens,
        current_content=current_content,
    )
    attempts = 0
    while True:
        messages = [*active_history, {"role": "user", "content": current_content}]
        status, body, reply_text = await send_once(messages)
        if status == 200 and reply_text is not None:
            return reply_text, False, active_history
        if is_context_overflow_error(status, body) and active_history and attempts < max_retries:
            trimmed = next_trimmed_history(active_history)
            logger.warning(
                "Context overflow (HTTP %s); retrying with trimmed history %s -> %s msgs (attempt %s/%s)",
                status,
                len(active_history),
                len(trimmed),
                attempts + 1,
                max_retries,
            )
            active_history = trimmed
            attempts += 1
            continue
        if status == 200:
            return ERROR_FALLBACK_MSG, True, active_history
        return f"[i-cag error: HTTP {status}]", True, active_history


def build_messages_payload(
    history: deque[dict[str, str]] | list[dict[str, str]],
    current_content: str,
    *,
    max_chars: int = DEFAULT_HISTORY_MAX_CHARS,
    max_tokens: int = DEFAULT_HISTORY_MAX_TOKENS,
) -> list[dict[str, str]]:
    """
    Build the chat completions messages payload:
    - Prior user messages (including Lore context) prefixed with "{author_name}: {text}"
    - Prior assistant messages (Sara) unprefixed
    - Oldest history entries dropped when exceeding char/token budgets
    - Current message unprefixed raw text (preserves gateway fact extraction)
    - No system message (gateway manages persona/memory state)
    """
    messages = trim_history_to_budget(
        history,
        max_chars=max_chars,
        max_tokens=max_tokens,
        current_content=current_content,
    )
    messages.append({"role": "user", "content": current_content})
    return messages


def split_discord_message(text: str, limit: int = 1900) -> list[str]:
    """Split a reply into chunks safe for Discord's 2000-character message limit."""
    if not text:
        return []
    if limit <= 0:
        raise ValueError(f"limit must be > 0, got {limit}")
    return [text[i : i + limit] for i in range(0, len(text), limit)]


async def resolve_referenced_message(message: object) -> object | None:
    """Resolve a message's reply reference, fetching it when not cached.

    Returns None when there is no reference, it points at another channel,
    or it cannot be fetched (for example it was deleted).
    """
    reference = getattr(message, "reference", None)
    if reference is None:
        return None
    resolved = getattr(reference, "resolved", None)
    if resolved is not None and hasattr(resolved, "author"):
        return resolved
    referenced_id = getattr(reference, "message_id", None)
    if not referenced_id:
        return None
    referenced_channel_id = getattr(reference, "channel_id", None)
    channel = getattr(message, "channel", None)
    channel_id = getattr(channel, "id", None)
    if referenced_channel_id is not None and channel_id is not None and referenced_channel_id != channel_id:
        return None
    fetch_message = getattr(channel, "fetch_message", None)
    if fetch_message is None:
        return None
    try:
        return await fetch_message(referenced_id)
    except Exception as exc:  # noqa: BLE001 - a missing reference is not fatal
        logger.warning("Failed to resolve referenced message %s in ch=%s: %s", referenced_id, channel_id, exc)
        return None


async def send_reply_chunks(message: object, text: str, *, use_reply: bool) -> None:
    """Send a possibly long reply, splitting at Discord's message limit.

    When use_reply is set the first chunk is sent as a reply to the trigger
    message (without pinging its author); remaining chunks are plain sends.
    If the reply send fails, that chunk falls back to a plain channel send.
    """
    channel = getattr(message, "channel", None)
    for index, chunk in enumerate(split_discord_message(text)):
        if use_reply and index == 0:
            try:
                await message.reply(chunk, mention_author=False)  # type: ignore[attr-defined]
                continue
            except Exception as exc:  # noqa: BLE001 - fall back to a plain send
                logger.warning("Reply send failed, falling back to channel send: %s", exc)
        await channel.send(chunk)  # type: ignore[union-attr]


def cap_lore_record(text: str, max_chars: int = DEFAULT_LORE_RECORD_MAX_CHARS) -> str:
    """Trim a recorded Lore message so it cannot overflow Sara's context window."""
    cleaned = (text or "").strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    if max_chars == 1:
        return "…"
    return cleaned[: max_chars - 1].rstrip() + "…"


def load_config(env: dict[str, str] | os._Environ[str] | None = None) -> dict[str, object]:
    """Load runtime configuration from environment variables."""
    source = os.environ if env is None else env
    default_pid = os.path.join(
        os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".",
        "sara_bot.pid",
    )
    token_file = os.path.expanduser(source.get("SARA_BOT_TOKEN_FILE", DEFAULT_TOKEN_FILE).strip() or DEFAULT_TOKEN_FILE)
    api_key_file = os.path.expanduser(source.get("ICAG_API_KEY_FILE", DEFAULT_API_KEY_FILE).strip() or DEFAULT_API_KEY_FILE)
    return {
        "channel_ids": parse_id_tuple(source.get("SARA_CHANNEL_IDS", "")),
        "allowed_bot_ids": parse_id_tuple(source.get("SARA_ALLOWED_BOT_IDS", "")),
        "lore_bot_id": parse_optional_int(source.get("SARA_LORE_BOT_ID", ""), "SARA_LORE_BOT_ID"),
        "expected_client_id": parse_optional_int(source.get("SARA_EXPECTED_CLIENT_ID", ""), "SARA_EXPECTED_CLIENT_ID"),
        "api_url": (source.get("ICAG_API_URL", DEFAULT_API_URL).strip() or DEFAULT_API_URL),
        "model_name": (source.get("ICAG_MODEL", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME),
        "max_tokens": parse_positive_int(source.get("SARA_MAX_TOKENS", ""), DEFAULT_MAX_TOKENS, "SARA_MAX_TOKENS"),
        "history_turns": parse_positive_int(source.get("SARA_HISTORY_TURNS", ""), DEFAULT_HISTORY_TURNS, "SARA_HISTORY_TURNS"),
        "history_max_chars": parse_positive_int(
            source.get("SARA_HISTORY_MAX_CHARS", ""),
            DEFAULT_HISTORY_MAX_CHARS,
            "SARA_HISTORY_MAX_CHARS",
        ),
        "history_max_tokens": parse_positive_int(
            source.get("SARA_HISTORY_MAX_TOKENS", ""),
            DEFAULT_HISTORY_MAX_TOKENS,
            "SARA_HISTORY_MAX_TOKENS",
        ),
        "lore_record_max_chars": parse_positive_int(
            source.get("SARA_LORE_RECORD_MAX_CHARS", ""),
            DEFAULT_LORE_RECORD_MAX_CHARS,
            "SARA_LORE_RECORD_MAX_CHARS",
        ),
        "timeout_seconds": parse_positive_int(
            source.get("SARA_REQUEST_TIMEOUT_SECONDS", ""),
            DEFAULT_REQUEST_TIMEOUT_SECONDS,
            "SARA_REQUEST_TIMEOUT_SECONDS",
        ),
        "mention_only": parse_bool_env(source.get("SARA_MENTION_ONLY"), default=True),
        "thread_support": parse_bool_env(source.get("SARA_THREAD_SUPPORT"), default=False),
        "reply_trigger": parse_bool_env(source.get("SARA_REPLY_TRIGGER"), default=False),
        "pid_file": source.get("SARA_PID_FILE", default_pid).strip() or default_pid,
        "token_file": token_file,
        "api_key_file": api_key_file,
        "docker_container": source.get("SARA_DOCKER_CONTAINER", "").strip(),
        "docker_python": source.get("SARA_DOCKER_PYTHON", DEFAULT_DOCKER_PYTHON).strip() or DEFAULT_DOCKER_PYTHON,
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


def _read_secret_file(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        val = fh.read().strip()
    if not val:
        raise ValueError(f"Secret file is empty: {path}")
    return val


def load_discord_token(token_file: str) -> str:
    env_tok = os.environ.get("SARA_BOT_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if os.path.exists(token_file):
        return _read_secret_file(token_file)
    raise FileNotFoundError(f"Sara bot token not found at {token_file} or SARA_BOT_TOKEN environment variable")


def load_api_key(api_key_file: str) -> str | None:
    env_key = os.environ.get("ICAG_API_KEY", "").strip()
    if env_key:
        return env_key
    if os.path.exists(api_key_file):
        return _read_secret_file(api_key_file)
    return None


def _resolve_docker_bin() -> str:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise FileNotFoundError("docker executable not found in PATH")
    return docker_bin


def _has_discord_deps() -> bool:
    try:
        import aiohttp  # noqa: F401
        import discord  # noqa: F401

        return True
    except ImportError:
        return False


def _pid_is_sara_host(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            cmdline = fh.read().decode("utf-8", "replace")
    except OSError:
        return False
    return "sara_bot.py" in cmdline


def _cleanup_stale_host_pid(pid_file: str) -> None:
    my_pid = os.getpid()
    if not os.path.exists(pid_file):
        return
    try:
        with open(pid_file, encoding="utf-8") as fh:
            old_pid = int(fh.read().strip())
    except Exception:
        try:
            os.unlink(pid_file)
        except OSError:
            pass
        return
    if old_pid <= 0 or old_pid == my_pid or not _pid_is_sara_host(old_pid):
        return
    logger.info("Terminating stale sara_bot host pid=%s", old_pid)
    try:
        os.kill(old_pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(25):
        if not _pid_is_sara_host(old_pid):
            return
        time.sleep(0.2)
    try:
        os.kill(old_pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _cleanup_stale_container_workers(container: str, python_bin: str) -> int:
    """Terminate only container python processes tagged for Sara (never Lore)."""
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
    is_sara = entries.get(b"SARA_BOT_WORKER") == b"1" or b"SARA_BOT_TOKEN" in entries
    is_lore = entries.get(b"LORE_BOT_WORKER") == b"1" or b"LORE_BOT_TOKEN" in entries
    if is_sara and not is_lore:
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
        logger.warning("Failed to inspect stale container Sara workers: %s", proc.stderr.strip())
        return 0
    try:
        killed = int(proc.stdout.strip().splitlines()[-1])
    except Exception:
        killed = 0
    if killed:
        logger.info("Cleaned up %s stale Sara worker(s) in container '%s'", killed, container)
    return killed


def _write_pidfile(pid_file: str) -> None:
    parent = os.path.dirname(os.path.abspath(pid_file))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(pid_file, "w", encoding="utf-8") as fh:
        fh.write(f"{os.getpid()}\n")

    def _remove() -> None:
        with contextlib.suppress(OSError):
            if os.path.exists(pid_file):
                with open(pid_file, encoding="utf-8") as fh:
                    if fh.read().strip() == str(os.getpid()):
                        os.unlink(pid_file)

    atexit.register(_remove)


def _exec_in_container(cfg: dict[str, object]) -> int:
    """Delegate execution to a configured container that has discord.py and aiohttp."""
    container = str(cfg["docker_container"])
    python_bin = str(cfg["docker_python"])
    token_file = str(cfg["token_file"])
    api_key_file = str(cfg["api_key_file"])
    pid_file = str(cfg["pid_file"])

    logger.info(
        "discord.py/aiohttp not found in host python (%s); delegating to container '%s'",
        sys.executable,
        container,
    )
    token = load_discord_token(token_file)
    api_key = load_api_key(api_key_file)

    _cleanup_stale_host_pid(pid_file)
    _cleanup_stale_container_workers(container, python_bin)
    _write_pidfile(pid_file)

    with open(os.path.abspath(__file__), encoding="utf-8") as fh:
        script_src = fh.read()

    forwarded_env = {
        "SARA_BOT_TOKEN": token,
        "SARA_BOT_WORKER": "1",
        "SARA_CHANNEL_IDS": ",".join(str(cid) for cid in cfg["channel_ids"]),  # type: ignore[union-attr]
        "SARA_ALLOWED_BOT_IDS": ",".join(str(bid) for bid in cfg["allowed_bot_ids"]),  # type: ignore[union-attr]
        "SARA_LORE_BOT_ID": "" if cfg["lore_bot_id"] is None else str(cfg["lore_bot_id"]),
        "SARA_EXPECTED_CLIENT_ID": "" if cfg["expected_client_id"] is None else str(cfg["expected_client_id"]),
        "ICAG_API_URL": str(cfg["api_url"]),
        "ICAG_MODEL": str(cfg["model_name"]),
        "SARA_MAX_TOKENS": str(cfg["max_tokens"]),
        "SARA_HISTORY_TURNS": str(cfg["history_turns"]),
        "SARA_HISTORY_MAX_CHARS": str(cfg["history_max_chars"]),
        "SARA_HISTORY_MAX_TOKENS": str(cfg["history_max_tokens"]),
        "SARA_LORE_RECORD_MAX_CHARS": str(cfg["lore_record_max_chars"]),
        "SARA_REQUEST_TIMEOUT_SECONDS": str(cfg["timeout_seconds"]),
        "SARA_MENTION_ONLY": "1" if cfg["mention_only"] else "0",
        "SARA_THREAD_SUPPORT": "1" if cfg.get("thread_support") else "0",
        "SARA_REPLY_TRIGGER": "1" if cfg.get("reply_trigger") else "0",
        "PYTHONUNBUFFERED": "1",
    }
    if api_key:
        forwarded_env["ICAG_API_KEY"] = api_key

    env = os.environ.copy()
    env.update(forwarded_env)

    cmd = [_resolve_docker_bin(), "exec", "-i"]
    for key in forwarded_env:
        cmd.extend(["-e", key])
    cmd.extend([container, python_bin, "-"])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env)  # noqa: S603

    def _forward_signal(sig: int, _frame: object) -> None:
        with contextlib.suppress(OSError):
            proc.send_signal(sig)

    signal.signal(signal.SIGINT, _forward_signal)
    signal.signal(signal.SIGTERM, _forward_signal)

    try:
        assert proc.stdin is not None
        proc.stdin.write(script_src.encode("utf-8"))
        proc.stdin.close()
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return proc.wait()


def run_bot(cfg: dict[str, object]) -> None:
    import aiohttp
    import discord

    channel_ids: tuple[int, ...] = cfg["channel_ids"]  # type: ignore[assignment]
    allowed_bot_ids: tuple[int, ...] = cfg["allowed_bot_ids"]  # type: ignore[assignment]
    lore_bot_id: int | None = cfg["lore_bot_id"]  # type: ignore[assignment]
    expected_client_id: int | None = cfg["expected_client_id"]  # type: ignore[assignment]
    api_url: str = str(cfg["api_url"])
    model_name: str = str(cfg["model_name"])
    max_tokens: int = int(cfg["max_tokens"])  # type: ignore[arg-type]
    history_turns: int = int(cfg["history_turns"])  # type: ignore[arg-type]
    history_max_chars: int = int(cfg["history_max_chars"])  # type: ignore[arg-type]
    history_max_tokens: int = int(cfg["history_max_tokens"])  # type: ignore[arg-type]
    lore_record_max_chars: int = int(cfg["lore_record_max_chars"])  # type: ignore[arg-type]
    timeout_seconds: int = int(cfg["timeout_seconds"])  # type: ignore[arg-type]
    mention_only: bool = bool(cfg["mention_only"])
    thread_support: bool = bool(cfg.get("thread_support", False))
    reply_trigger: bool = bool(cfg.get("reply_trigger", False))
    pid_file: str = str(cfg["pid_file"])

    if not channel_ids:
        logger.error("SARA_CHANNEL_IDS must contain at least one Discord channel ID")
        sys.exit(1)

    try:
        token = load_discord_token(str(cfg["token_file"]))
        api_key = load_api_key(str(cfg["api_key_file"]))
    except Exception as exc:
        logger.error("Failed to load credentials: %s", exc)
        sys.exit(1)

    if os.environ.get("SARA_BOT_WORKER") != "1":
        _cleanup_stale_host_pid(pid_file)
        _write_pidfile(pid_file)

    redactor = SecretRedactingFilter([s for s in (token, api_key) if s])
    root_logger = logging.getLogger()
    root_logger.addFilter(redactor)
    for handler in root_logger.handlers:
        handler.addFilter(redactor)

    channel_histories: dict[int, deque[dict[str, str]]] = {cid: deque(maxlen=history_turns * 2) for cid in channel_ids}
    channel_lock = asyncio.Lock()
    http_session_holder: dict[str, aiohttp.ClientSession] = {}

    intents = discord.Intents.default()
    intents.message_content = True
    intents.messages = True
    intents.guilds = True

    client = discord.Client(intents=intents)

    async def query_icag(
        session: aiohttp.ClientSession,
        channel_id: int,
        user_id: int,
        history: deque[dict[str, str]] | list[dict[str, str]],
        current_content: str,
        speaker_name: str | None = None,
    ) -> tuple[str, bool, list[dict[str, str]]]:
        """Return (reply_text, is_error, history_used)."""
        headers = {
            "Content-Type": "application/json",
            "X-Channel-Id": f"discord-{channel_id}",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if speaker_name:
            headers["X-Speaker-Name"] = quote(speaker_name, safe="")
        timeout = aiohttp.ClientTimeout(total=timeout_seconds)

        async def _send_once(messages: list[dict[str, str]]) -> tuple[int, str, str | None]:
            payload = {
                "model": model_name,
                "user": f"discord-{user_id}",
                "max_tokens": max_tokens,
                "messages": messages,
            }
            async with session.post(api_url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status != 200:
                    err_text = await resp.text()
                    logger.error("i-cag API error %s: %s", resp.status, err_text[:300])
                    return resp.status, err_text, None
                data = await resp.json()
                choices = data.get("choices", [])
                if choices and "message" in choices[0]:
                    return 200, "", choices[0]["message"].get("content", "").strip()
                logger.warning("Unexpected i-cag response format: %s", str(data)[:300])
                return 200, "", None

        try:
            return await post_with_context_retry(
                _send_once,
                history,
                current_content,
                max_chars=history_max_chars,
                max_tokens=history_max_tokens,
            )
        except (TimeoutError, aiohttp.ServerTimeoutError):
            logger.warning(
                "i-cag request timed out after %ss for user %s",
                timeout_seconds,
                user_id,
            )
            return TIMEOUT_FALLBACK_MSG, True, list(history)
        except Exception as exc:
            logger.error("i-cag request failed: %s", exc, exc_info=True)
            return ERROR_FALLBACK_MSG, True, list(history)

    @client.event
    async def on_ready() -> None:
        assert client.user is not None
        if expected_client_id is not None and client.user.id != expected_client_id:
            logger.warning(
                "Logged in as unexpected client ID %s (expected %s)",
                client.user.id,
                expected_client_id,
            )
        else:
            logger.info("Sara bot logged in as %s (ID: %s)", client.user, client.user.id)
        logger.info(
            "Listening in channels=%s | history_turns=%s | timeout=%ss | mention_only=%s | thread_support=%s | reply_trigger=%s | allowed_bot_ids=%s | lore_bot_id=%s",
            list(channel_ids),
            history_turns,
            timeout_seconds,
            mention_only,
            thread_support,
            reply_trigger,
            list(allowed_bot_ids),
            lore_bot_id,
        )
        if "session" not in http_session_holder or http_session_holder["session"].closed:
            http_session_holder["session"] = aiohttp.ClientSession()

    @client.event
    async def on_close() -> None:
        sess = http_session_holder.get("session")
        if sess and not sess.closed:
            await sess.close()

    @client.event
    async def on_thread_create(thread: discord.Thread) -> None:
        if not thread_support:
            return
        parent_id = getattr(thread, "parent_id", None)
        if parent_id not in channel_ids:
            return
        try:
            await thread.join()
            logger.info("Joined thread %s under allowed channel %s", thread.id, parent_id)
        except Exception as exc:  # noqa: BLE001 - joining is best-effort
            logger.warning("Failed to join thread %s: %s", getattr(thread, "id", None), exc)

    @client.event
    async def on_message(message: discord.Message) -> None:
        if client.user is None:
            return

        is_thread = isinstance(message.channel, discord.Thread)
        parent_channel_id = getattr(message.channel, "parent_id", None) if is_thread else None
        in_scope = message.channel.id in channel_ids or (thread_support and is_thread and parent_channel_id in channel_ids)
        # Replies to Sara trigger her in normal channels only when opted in;
        # inside a supported thread a reply always counts as addressing her.
        replied_to_sara = False
        if (
            in_scope
            and (reply_trigger or (thread_support and is_thread))
            and message.author.id != client.user.id
            and message.author.id != lore_bot_id
            and (not message.author.bot or message.author.id in allowed_bot_ids)
            and getattr(message, "reference", None) is not None
        ):
            referenced = await resolve_referenced_message(message)
            replied_to_sara = getattr(getattr(referenced, "author", None), "id", None) == client.user.id

        mention_ids = {u.id for u in message.mentions}
        action = decide_sara_action(
            channel_id=message.channel.id,
            allowed_channel_ids=channel_ids,
            author_id=message.author.id,
            author_is_bot=bool(message.author.bot),
            bot_id=client.user.id,
            mention_ids=mention_ids,
            content=message.content,
            mention_only=mention_only,
            lore_bot_id=lore_bot_id,
            allowed_bot_ids=allowed_bot_ids,
            is_thread=is_thread,
            parent_channel_id=parent_channel_id,
            thread_support=thread_support,
            replied_to_sara=replied_to_sara,
        )

        if action == "ignore":
            return

        if action == "record_lore":
            lore_raw = message.clean_content if hasattr(message, "clean_content") else message.content
            lore_text = cap_lore_record(lore_raw or "", lore_record_max_chars)
            if lore_text:
                lore_history = channel_histories.setdefault(message.channel.id, deque(maxlen=history_turns * 2))
                lore_history.append({"role": "user", "content": f"Lore: {lore_text}"})
                logger.info(
                    "Recorded Lore message in history ch=%s [history_msgs=%s, chars=%s]: %s",
                    message.channel.id,
                    len(lore_history),
                    len(lore_text),
                    lore_text[:40],
                )
            return

        mentioned_sara = message_mentions_id(message.content, mention_ids, client.user.id)
        raw_content = message.clean_content if hasattr(message, "clean_content") else message.content
        content = strip_bot_mention(message.content, client.user.id) if mentioned_sara else raw_content.strip()
        if mentioned_sara and not content:
            content = raw_content.replace(f"@{client.user.display_name}", "").strip()
        if not content:
            return

        author_name = (getattr(message.author, "display_name", None) or getattr(message.author, "name", None) or "User").strip()

        session = http_session_holder.get("session")
        if session is None or session.closed:
            session = aiohttp.ClientSession()
            http_session_holder["session"] = session

        channel_history = channel_histories.setdefault(message.channel.id, deque(maxlen=history_turns * 2))
        async with message.channel.typing():
            if channel_lock.locked():
                logger.info(
                    "Queued message from %s (%s) in ch=%s waiting for previous turn",
                    author_name,
                    message.author.id,
                    message.channel.id,
                )
            async with channel_lock:
                trimmed_preview = trim_history_to_budget(
                    channel_history,
                    max_chars=history_max_chars,
                    max_tokens=history_max_tokens,
                    current_content=content,
                )
                logger.info(
                    "Relaying message from %s (%s) ch=%s [history_msgs=%s, trimmed_msgs=%s, total_msgs=%s, mentioned=%s]: %s",
                    author_name,
                    message.author.id,
                    message.channel.id,
                    len(channel_history),
                    len(trimmed_preview),
                    len(trimmed_preview) + 1,
                    mentioned_sara,
                    content[:40],
                )
                reply_text, is_error, history_used = await query_icag(
                    session,
                    message.channel.id,
                    message.author.id,
                    channel_history,
                    content,
                    speaker_name=author_name,
                )
                if len(history_used) < len(channel_history):
                    channel_history.clear()
                    channel_history.extend(history_used)
                if not reply_text:
                    return
                try:
                    use_reply = replied_to_sara or (thread_support and is_thread)
                    await send_reply_chunks(message, reply_text, use_reply=use_reply)
                    if not is_error:
                        channel_history.append({"role": "user", "content": f"{author_name}: {content}"})
                        channel_history.append({"role": "assistant", "content": reply_text})
                        logger.info(
                            "Delivered reply to %s (%s) ch=%s [new_history_msgs=%s]: %s",
                            author_name,
                            message.author.id,
                            message.channel.id,
                            len(channel_history),
                            reply_text[:40],
                        )
                    else:
                        logger.warning(
                            "Delivered fallback/error reply to %s (%s) ch=%s (not saved to history)",
                            author_name,
                            message.author.id,
                            message.channel.id,
                        )
                except Exception as exc:
                    logger.error("Failed to send Discord reply: %s", exc, exc_info=True)

    client.run(token, log_handler=None)


def main() -> None:
    cfg = load_config()
    if not _has_discord_deps():
        container = str(cfg["docker_container"])
        if container:
            sys.exit(_exec_in_container(cfg))
        logger.error(
            "discord.py and aiohttp are not installed. Install them with "
            "'pip install -r plugins/discord/requirements.txt' or set SARA_DOCKER_CONTAINER."
        )
        sys.exit(1)
    run_bot(cfg)


if __name__ == "__main__":
    main()
