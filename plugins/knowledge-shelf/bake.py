"""Persona + contract + excerpt KV snapshot baker for llama.cpp slots.

Assembles the deterministic system prompt prefix:

    <persona_text>

    <shared_contract>

    【所蔵資料（<topic>）】
    <excerpt_text>

and optionally compiles it into a ``llama.cpp`` slot snapshot via HTTP
(``/v1/chat/completions`` + ``/slots/<slot>?action=save``). All endpoints and
directories are configured via environment variables with no hardcoded secrets
or personal identifiers.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import pathlib
import re
import time
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_LLAMA_URL = os.environ.get("SHELF_LLAMA_URL", "http://127.0.0.1:8086").rstrip("/")
DEFAULT_SNAPSHOT_DIR = pathlib.Path(os.environ.get("SHELF_SNAPSHOT_DIR", "/snapshots"))
DEFAULT_CHAT_SLOT = int(os.environ.get("SHELF_CHAT_SLOT", "0"))
DEFAULT_SNAPSHOT_MAX_BYTES = int(os.environ.get("SHELF_SNAPSHOT_MAX_BYTES", str(25 * 1024 * 1024)))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def sanitize_topic_token(topic: str) -> str:
    """Sanitize a topic identifier for safe inclusion in a snapshot filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", topic).strip("._-")
    return cleaned or "topic"


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported URL scheme or host: {url!r}")
    return url


def build_knowledge_block(topic: str, excerpt_text: str) -> str:
    """Wrap a topic excerpt in the canonical shelf header block."""
    return f"【所蔵資料（{topic}）】\n{excerpt_text.strip()}"


def build_system_prompt(
    persona_text: str,
    contract_text: str,
    topic: str,
    excerpt_text: str,
) -> str:
    """Assemble ``persona + contract + knowledge excerpt`` for snapshot baking."""
    parts = [persona_text.strip()]
    if contract_text.strip():
        parts.append(contract_text.strip())
    parts.append(build_knowledge_block(topic, excerpt_text))
    return "\n\n".join(parts)


def snapshot_filename(topic: str) -> str:
    """Return the canonical snapshot filename for a shelf topic."""
    return f"shelf_{sanitize_topic_token(topic)}.bin"


def _post_json(
    base_url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: int = 300,
) -> tuple[dict[str, Any], float]:
    url = _validate_http_url(base_url.rstrip("/") + path)
    body = json.dumps(payload if payload is not None else {}).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        raw = resp.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        return (json.loads(raw) if raw.strip() else {}), dt


def _get_json(base_url: str, path: str, *, timeout: int = 30) -> dict[str, Any]:
    url = _validate_http_url(base_url.rstrip("/") + path)
    req = urllib.request.Request(url, method="GET")  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def tokenize_count(base_url: str, text: str, *, timeout: int = 30) -> int:
    res, _ = _post_json(
        base_url,
        "/tokenize",
        {"content": text, "add_special": False, "parse_special": True},
        timeout=timeout,
    )
    return len(res.get("tokens", []))


def slot_action(
    base_url: str,
    slot: int,
    action: str,
    filename: str | None = None,
    *,
    timeout: int = 180,
) -> tuple[dict[str, Any], float]:
    payload = {"filename": filename} if filename else {}
    return _post_json(base_url, f"/slots/{slot}?action={action}", payload, timeout=timeout)


def compile_prefix(
    base_url: str,
    slot: int,
    system_prompt: str,
    *,
    max_tokens: int = 1,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: int = 300,
) -> dict[str, Any]:
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "ok"},
        ],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
        "id_slot": slot,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    res, dt = _post_json(base_url, "/v1/chat/completions", payload, timeout=timeout)
    timings = res.get("timings", {})
    return {
        "wall_s": round(dt, 4),
        "prompt_n": timings.get("prompt_n", 0),
        "cache_n": timings.get("cache_n", 0),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2),
    }


def bake_topics(
    persona_text: str,
    contract_text: str,
    items: list[dict[str, Any]],
    *,
    llama_url: str = DEFAULT_LLAMA_URL,
    snapshot_dir: pathlib.Path = DEFAULT_SNAPSHOT_DIR,
    slot: int = DEFAULT_CHAT_SLOT,
    max_snapshot_bytes: int = DEFAULT_SNAPSHOT_MAX_BYTES,
) -> dict[str, Any]:
    """Bake a batch of ``{topic, excerpt_text[, snapshot_name]}`` items into KV snapshots.

    Always erases ``slot`` in a ``finally`` block so no prompt state leaks into
    subsequent turns.
    """
    props = _get_json(llama_url, "/props")
    persona_tokens = tokenize_count(llama_url, persona_text.strip())
    contract_tokens = tokenize_count(llama_url, contract_text.strip()) if contract_text.strip() else 0

    baked: list[dict[str, Any]] = []
    try:
        for item in items:
            topic = item["topic"]
            excerpt_text = item["excerpt_text"]
            snap_name = item.get("snapshot_name") or snapshot_filename(topic)
            knowledge_block = build_knowledge_block(topic, excerpt_text)
            sys_prompt = build_system_prompt(persona_text, contract_text, topic, excerpt_text)

            kb_tokens = tokenize_count(llama_url, knowledge_block)
            sys_tokens = tokenize_count(llama_url, sys_prompt)

            slot_action(llama_url, slot, "erase")
            comp = compile_prefix(llama_url, slot, sys_prompt)
            _, save_s = slot_action(llama_url, slot, "save", snap_name)
            snap_path = snapshot_dir / snap_name
            snap_bytes = snap_path.stat().st_size

            # Retry once if llama.cpp wrote an unexpectedly bloated slot snapshot
            if max_snapshot_bytes > 0 and snap_bytes > max_snapshot_bytes:
                slot_action(llama_url, slot, "erase")
                comp = compile_prefix(llama_url, slot, sys_prompt)
                _, save_s = slot_action(llama_url, slot, "save", snap_name)
                snap_bytes = snap_path.stat().st_size

            entry: dict[str, Any] = {
                "topic": topic,
                "snapshot_name": snap_name,
                "snapshot_sha256": sha256_file(snap_path),
                "baked_at": datetime.datetime.now(datetime.UTC).isoformat(),
                "bytes": snap_bytes,
                "mib": round(snap_bytes / (1024 * 1024), 2),
                "persona_tokens": persona_tokens,
                "contract_tokens": contract_tokens,
                "knowledge_tokens": kb_tokens,
                "system_tokens": sys_tokens,
                "prompt_n": comp["prompt_n"],
                "prompt_ms": comp["prompt_ms"],
                "prompt_per_second": comp["prompt_per_second"],
                "compile_wall_s": comp["wall_s"],
                "save_ms": round(save_s * 1000.0, 2),
                "bake_seconds": round(comp["wall_s"] + save_s, 4),
            }
            if item.get("kb_version") is not None:
                entry["kb_version"] = str(item["kb_version"])
            if bool(item.get("needs_reaudit")):
                entry["needs_reaudit"] = True
            if bool(item.get("flag_domain_conflict")):
                entry["flag_domain_conflict"] = True
            baked.append(entry)
    finally:
        with contextlib.suppress(Exception):
            slot_action(llama_url, slot, "erase")

    return {
        "llama_props": {
            "model_path": props.get("model_path"),
            "total_slots": props.get("total_slots"),
            "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
        },
        "persona_tokens": persona_tokens,
        "contract_tokens": contract_tokens,
        "baked": baked,
    }
