"""Shelf manifest management and llama.cpp snapshot restore helpers.

Environment variables (no secrets, no hardcoded personal IDs):
  SHELF_DIR            Directory containing compiled shelf snapshots and manifest.json
  SHELF_MANIFEST_PATH  Optional explicit path to manifest.json
  SHELF_LLAMA_URL      llama.cpp server base URL (default: http://127.0.0.1:8086)
  SHELF_SNAPSHOT_DIR   Directory inside llama.cpp server holding snapshot files (default: /snapshots)
  SHELF_CHAT_SLOT      Slot index used for restore/query/erase (default: 0)
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import shutil
from typing import Any

from .bake import (
    DEFAULT_CHAT_SLOT,
    DEFAULT_LLAMA_URL,
    DEFAULT_SNAPSHOT_DIR,
    _post_json,
    build_system_prompt,
    sanitize_topic_token,
    sha256_file,
    slot_action,
)

JUDGE_MARKER = "<<<JUDGE>>>"


def resolve_shelf_dir(shelf_dir: pathlib.Path | str | None = None) -> pathlib.Path:
    raw = shelf_dir if shelf_dir is not None else os.environ.get("SHELF_DIR", "")
    if not str(raw).strip():
        raise ValueError("SHELF_DIR is not set and no shelf_dir argument was provided")
    return pathlib.Path(raw).expanduser().resolve()


def resolve_manifest_path(
    manifest_path: pathlib.Path | str | None = None,
    shelf_dir: pathlib.Path | str | None = None,
) -> pathlib.Path:
    if manifest_path is not None:
        return pathlib.Path(manifest_path).expanduser().resolve()
    env_manifest = os.environ.get("SHELF_MANIFEST_PATH", "").strip()
    if env_manifest:
        return pathlib.Path(env_manifest).expanduser().resolve()
    return resolve_shelf_dir(shelf_dir) / "manifest.json"


def load_manifest(
    manifest_path: pathlib.Path | str | None = None,
    shelf_dir: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    """Load and validate a knowledge-shelf ``manifest.json``."""
    path = resolve_manifest_path(manifest_path=manifest_path, shelf_dir=shelf_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"Invalid shelf manifest format: {path}")
    return data


def save_manifest(manifest: dict[str, Any], path: pathlib.Path | str) -> pathlib.Path:
    out = pathlib.Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def build_manifest(
    items: list[dict[str, Any]],
    *,
    persona_file: str = "persona-librarian.txt",
    persona_sha256: str | None = None,
    extractor: str = "plugins/knowledge-shelf",
    kbs: dict[str, Any] | None = None,
    llama_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a shelf manifest dict summarizing baked items."""
    total_bytes = sum(int(i.get("bytes", 0)) for i in items)
    return {
        "created_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "extractor": extractor,
        "persona_file": persona_file,
        "persona_sha256": persona_sha256,
        "kbs": kbs or {},
        "llama_props": llama_props or {},
        "total_items": len(items),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "items": items,
    }


def index_manifest_items(
    manifests: list[tuple[pathlib.Path | str, dict[str, Any]]],
    *,
    default_kb: str = "default",
) -> dict[str, dict[str, Any]]:
    """Index items across one or more ``(shelf_dir, manifest)`` pairs by topic."""
    by_topic: dict[str, dict[str, Any]] = {}
    for shelf_dir, manifest in manifests:
        resolved = str(pathlib.Path(shelf_dir).expanduser().resolve())
        for raw_item in manifest.get("items", []):
            item = dict(raw_item)
            item.setdefault("kb", default_kb)
            item["_shelf_dir"] = resolved
            by_topic[item["topic"]] = item
    return by_topic


def strip_judge_block(text: str) -> str:
    """Remove trailing ``<<<JUDGE>>>`` metadata and normalize whitespace."""
    idx = text.find(JUDGE_MARKER)
    if idx != -1:
        text = text[:idx]
    return re.sub(r"\s+", " ", text).strip()


def verify_snapshot_hash(snapshot_path: pathlib.Path, expected_sha256: str | None) -> bool:
    """Return True if ``expected_sha256`` is unset or matches the snapshot file."""
    if not expected_sha256:
        return True
    return sha256_file(snapshot_path) == expected_sha256


def restore_and_query(
    item: dict[str, Any],
    question: str,
    persona_text: str,
    contract_text: str,
    *,
    shelf_dir: pathlib.Path | str | None = None,
    llama_url: str = DEFAULT_LLAMA_URL,
    snapshot_dir: pathlib.Path = DEFAULT_SNAPSHOT_DIR,
    slot: int = DEFAULT_CHAT_SLOT,
    max_tokens: int = 220,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: int = 300,
) -> dict[str, Any]:
    """Copy snapshot into ``snapshot_dir``, restore into ``slot``, query, erase & delete temp file."""
    base_dir = pathlib.Path(shelf_dir or item.get("_shelf_dir") or resolve_shelf_dir()).expanduser().resolve()
    snap_src = base_dir / item["snapshot_file"]
    excerpt_path = base_dir / item["excerpt_file"]
    topic = item["topic"]

    if not verify_snapshot_hash(snap_src, item.get("snapshot_sha256")):
        raise ValueError(f"Snapshot SHA-256 mismatch for topic '{topic}': {snap_src}")

    tmp_snap_name = f"shelf_restore_{sanitize_topic_token(str(topic))}_{os.getpid()}.bin"
    tmp_snap_dst = snapshot_dir / tmp_snap_name
    excerpt_text = excerpt_path.read_text(encoding="utf-8").strip()
    sys_prompt = build_system_prompt(persona_text, contract_text, topic, excerpt_text)

    slot_erased = False
    temp_deleted = False
    result: dict[str, Any] = {}
    try:
        shutil.copy2(snap_src, tmp_snap_dst)
        slot_action(llama_url, slot, "erase", timeout=timeout)
        _, restore_s = slot_action(llama_url, slot, "restore", tmp_snap_name, timeout=timeout)
        res, gen_s = _post_json(
            llama_url,
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": question},
                ],
                "temperature": temperature,
                "seed": seed,
                "max_tokens": max_tokens,
                "stream": False,
                "id_slot": slot,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=timeout,
        )
        timings = res.get("timings", {})
        raw = res["choices"][0]["message"]["content"]
        result = {
            "topic": topic,
            "answer": strip_judge_block(raw),
            "restore_ms": round(restore_s * 1000.0, 2),
            "cache_n": timings.get("cache_n", 0),
            "prompt_n": timings.get("prompt_n", 0),
            "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
            "predicted_n": timings.get("predicted_n", 0),
            "predicted_ms": round(timings.get("predicted_ms", 0.0), 2),
            "gen_s": round(gen_s, 4),
            "total_s": round(restore_s + gen_s, 4),
            "finish_reason": res["choices"][0].get("finish_reason"),
            "slot_erased": False,
            "temp_snap_deleted": False,
        }
    finally:
        try:
            slot_action(llama_url, slot, "erase", timeout=60)
            slot_erased = True
        except Exception:
            slot_erased = False
        if tmp_snap_dst.exists():
            tmp_snap_dst.unlink(missing_ok=True)
            temp_deleted = True
    result["slot_erased"] = slot_erased
    result["temp_snap_deleted"] = temp_deleted
    return result
