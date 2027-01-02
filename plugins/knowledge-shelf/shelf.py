"""Shelf manifest management and llama.cpp snapshot restore helpers.

Environment variables (no secrets, no hardcoded personal IDs):
  SHELF_DIR            Directory containing compiled shelf snapshots and manifest.json
  SHELF_MANIFEST_PATH  Optional explicit path to manifest.json
  SHELF_LLAMA_URL      llama.cpp server base URL (default: http://127.0.0.1:8086)
  SHELF_SNAPSHOT_DIR   Directory inside llama.cpp server holding snapshot files (default: /snapshots)
  SHELF_CHAT_SLOT      Slot index used for restore/query/erase (default: 0)
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import datetime
import errno
import hashlib
import importlib.util
import json
import logging
import os
import pathlib
import re
import shutil
import sys
import threading
import time
import uuid
from collections.abc import Collection, Iterable
from typing import Any, Literal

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

logger = logging.getLogger(__name__)


def _load_wait_switch_module() -> Any:
    """Lazy-load sibling ``wait_switch.py`` without breaking standalone importlib loaders."""
    pkg_name = __package__ or "knowledge_shelf"
    mod_name = f"{pkg_name}.wait_switch"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    mod_path = pathlib.Path(__file__).resolve().parent / "wait_switch.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {mod_name} from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


JUDGE_MARKER = "<<<JUDGE>>>"
StagingMode = Literal["auto", "direct", "persistent", "ephemeral"]
ResolvedStageMode = Literal["direct", "hardlink", "cached_copy", "ephemeral"]
STAGED_PREFIX = "shelf_staged_"
HASH_CACHE_MAX_ENTRIES = 256
_VALID_STAGING_MODES: frozenset[str] = frozenset({"auto", "direct", "persistent", "ephemeral"})
_HARDLINK_FALLBACK_ERRNOS: frozenset[int] = frozenset(
    err for name in ("EXDEV", "EPERM", "EACCES", "EOPNOTSUPP", "ENOTSUP", "EMLINK") if (err := getattr(errno, name, None)) is not None
)

_HASH_CACHE: collections.OrderedDict[tuple[str, int, int, int, int, int], str] = collections.OrderedDict()
_HASH_CACHE_LOCK = threading.Lock()
_LOADED_SLOT_KEY: dict[tuple[str, int], tuple[str, str, int, int, int, int]] = {}
_SLOT_STATE_LOCK = threading.Lock()
_SLOT_LOCKS: dict[tuple[str, int], threading.Lock] = {}
_SLOT_LOCKS_GUARD = threading.Lock()


@dataclasses.dataclass(frozen=True)
class StagedSnapshot:
    """Metadata describing a snapshot staged for llama.cpp slot restore."""

    filename: str
    path: pathlib.Path
    mode: ResolvedStageMode
    version_tag: str
    reused: bool
    stage_ms: float


def _get_slot_lock(llama_url: str, slot: int) -> threading.Lock:
    key = (llama_url.rstrip("/"), int(slot))
    with _SLOT_LOCKS_GUARD:
        lock = _SLOT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SLOT_LOCKS[key] = lock
        return lock


def clear_snapshot_caches() -> None:
    """Clear in-process SHA-256 stat and dedicated-slot state caches."""
    with _HASH_CACHE_LOCK:
        _HASH_CACHE.clear()
    with _SLOT_STATE_LOCK:
        _LOADED_SLOT_KEY.clear()


def _resolve_contained_path(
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
    """Return True if ``expected_sha256`` is unset or matches the snapshot file (stat-cached)."""
    if not expected_sha256:
        return True
    expected = expected_sha256.strip().lower()
    resolved = snapshot_path.expanduser().resolve()
    st = resolved.stat()
    cache_key = (str(resolved), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    with _HASH_CACHE_LOCK:
        cached = _HASH_CACHE.get(cache_key)
        if cached is not None:
            _HASH_CACHE.move_to_end(cache_key)
            return cached == expected
    digest = sha256_file(resolved).lower()
    with _HASH_CACHE_LOCK:
        _HASH_CACHE[cache_key] = digest
        _HASH_CACHE.move_to_end(cache_key)
        while len(_HASH_CACHE) > HASH_CACHE_MAX_ENTRIES:
            _HASH_CACHE.popitem(last=False)
    return digest == expected


def compute_version_tag(
    snap_src: pathlib.Path,
    expected_sha256: str | None = None,
    *,
    src_stat: os.stat_result | None = None,
) -> str:
    """Derive a collision-resistant 16-hex version tag for staged snapshot naming."""
    if expected_sha256:
        cleaned = re.sub(r"[^0-9a-f]", "", expected_sha256.strip().lower())[:16]
        if cleaned:
            return cleaned
    resolved = snap_src.expanduser().resolve()
    st = src_stat if src_stat is not None else resolved.stat()
    # Omit st_ctime_ns: os.link() / os.unlink() update ctime_ns on POSIX even though file content is unchanged.
    sig = f"{resolved}|{st.st_dev}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]


def staged_snapshot_filename(
    topic: str,
    snap_src: pathlib.Path,
    expected_sha256: str | None = None,
    *,
    src_stat: os.stat_result | None = None,
) -> tuple[str, str]:
    """Return ``(staged_filename, version_tag)`` for a shelf topic snapshot."""
    version_tag = compute_version_tag(snap_src, expected_sha256, src_stat=src_stat)
    return f"{STAGED_PREFIX}{sanitize_topic_token(str(topic))}_{version_tag}.bin", version_tag


def _make_tmp_path(dst_dir: pathlib.Path, name: str) -> pathlib.Path:
    nonce = uuid.uuid4().hex[:8]
    return dst_dir / f".{name}.{os.getpid()}.{threading.get_ident()}.{nonce}.tmp"


def stage_snapshot(
    snap_src: pathlib.Path,
    snapshot_dir: pathlib.Path | str,
    topic: str,
    *,
    expected_sha256: str | None = None,
    staging_mode: StagingMode = "auto",
) -> StagedSnapshot:
    """Stage ``snap_src`` into ``snapshot_dir`` using direct/hardlink/cached_copy/ephemeral."""
    if staging_mode not in _VALID_STAGING_MODES:
        raise ValueError(f"Invalid staging_mode {staging_mode!r}; expected one of {sorted(_VALID_STAGING_MODES)}")

    t0 = time.perf_counter()
    src = snap_src.expanduser().resolve()
    dst_dir = pathlib.Path(snapshot_dir).expanduser().resolve()
    src_st = src.stat()
    staged_name, version_tag = staged_snapshot_filename(topic, src, expected_sha256, src_stat=src_st)

    if staging_mode == "direct":
        if src.parent != dst_dir:
            raise ValueError(f"staging_mode='direct' requires snapshot in snapshot_dir ({dst_dir}), got {src}")
        return StagedSnapshot(
            filename=src.name,
            path=src,
            mode="direct",
            version_tag=version_tag,
            reused=True,
            stage_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if staging_mode == "auto" and src.parent == dst_dir:
        return StagedSnapshot(
            filename=src.name,
            path=src,
            mode="direct",
            version_tag=version_tag,
            reused=True,
            stage_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    dst_dir.mkdir(parents=True, exist_ok=True)

    if staging_mode == "ephemeral":
        nonce = uuid.uuid4().hex[:8]
        eph_name = f"shelf_restore_{sanitize_topic_token(str(topic))}_{os.getpid()}_{threading.get_ident()}_{nonce}.bin"
        eph_dst = dst_dir / eph_name
        tmp = _make_tmp_path(dst_dir, eph_name)
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, eph_dst)
        finally:
            tmp.unlink(missing_ok=True)
        return StagedSnapshot(
            filename=eph_name,
            path=eph_dst,
            mode="ephemeral",
            version_tag=version_tag,
            reused=False,
            stage_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    staged_dst = dst_dir / staged_name
    try:
        dst_st: os.stat_result | None = staged_dst.stat()
    except FileNotFoundError:
        dst_st = None

    if dst_st is not None:
        if (dst_st.st_dev, dst_st.st_ino) == (src_st.st_dev, src_st.st_ino):
            # Never call os.utime() on a hardlink; it mutates src_st.st_mtime_ns.
            return StagedSnapshot(
                filename=staged_name,
                path=staged_dst,
                mode="hardlink",
                version_tag=version_tag,
                reused=True,
                stage_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        if dst_st.st_size == src_st.st_size:
            if dst_st.st_nlink == 1:
                with contextlib.suppress(OSError):
                    os.utime(staged_dst, None)
            return StagedSnapshot(
                filename=staged_name,
                path=staged_dst,
                mode="cached_copy",
                version_tag=version_tag,
                reused=True,
                stage_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    try:
        try:
            os.link(src, staged_dst)
        except FileExistsError:
            existing_st = staged_dst.stat()
            if (existing_st.st_dev, existing_st.st_ino) == (src_st.st_dev, src_st.st_ino):
                return StagedSnapshot(
                    filename=staged_name,
                    path=staged_dst,
                    mode="hardlink",
                    version_tag=version_tag,
                    reused=True,
                    stage_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            tmp = _make_tmp_path(dst_dir, staged_name)
            try:
                os.link(src, tmp)
                os.replace(tmp, staged_dst)
            finally:
                # Required on POSIX: os.replace on two hardlinks to the same inode is a no-op and leaves tmp.
                tmp.unlink(missing_ok=True)
        return StagedSnapshot(
            filename=staged_name,
            path=staged_dst,
            mode="hardlink",
            version_tag=version_tag,
            reused=False,
            stage_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    except OSError as exc:
        if exc.errno not in _HARDLINK_FALLBACK_ERRNOS:
            raise

    tmp = _make_tmp_path(dst_dir, staged_name)
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, staged_dst)
    finally:
        tmp.unlink(missing_ok=True)
    return StagedSnapshot(
        filename=staged_name,
        path=staged_dst,
        mode="cached_copy",
        version_tag=version_tag,
        reused=False,
        stage_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def collect_staged_snapshot_names(
    items: Iterable[dict[str, Any]],
    *,
    shelf_dir: pathlib.Path | str | None = None,
) -> set[str]:
    """Compute active ``shelf_staged_*.bin`` filenames across one or more manifest items."""
    keep: set[str] = set()
    for item in items:
        base_dir = pathlib.Path(shelf_dir or item.get("_shelf_dir") or resolve_shelf_dir()).expanduser().resolve()
        snap_src = _resolve_contained_path(base_dir, item["snapshot_file"], label="snapshot_file")
        staged_name, _ = staged_snapshot_filename(str(item["topic"]), snap_src, item.get("snapshot_sha256"))
        keep.add(staged_name)
    return keep


def prune_staged_snapshots(
    snapshot_dir: pathlib.Path | str,
    keep_names: Collection[str],
    *,
    max_bytes: int | None = None,
    orphan_tmp_max_age_s: float = 3600.0,
) -> dict[str, Any]:
    """Garbage-collect obsolete ``shelf_staged_*.bin`` files and aged ``.shelf_staged_*.tmp`` orphans."""
    if max_bytes is not None and max_bytes < 0:
        raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")

    dst_dir = pathlib.Path(snapshot_dir).expanduser().resolve()
    if not dst_dir.exists():
        return {
            "removed": [],
            "removed_bytes": 0,
            "removed_orphans": [],
            "kept": [],
            "kept_copy_bytes": 0,
        }

    keep_set = set(keep_names)
    now = time.time()
    removed: list[str] = []
    removed_bytes = 0
    removed_orphans: list[str] = []
    surviving: list[tuple[pathlib.Path, os.stat_result]] = []

    for entry in dst_dir.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        name = entry.name
        if name.startswith(f".{STAGED_PREFIX}") and name.endswith(".tmp"):
            try:
                st = entry.stat()
            except FileNotFoundError:
                continue
            if (now - st.st_mtime) >= orphan_tmp_max_age_s:
                entry.unlink(missing_ok=True)
                removed_orphans.append(name)
            continue
        if not (name.startswith(STAGED_PREFIX) and name.endswith(".bin")):
            continue
        try:
            st = entry.stat()
        except FileNotFoundError:
            continue
        if name not in keep_set:
            entry.unlink(missing_ok=True)
            removed.append(name)
            removed_bytes += st.st_size
        else:
            surviving.append((entry, st))

    copy_entries = [(e, st) for e, st in surviving if st.st_nlink == 1]
    hardlink_entries = [(e, st) for e, st in surviving if st.st_nlink > 1]
    total_copy_bytes = sum(st.st_size for _, st in copy_entries)

    if max_bytes is not None and total_copy_bytes > max_bytes:
        copy_entries.sort(key=lambda pair: (pair[1].st_mtime_ns, pair[0].name))
        while copy_entries and total_copy_bytes > max_bytes:
            victim, vst = copy_entries.pop(0)
            victim.unlink(missing_ok=True)
            removed.append(victim.name)
            removed_bytes += vst.st_size
            total_copy_bytes -= vst.st_size

    remaining = copy_entries + hardlink_entries
    return {
        "removed": sorted(removed),
        "removed_bytes": removed_bytes,
        "removed_orphans": sorted(removed_orphans),
        "kept": sorted(e.name for e, _ in remaining),
        "kept_copy_bytes": total_copy_bytes,
    }


def restore_and_query(
    item: dict[str, Any],
    question: str,
    persona_text: str,
    contract_text: str,
    *,
    shelf_dir: pathlib.Path | str | None = None,
    llama_url: str = DEFAULT_LLAMA_URL,
    snapshot_dir: pathlib.Path | str = DEFAULT_SNAPSHOT_DIR,
    slot: int = DEFAULT_CHAT_SLOT,
    max_tokens: int = 220,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: int = 300,
    staging_mode: StagingMode = "auto",
    erase_after: bool = True,
    skip_restore_if_loaded: bool = False,
    expected_kb_version: str | None = None,
    ttl_sec: float | None = None,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Stage snapshot into ``snapshot_dir``, restore into ``slot``, query, and optionally erase/cleanup."""
    if skip_restore_if_loaded and erase_after:
        raise ValueError("skip_restore_if_loaded=True requires erase_after=False (dedicated slot only)")

    base_dir = pathlib.Path(shelf_dir or item.get("_shelf_dir") or resolve_shelf_dir()).expanduser().resolve()
    snap_src = _resolve_contained_path(base_dir, item["snapshot_file"], label="snapshot_file")
    excerpt_path = _resolve_contained_path(base_dir, item["excerpt_file"], label="excerpt_file")
    topic = item["topic"]

    if not verify_snapshot_hash(snap_src, item.get("snapshot_sha256")):
        raise ValueError(f"Snapshot SHA-256 mismatch for topic '{topic}': {snap_src}")

    if expected_kb_version is not None or ttl_sec is not None:
        ws_mod = _load_wait_switch_module()
        if ws_mod.is_shelf_stale(
            item,
            expected_kb_version=expected_kb_version,
            ttl_sec=ttl_sec,
            now_epoch=now_epoch,
        ):
            raise ValueError(f"Compiled shelf snapshot for topic '{topic}' is stale (kb_version mismatch or TTL expired)")

    excerpt_text = excerpt_path.read_text(encoding="utf-8").strip()
    sys_prompt = build_system_prompt(persona_text, contract_text, topic, excerpt_text)
    staged = stage_snapshot(
        snap_src,
        snapshot_dir,
        str(topic),
        expected_sha256=item.get("snapshot_sha256"),
        staging_mode=staging_mode,
    )
    src_st = snap_src.stat()
    slot_key = (llama_url.rstrip("/"), int(slot))
    slot_identity = (staged.filename, staged.version_tag, src_st.st_dev, src_st.st_ino, src_st.st_size, src_st.st_mtime_ns)

    slot_erased = False
    temp_deleted = False
    slot_touched = False
    query_succeeded = False
    restore_skipped = False
    restore_s = 0.0
    result: dict[str, Any] = {}

    slot_lock = _get_slot_lock(llama_url, slot)
    with slot_lock:
        try:
            with _SLOT_STATE_LOCK:
                already_loaded = skip_restore_if_loaded and _LOADED_SLOT_KEY.get(slot_key) == slot_identity
            if already_loaded:
                restore_skipped = True
            else:
                with _SLOT_STATE_LOCK:
                    _LOADED_SLOT_KEY.pop(slot_key, None)
                slot_touched = True
                slot_action(llama_url, slot, "erase", timeout=timeout)
                _, restore_s = slot_action(llama_url, slot, "restore", staged.filename, timeout=timeout)

            slot_touched = True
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
            if restore_skipped and timings.get("cache_n", 0) == 0:
                logger.warning(
                    "Dedicated slot %s skipped restore for %s (%s) but cache_n=0 (possible server restart or external overwrite)",
                    slot,
                    topic,
                    staged.filename,
                )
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
                "total_s": round((staged.stage_ms / 1000.0) + restore_s + gen_s, 4),
                "finish_reason": res["choices"][0].get("finish_reason"),
                "slot_erased": False,
                "temp_snap_deleted": False,
                "stage_mode": staged.mode,
                "stage_ms": staged.stage_ms,
                "stage_reused": staged.reused,
                "restore_skipped": restore_skipped,
            }
            query_succeeded = True
            if not erase_after:
                with _SLOT_STATE_LOCK:
                    _LOADED_SLOT_KEY[slot_key] = slot_identity
        finally:
            if erase_after and slot_touched:
                try:
                    slot_action(llama_url, slot, "erase", timeout=60)
                    slot_erased = True
                except Exception:
                    slot_erased = False
                with _SLOT_STATE_LOCK:
                    _LOADED_SLOT_KEY.pop(slot_key, None)
            elif not erase_after and not query_succeeded:
                with _SLOT_STATE_LOCK:
                    _LOADED_SLOT_KEY.pop(slot_key, None)
            if staged.mode == "ephemeral" and staged.path.exists():
                staged.path.unlink(missing_ok=True)
                temp_deleted = True

    result["slot_erased"] = slot_erased
    result["temp_snap_deleted"] = temp_deleted
    return result
