"""Minimal append-only ``failures.jsonl`` logger and deterministic triage helper.

Separates control-rule maintenance from runtime knowledge updates:
- Records are fixed to the 5 causes ``miss|stale|use|trigger|drift``.
- Triage maps each cause 1-to-1 to its owning layer without ever modifying
  rules automatically.
"""

from __future__ import annotations

import collections
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

VALID_CAUSES: tuple[str, ...] = ("miss", "stale", "use", "trigger", "drift")

TRIAGE_TARGET: dict[str, str] = {
    "miss": "retrieval",
    "stale": "presentation",
    "use": "presentation",
    "trigger": "control",
    "drift": "consolidation",
}


def record_failure(
    path: Path | str,
    *,
    query: str,
    got: str,
    expected: str,
    cause: str,
    promoted: bool = False,
) -> dict[str, Any]:
    """Append one minimal failure entry to ``failures.jsonl``."""
    clean_query = query.strip() if isinstance(query, str) else ""
    if not clean_query:
        raise ValueError("query must be a non-empty string")
    clean_cause = cause.strip() if isinstance(cause, str) else ""
    if clean_cause not in VALID_CAUSES:
        raise ValueError(f"invalid cause {cause!r}; expected one of {VALID_CAUSES}")

    record: dict[str, Any] = {
        "query": clean_query,
        "got": str(got),
        "expected": str(expected),
        "cause": clean_cause,
    }
    if promoted:
        record["promoted"] = True

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_failures(
    path: Path | str,
    *,
    include_promoted: bool = False,
) -> list[dict[str, Any]]:
    """Read entries from ``failures.jsonl`` (skipping promoted rows by default)."""
    target = Path(path)
    if not target.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        item = json.loads(raw)
        if not isinstance(item, dict):
            continue
        if not include_promoted and bool(item.get("promoted")):
            continue
        records.append(item)
    return records


def triage_failures(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group failure records 1-to-1 by target layer (read-only, never edits rules)."""
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        cause = str(rec.get("cause") or "")
        if cause not in TRIAGE_TARGET:
            raise ValueError(f"invalid cause {cause!r}; expected one of {VALID_CAUSES}")
        grouped[TRIAGE_TARGET[cause]].append(dict(rec))
    return dict(grouped)


def mark_failures_promoted(
    path: Path | str,
    indices: Iterable[int],
) -> int:
    """Atomically mark specified 0-based JSONL line indices as ``promoted: true``."""
    target = Path(path)
    if not target.is_file():
        return 0
    wanted = set(indices)
    lines = target.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    marked = 0
    for idx, line in enumerate(lines):
        raw = line.strip()
        if not raw:
            continue
        item = json.loads(raw)
        if idx in wanted and isinstance(item, dict) and not bool(item.get("promoted")):
            item["promoted"] = True
            marked += 1
        out_lines.append(json.dumps(item, ensure_ascii=False))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out_lines) + ("\n" if out_lines else ""))
        os.replace(tmp_name, target)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return marked
