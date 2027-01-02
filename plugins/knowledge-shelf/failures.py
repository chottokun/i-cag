"""Minimal append-only ``failures.jsonl`` logger and deterministic triage helper.

Separates control-rule maintenance from runtime knowledge updates:
- Records are fixed to the 5 causes ``miss|stale|use|trigger|drift``.
- Triage maps each cause 1-to-1 to its owning layer without ever modifying
  rules automatically.
"""

from __future__ import annotations

import argparse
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


def _parse_indices(raw_items: Sequence[str]) -> list[int]:
    indices: list[int] = []
    for raw in raw_items:
        for part in str(raw).split(","):
            tok = part.strip()
            if not tok:
                continue
            indices.append(int(tok))
    return indices


def build_parser() -> argparse.ArgumentParser:
    """Build the operator CLI parser for ``failures.jsonl``."""
    parser = argparse.ArgumentParser(
        description="Append-only failures.jsonl logger and read-only triage helper (never edits control rules).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("record", help="Append one failure record")
    p_rec.add_argument("--file", required=True, help="Path to failures.jsonl")
    p_rec.add_argument("--query", required=True, help="Original query text")
    p_rec.add_argument("--got", required=True, help="Observed output or route")
    p_rec.add_argument("--expected", required=True, help="Expected output or route")
    p_rec.add_argument("--cause", required=True, choices=list(VALID_CAUSES), help="Failure cause category")

    p_tri = sub.add_parser("triage", help="Group recorded failures 1-to-1 by owning layer")
    p_tri.add_argument("--file", required=True, help="Path to failures.jsonl")
    p_tri.add_argument("--include-promoted", action="store_true", help="Include already-promoted entries")
    p_tri.add_argument("--json", action="store_true", help="Emit JSON output")

    p_pro = sub.add_parser("promote", help="Mark 0-based JSONL line indices as promoted=true")
    p_pro.add_argument("--file", required=True, help="Path to failures.jsonl")
    p_pro.add_argument("--indices", action="append", required=True, help="0-based indices (repeatable or comma-separated)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``failures.jsonl`` operator CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "record":
        rec = record_failure(args.file, query=args.query, got=args.got, expected=args.expected, cause=args.cause)
        print(json.dumps(rec, ensure_ascii=False))
        return 0
    if args.command == "triage":
        records = load_failures(args.file, include_promoted=bool(args.include_promoted))
        grouped = triage_failures(records)
        if args.json:
            print(json.dumps(grouped, ensure_ascii=False, indent=2))
        else:
            for layer in sorted(grouped):
                print(f"[{layer}] ({len(grouped[layer])})")
                for item in grouped[layer]:
                    print(f"  - ({item['cause']}) {item['query']} | got={item['got']} expected={item['expected']}")
        return 0
    if args.command == "promote":
        indices = _parse_indices(args.indices)
        marked = mark_failures_promoted(args.file, indices)
        print(json.dumps({"marked": marked, "indices": indices}, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
