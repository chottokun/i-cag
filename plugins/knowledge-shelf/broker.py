"""MemoryBroker epistemic-authority and chronological presentation controller.

Orders retrieved evidence deterministically by:
1. Epistemic authority tier (``primary_verified < unverified_log < dreaming_derived``)
2. Chronological order (oldest -> newest) within each tier to curb stale-memory harm.

Stdlib-only with zero relative imports for standalone loader compatibility.
"""

from __future__ import annotations

import collections
import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

TIER_PRIMARY_VERIFIED = 0
TIER_UNVERIFIED_LOG = 1
TIER_DREAMING_DERIVED = 2

AUTHORITY_LABELS: dict[int, str] = {
    TIER_PRIMARY_VERIFIED: "一次証跡・検証済み正本",
    TIER_UNVERIFIED_LOG: "未検証ログ",
    TIER_DREAMING_DERIVED: "Dreaming派生物（参考のみ・正本優先）",
}


@dataclass(frozen=True)
class MemoryItem:
    """One retrievable memory unit annotated with epistemic authority and time."""

    item_id: str
    content: str
    authority_tier: int
    event_at: str | None = None
    recorded_at: str | None = None
    subject: str | None = None
    value: str | None = None
    speaker: str | None = None
    source_layer: str = "domain"
    needs_reaudit: bool = False
    flag_domain_conflict: bool = False


def _norm(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _canonical_ts_key(raw_ts: str | None) -> tuple[int, str]:
    text = (raw_ts or "").strip()
    if not text:
        return (0, "")
    norm = text[:-1] + "+00:00" if text.endswith("Z") else text
    if "T" in norm:
        try:
            parsed = dt.datetime.fromisoformat(norm)
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(dt.UTC)
            return (1, parsed.isoformat())
        except ValueError:
            pass
    return (1, text)


def _timestamp_sort_key(item: MemoryItem) -> tuple[int, str, int, str]:
    ev_flag, ev_key = _canonical_ts_key(item.event_at)
    rec_flag, rec_key = _canonical_ts_key(item.recorded_at)
    if ev_flag:
        return (1, ev_key, rec_flag, rec_key)
    if rec_flag:
        return (1, rec_key, 0, "")
    return (0, "", 0, "")


def _effective_ts_str(item: MemoryItem) -> str:
    return (item.event_at or item.recorded_at or "").strip()


def order_for_presentation(items: Sequence[MemoryItem]) -> list[MemoryItem]:
    """Sort by authority tier ascending, then oldest -> newest chronologically."""
    return sorted(
        items,
        key=lambda it: (it.authority_tier, _timestamp_sort_key(it), it.item_id),
    )


def detect_subject_conflicts(items: Sequence[MemoryItem]) -> list[dict[str, Any]]:
    """Classify multi-value subjects as ``chronological_update`` or ``conflict``."""
    grouped: dict[str, list[MemoryItem]] = collections.defaultdict(list)
    for item in items:
        subj = _norm(item.subject)
        val = _norm(item.value)
        if subj and val:
            grouped[subj].append(item)

    results: list[dict[str, Any]] = []
    for subj in sorted(grouped):
        group = grouped[subj]
        distinct_vals = sorted({_norm(it.value) for it in group})
        if len(distinct_vals) < 2:
            continue
        tiers = {it.authority_tier for it in group}
        layers = {_norm(it.source_layer) for it in group}
        ts_keys = [_canonical_ts_key(_effective_ts_str(it)) for it in group]
        all_dated = all(flag == 1 for flag, _ in ts_keys)
        same_ts_vals: dict[str, set[str]] = collections.defaultdict(set)
        for it in group:
            flag, tkey = _canonical_ts_key(_effective_ts_str(it))
            if flag == 1:
                same_ts_vals[tkey].add(_norm(it.value))
        has_same_ts_disagreement = any(len(vals) >= 2 for vals in same_ts_vals.values())

        if len(tiers) == 1 and len(layers) <= 1 and all_dated and not has_same_ts_disagreement:
            kind = "chronological_update"
        else:
            kind = "conflict"

        results.append(
            {
                "subject": subj,
                "kind": kind,
                "values": distinct_vals,
                "tiers": sorted(tiers),
                "layers": sorted(layers),
                "item_ids": sorted(it.item_id for it in group),
            }
        )
    return results


def resolve_subject_state(
    items: Sequence[MemoryItem],
    subject: str,
) -> dict[str, Any]:
    """Select the authoritative current value for ``subject``.

    Always prefers the highest epistemic authority tier (lowest integer), and
    within that tier selects the newest timestamped record.
    """
    target = _norm(subject)
    matched = [it for it in items if _norm(it.subject) == target]
    if not matched:
        return {
            "subject": target,
            "selected": None,
            "value": None,
            "has_conflict": False,
            "cross_authority_conflict": False,
            "needs_reaudit": False,
            "alternatives": [],
        }

    min_tier = min(it.authority_tier for it in matched)
    best_tier_items = [it for it in matched if it.authority_tier == min_tier]
    best_tier_items.sort(key=lambda it: (_timestamp_sort_key(it), it.item_id))
    selected = best_tier_items[-1]

    distinct_vals = {_norm(it.value) for it in matched if _norm(it.value)}
    distinct_tiers = {it.authority_tier for it in matched}
    conflicts = detect_subject_conflicts(matched)
    has_conflict = any(c["kind"] == "conflict" for c in conflicts)
    cross_authority_conflict = len(distinct_tiers) > 1 and len(distinct_vals) >= 2
    needs_reaudit = any(it.needs_reaudit or it.flag_domain_conflict for it in matched)

    return {
        "subject": target,
        "selected": selected,
        "value": selected.value,
        "has_conflict": has_conflict,
        "cross_authority_conflict": cross_authority_conflict,
        "needs_reaudit": needs_reaudit,
        "alternatives": [it for it in matched if it.item_id != selected.item_id],
    }


def format_broker_context(items: Sequence[MemoryItem]) -> str:
    """Format memory items grouped by epistemic authority and chronological order."""
    ordered = order_for_presentation(items)
    if not ordered:
        return ""

    lines: list[str] = []
    conflicts = [c for c in detect_subject_conflicts(ordered) if c["kind"] == "conflict"]
    if conflicts:
        lines.append("[CONFLICT]")
        for entry in conflicts:
            lines.append(f"- subject={entry['subject']} values={entry['values']} tiers={entry['tiers']} items={entry['item_ids']}")
        lines.append("")

    by_tier: dict[int, list[MemoryItem]] = collections.defaultdict(list)
    for item in ordered:
        by_tier[item.authority_tier].append(item)

    for tier in sorted(by_tier):
        label = AUTHORITY_LABELS.get(tier, f"権威レベル{tier}")
        lines.append(f"## [権威{tier + 1}] {label}")
        for item in by_tier[tier]:
            tags: list[str] = []
            ts = _effective_ts_str(item)
            if ts:
                tags.append(f"event_at={ts}")
            if item.speaker:
                tags.append(f"speaker={item.speaker}")
            if item.needs_reaudit:
                tags.append("NEEDS_REAUDIT")
            if item.flag_domain_conflict:
                tags.append("DOMAIN_CONFLICT")
            prefix = f"[{' | '.join(tags)}] " if tags else ""
            lines.append(f"- {item.item_id}: {prefix}{item.content}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def memory_items_from_okf_concepts(
    concepts: Mapping[str, Mapping[str, Any]],
    concept_ids: Sequence[str] | None = None,
) -> list[MemoryItem]:
    """Convert concepts loaded via ``adapters/okf.py`` into ``MemoryItem`` records."""
    ids = list(concept_ids) if concept_ids is not None else sorted(concepts.keys())
    out: list[MemoryItem] = []
    for cid in ids:
        c = concepts.get(cid)
        if not c:
            continue
        title = str(c.get("title") or cid)
        claim = str(c.get("claim") or c.get("description") or "").strip()
        content = f"{title}: {claim}" if claim else title
        tier = int(c.get("epistemic_tier", TIER_UNVERIFIED_LOG))
        out.append(
            MemoryItem(
                item_id=cid,
                content=content,
                authority_tier=tier,
                event_at=c.get("event_at") or None,
                recorded_at=c.get("recorded_at") or None,
                subject=str(c.get("subject") or cid),
                value=str(c.get("value") or claim or title),
                source_layer=str(c.get("source_layer") or "domain"),
                needs_reaudit=bool(c.get("needs_reaudit")),
                flag_domain_conflict=bool(c.get("flag_domain_conflict")),
            )
        )
    return out
