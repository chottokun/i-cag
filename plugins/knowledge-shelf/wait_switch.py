"""Compact 4-trigger deterministic Wait Switch (stdlib-only, zero LLM calls).

Blocks the low-latency reflex path and routes to Thinking/Checking only when
one of four explicit deterministic conditions holds:
1. Date math, arithmetic, multi-timestamp comparison, or negation condition.
2. Retrieved evidence carries ``needs_reaudit`` / ``flag_domain_conflict`` or
   disagrees on the same normalized subject across sources/layers.
3. Irreversible external action (tool write / canonical KB update).
4. Compiled Shelf snapshot version mismatch or TTL expiration.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

WaitMode = Literal["reflex", "thinking"]

_CALC_OR_NEGATION_RE = re.compile(
    r"(?:"
    r"\d+(?:\.\d+)?\s*[+×÷*/]\s*\d+(?:\.\d+)?"
    r"|\d+(?:\.\d+)?\s+-\s+\d+(?:\.\d+)?"
    r"|何日前|何日後|日数|合計|平均|差額|以前.{0,20}以降|推移|比較"
    r"|含まない|フリー|以外|ではない|除く"
    r"|\b(?:without|except|not\s+containing|free\s+of)\b"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WaitSwitchInput:
    """Inputs evaluated by the static 4-trigger Wait Switch."""

    query: str
    retrieved_items: Sequence[Mapping[str, Any]] = ()
    is_irreversible_action: bool = False
    shelf_version_stale: bool = False


@dataclass(frozen=True)
class WaitSwitchResult:
    """Deterministic routing outcome of the Wait Switch."""

    should_wait: bool
    mode: WaitMode
    reasons: tuple[str, ...] = ()


def _norm(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _has_subject_conflict(items: Sequence[Mapping[str, Any]]) -> bool:
    values_by_subject: dict[str, set[str]] = {}
    for item in items:
        subj = _norm(item.get("subject"))
        val = _norm(item.get("value"))
        if subj and val:
            values_by_subject.setdefault(subj, set()).add(val)
    return any(len(vals) >= 2 for vals in values_by_subject.values())


def evaluate_wait_switch(inp: WaitSwitchInput) -> WaitSwitchResult:
    """Evaluate the 4 deterministic Wait Switch triggers."""
    reasons: list[str] = []
    if _CALC_OR_NEGATION_RE.search(inp.query or ""):
        reasons.append("deterministic_calc_or_negation")
    if any(bool(it.get("needs_reaudit")) or bool(it.get("flag_domain_conflict")) for it in inp.retrieved_items) or _has_subject_conflict(
        inp.retrieved_items
    ):
        reasons.append("reaudit_or_conflict")
    if inp.is_irreversible_action:
        reasons.append("irreversible_action")
    if inp.shelf_version_stale:
        reasons.append("stale_shelf")
    return WaitSwitchResult(
        should_wait=bool(reasons),
        mode="thinking" if reasons else "reflex",
        reasons=tuple(reasons),
    )


def _parse_epoch(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            return float(raw)
        except ValueError:
            pass
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            parsed = dt.datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.UTC)
        return parsed.timestamp()
    return None


def is_shelf_stale(
    manifest_item: Mapping[str, Any],
    *,
    expected_kb_version: str | None = None,
    ttl_sec: float | None = None,
    now_epoch: float | None = None,
) -> bool:
    """Return True when a compiled shelf snapshot version is mismatched or TTL-expired."""
    if expected_kb_version is not None:
        actual = manifest_item.get("kb_version") or manifest_item.get("snapshot_sha256")
        if str(actual or "") != str(expected_kb_version):
            return True
    if ttl_sec is not None:
        baked_epoch = _parse_epoch(manifest_item.get("baked_at"))
        if baked_epoch is None:
            return True
        now = time.time() if now_epoch is None else float(now_epoch)
        if (now - baked_epoch) > float(ttl_sec):
            return True
    return False


def apply_wait_switch_to_route(
    route_decision: Mapping[str, Any],
    wait_result: WaitSwitchResult,
) -> dict[str, Any]:
    """Return a non-mutated route decision copy escalated to ``thinking`` if needed."""
    updated = dict(route_decision)
    updated["wait_switch"] = {
        "should_wait": wait_result.should_wait,
        "mode": wait_result.mode,
        "reasons": list(wait_result.reasons),
    }
    if wait_result.should_wait:
        updated["route"] = "thinking"
        updated["bypass_reflex"] = True
    return updated
