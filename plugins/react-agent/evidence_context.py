"""Stdlib-only evidence, provenance, temporal, and relation-rule layer for plugins/react-agent.

This module is intentionally self-contained (stdlib only, no relative imports) so
``tools.py`` can lazy-load it by file path without modifying resident bot loader lists.
"""

from __future__ import annotations

import collections
import datetime as dt
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Precision = Literal["year", "month", "day", "datetime"]
TimeCompare = Literal["before_or_equal", "after", "overlap", "unknown"]
OriginKind = Literal["explicit", "explicit_both", "inferred", "body_link"]
InferredType = Literal["inverse", "transitive", "symmetric", "parent_rollup"]

DEFAULT_MAX_DEPTH = 2
MAX_ALLOWED_DEPTH = 3
DEFAULT_MAX_RELATIONS = 20
MAX_ALLOWED_RELATIONS = 50
DEFAULT_MAX_SOURCES = 5
RULES_FILENAME = "okfkb-relations.yaml"

_PRECISION_ORDER: dict[Precision, int] = {
    "year": 0,
    "month": 1,
    "day": 2,
    "datetime": 3,
}
_PRECISION_LABEL_JA: dict[Precision, str] = {
    "year": "年",
    "month": "月",
    "day": "日",
    "datetime": "日時",
}
_INFERRED_LABEL_JA: dict[InferredType, str] = {
    "inverse": "逆関係",
    "symmetric": "対称",
    "transitive": "推移",
    "parent_rollup": "親包含",
}

_YEAR_RE = re.compile(r"^(\d{4})$")
_MONTH_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_DAY_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
_DATETIME_RE = re.compile(
    r"^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])[T ]"
    r"([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d)(?:\.(\d+))?)?"
    r"(Z|[+-][01]\d:[0-5]\d)?$"
)
_EXTERNAL_URL_RE = re.compile(r"^(?:https?://|mailto:)", re.IGNORECASE)
_STUB_KEY_RE = re.compile(r"[\s_]+")


@dataclass(frozen=True)
class TemporalValue:
    """Parsed temporal literal preserving its original precision without implicit completion."""

    raw: str
    precision: Precision
    year: int
    month: int | None = None
    day: int | None = None
    iso_comparable: str = ""


@dataclass(frozen=True)
class SourceRecord:
    """A source entry from concept frontmatter ``sources``."""

    source_id: str
    resource: str = ""
    title: str = ""
    kind: str = ""
    issued: str = ""
    retrieved: str = ""
    via: str = ""


@dataclass(frozen=True)
class ConceptProvenance:
    """Provenance and temporal metadata extracted from a concept's frontmatter."""

    concept_id: str
    rel_path: str
    basis: str = ""
    generated_at: TemporalValue | None = None
    generated_by: str = ""
    verified_at: TemporalValue | None = None
    verified_by: str = ""
    recorded_at: TemporalValue | None = None
    event_at: TemporalValue | None = None
    sources: tuple[SourceRecord, ...] = ()
    needs_reaudit: bool = False
    flag_domain_conflict: bool = False


@dataclass(frozen=True)
class ExplicitRelation:
    """An explicit relation declared in a concept's frontmatter ``relations`` list."""

    src: str
    rel: str
    canonical_rel: str
    dst: str
    raw_target: str
    dst_is_stub: bool
    event_at: TemporalValue | None
    event_at_inherited: bool
    evidence_ref: str


@dataclass(frozen=True)
class RelationRule:
    """One relation definition loaded from ``okfkb-relations.yaml``."""

    name: str
    description: str = ""
    parent: str | None = None
    inverse: str | None = None
    transitive: bool = False
    symmetric: bool = False
    aliases: tuple[str, ...] = ()
    ancestors: tuple[str, ...] = ()
    disabled_for_inference: bool = False
    disable_reason: str = ""


@dataclass(frozen=True)
class RuleLoadReport:
    """Outcome of parsing and validating ``okfkb-relations.yaml``."""

    path: str | None
    loaded: bool
    rules: dict[str, RelationRule]
    alias_to_canonical: dict[str, str]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PathStep:
    """One hop in an explicit or inferred relation path."""

    src: str
    rel: str
    dst: str
    evidence_ref: str
    event_at: TemporalValue | None = None


@dataclass(frozen=True)
class ExpandedRelation:
    """A resolved relation edge with explicit/inferred/body_link provenance."""

    src: str
    dst: str
    dst_title: str
    dst_is_stub: bool
    rel: str
    source_relation: str
    origin: OriginKind
    inferred_type: InferredType | None = None
    path: tuple[PathStep, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    event_at: TemporalValue | None = None
    time_match: TimeCompare = "unknown"
    parent_chain: tuple[str, ...] = ()


@dataclass(frozen=True)
class StubReference:
    """Uncreated target referenced by frontmatter ``relations`` (never mixed with real entities)."""

    stub_key: str
    raw_targets: tuple[str, ...]
    referrers: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True)
class EvidenceContextResult:
    """Structured result of querying provenance, temporal status, and relations for one concept."""

    concept_id: str
    found: bool
    provenance: ConceptProvenance | None
    explicit_relations: tuple[ExpandedRelation, ...]
    inferred_relations: tuple[ExpandedRelation, ...]
    body_links: tuple[ExpandedRelation, ...]
    stub_references: tuple[StubReference, ...]
    omitted_explicit: int = 0
    omitted_inferred: int = 0
    omitted_body_links: int = 0
    rule_warnings: tuple[str, ...] = ()
    as_of: str | None = None
    event_as_of: str | None = None
    recorded_time_match: TimeCompare = "unknown"
    event_time_match: TimeCompare = "unknown"


# ---------------------------------------------------------------------------
# Temporal parsing and 3-valued precision comparison
# ---------------------------------------------------------------------------


def _unquote(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        inner = s[1:-1]
        if s[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        else:
            inner = inner.replace("''", "'")
        return inner
    return s


def _strip_yaml_comment(line: str) -> str:
    """Strip inline ``# ...`` comments only outside quotes and preceded by whitespace."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "#":
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line


def _is_null_scalar(val: str) -> bool:
    return val.strip().lower() in ("", "null", "~", "none")


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    s = _unquote(str(val or "")).strip().lower()
    return s in ("true", "yes", "on", "1")


def _parse_inline_list(raw: str) -> list[str]:
    text = raw.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return []
    inner = text[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            buf.append(ch)
            continue
        if in_single:
            if ch == "'":
                in_single = False
            buf.append(ch)
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == "'":
            in_single = True
            buf.append(ch)
        elif ch == ",":
            item = _unquote("".join(buf).strip())
            if item:
                items.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = _unquote("".join(buf).strip())
    if tail:
        items.append(tail)
    return items


def _parse_inline_mapping(raw: str) -> dict[str, str]:
    text = raw.strip()
    if not (text.startswith("{") and text.endswith("}")):
        return {}
    inner = text[1:-1].strip()
    if not inner:
        return {}
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            buf.append(ch)
            continue
        if in_single:
            if ch == "'":
                in_single = False
            buf.append(ch)
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == "'":
            in_single = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    result: dict[str, str] = {}
    for part in parts:
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        key = _unquote(k).strip()
        val = _unquote(v).strip()
        if key:
            result[key] = val
    return result


def parse_temporal(raw: Any) -> TemporalValue | None:
    """Parse a year / month / day / ISO-8601 datetime literal without implicit completion."""
    if raw is None:
        return None
    if isinstance(raw, TemporalValue):
        return raw
    s = _unquote(str(raw)).strip()
    if _is_null_scalar(s):
        return None

    m = _YEAR_RE.match(s)
    if m:
        year = int(m.group(1))
        return TemporalValue(raw=s, precision="year", year=year)

    m = _MONTH_RE.match(s)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        return TemporalValue(raw=s, precision="month", year=year, month=month)

    m = _DAY_RE.match(s)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dt.date(year, month, day)
        except ValueError:
            return None
        return TemporalValue(raw=s, precision="day", year=year, month=month, day=day)

    if _DATETIME_RE.match(s):
        normalized = s[:-1] + "+00:00" if s.endswith("Z") else s
        try:
            parsed = dt.datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is not None:
            utc_dt = parsed.astimezone(dt.UTC)
            iso_cmp = utc_dt.isoformat()
        else:
            iso_cmp = parsed.isoformat()
        return TemporalValue(
            raw=s,
            precision="datetime",
            year=parsed.year,
            month=parsed.month,
            day=parsed.day,
            iso_comparable=iso_cmp,
        )

    return None


def _parse_iso_for_compare(tv: TemporalValue) -> dt.datetime | None:
    if not tv.iso_comparable:
        return None
    try:
        return dt.datetime.fromisoformat(tv.iso_comparable)
    except ValueError:
        return None


def compare_temporal_as_of(value: TemporalValue | None, target: TemporalValue) -> TimeCompare:
    """Compare ``value`` against ``target`` using the coarser precision (3-valued + unknown)."""
    if value is None:
        return "unknown"

    v_ord = _PRECISION_ORDER[value.precision]
    t_ord = _PRECISION_ORDER[target.precision]
    cmp_ord = min(v_ord, t_ord)

    if cmp_ord == 0:
        lhs: Any = (value.year,)
        rhs: Any = (target.year,)
    elif cmp_ord == 1:
        lhs = (value.year, value.month or 0)
        rhs = (target.year, target.month or 0)
    elif cmp_ord == 2:
        lhs = (value.year, value.month or 0, value.day or 0)
        rhs = (target.year, target.month or 0, target.day or 0)
    else:
        dt_v = _parse_iso_for_compare(value)
        dt_t = _parse_iso_for_compare(target)
        if dt_v is None or dt_t is None:
            return "unknown"
        if (dt_v.tzinfo is None) != (dt_t.tzinfo is None):
            lhs = dt_v.replace(tzinfo=None)
            rhs = dt_t.replace(tzinfo=None)
        else:
            lhs = dt_v
            rhs = dt_t

    if lhs < rhs:
        return "before_or_equal"
    if lhs > rhs:
        return "after"
    if v_ord < t_ord:
        return "overlap"
    return "before_or_equal"


def _combine_time_match(a: TimeCompare, b: TimeCompare) -> TimeCompare:
    """Combine two time matches conservatively: ``unknown`` > ``overlap`` > ``before_or_equal``."""
    if a == "after" or b == "after":
        return "after"
    if a == "unknown" or b == "unknown":
        return "unknown"
    if a == "overlap" or b == "overlap":
        return "overlap"
    return "before_or_equal"


def _temporal_sort_key(tv: TemporalValue | None) -> tuple[int, int, int, str]:
    if tv is None:
        return (0, 0, 0, "")
    return (tv.year, tv.month or 0, tv.day or 0, tv.iso_comparable or tv.raw)


def normalize_target_ref(raw_target: str) -> tuple[str, bool]:
    """Normalize a relation ``target`` string.

    Returns ``(normalized_id_or_url, is_external_url)``.
    """
    cleaned = _unquote(str(raw_target or "")).strip()
    if not cleaned:
        return "", False
    if _EXTERNAL_URL_RE.match(cleaned):
        return cleaned, True
    if "#" in cleaned:
        cleaned = cleaned.split("#", 1)[0].strip()
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if cleaned.startswith("concepts/"):
        cleaned = cleaned[len("concepts/") :]
    if cleaned.endswith(".md"):
        cleaned = cleaned[:-3]
    return cleaned.strip(), False


def _stub_key_from_target(cleaned: str) -> str:
    return _STUB_KEY_RE.sub("-", cleaned.casefold()).strip("-")


# ---------------------------------------------------------------------------
# Frontmatter subset parser
# ---------------------------------------------------------------------------


def _extract_frontmatter_lines(text: str) -> list[str]:
    if not text.startswith("---"):
        return []
    first_nl = text.find("\n")
    if first_nl == -1:
        return []
    if text[:first_nl].strip() != "---":
        return []
    body_start = first_nl + 1
    lines = text[body_start:].splitlines()
    fm_lines: list[str] = []
    found_end = False
    for line in lines:
        if line.strip() == "---":
            found_end = True
            break
        fm_lines.append(line)
    return fm_lines if found_end else []


def _split_top_level_blocks(fm_lines: list[str]) -> list[tuple[str, str, list[str]]]:
    """Group frontmatter lines into ``(key, inline_value, indented_child_lines)``."""
    blocks: list[tuple[str, str, list[str]]] = []
    cur_key: str | None = None
    cur_val = ""
    cur_children: list[str] = []

    for raw_line in fm_lines:
        stripped_comment = _strip_yaml_comment(raw_line)
        if not stripped_comment.strip():
            continue
        indent = len(stripped_comment) - len(stripped_comment.lstrip(" "))
        if indent == 0:
            if ":" not in stripped_comment:
                continue
            if cur_key is not None:
                blocks.append((cur_key, cur_val, cur_children))
            k, v = stripped_comment.split(":", 1)
            cur_key = _unquote(k).strip()
            cur_val = v.strip()
            cur_children = []
        else:
            if cur_key is not None:
                cur_children.append(stripped_comment)

    if cur_key is not None:
        blocks.append((cur_key, cur_val, cur_children))
    return blocks


def _parse_indented_mapping(lines: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in lines:
        s = line.strip()
        if not s or ":" not in s:
            continue
        k, v = s.split(":", 1)
        key = _unquote(k).strip()
        val = _unquote(v).strip()
        if key:
            out[key] = "" if _is_null_scalar(val) else val
    return out


def _parse_indented_list(lines: list[str]) -> list[dict[str, str] | str]:
    items: list[dict[str, str] | str] = []
    cur_dict: dict[str, str] | None = None

    for line in lines:
        stripped = line.lstrip(" ")
        if not stripped:
            continue
        if stripped.startswith("- "):
            if cur_dict is not None:
                items.append(cur_dict)
                cur_dict = None
            rest = stripped[2:].strip()
            if rest.startswith("{") and rest.endswith("}"):
                items.append(_parse_inline_mapping(rest))
            elif ":" in rest and not _EXTERNAL_URL_RE.match(_unquote(rest)):
                k, v = rest.split(":", 1)
                key = _unquote(k).strip()
                val = _unquote(v).strip()
                cur_dict = {key: "" if _is_null_scalar(val) else val}
            else:
                val = _unquote(rest).strip()
                if not _is_null_scalar(val):
                    items.append(val)
        elif stripped == "-":
            if cur_dict is not None:
                items.append(cur_dict)
            cur_dict = {}
        elif cur_dict is not None and ":" in stripped:
            k, v = stripped.split(":", 1)
            key = _unquote(k).strip()
            val = _unquote(v).strip()
            if key:
                cur_dict[key] = "" if _is_null_scalar(val) else val

    if cur_dict is not None:
        items.append(cur_dict)
    return items


def parse_evidence_frontmatter(text: str) -> dict[str, Any]:
    """Parse evidence/temporal/relation subset of YAML frontmatter (stdlib only).

    Unknown keys are ignored for forward compatibility.
    ``sources[].x-okfkb-issued`` is preserved inside ``sources`` and never copied to ``event_at``.
    """
    fm_lines = _extract_frontmatter_lines(text)
    if not fm_lines:
        return {}

    result: dict[str, Any] = {}
    for key, inline_val, children in _split_top_level_blocks(fm_lines):
        if key == "basis":
            val = _unquote(inline_val).strip()
            if not _is_null_scalar(val):
                result["basis"] = val
        elif key == "event_at":
            val = _unquote(inline_val).strip()
            result["event_at"] = None if _is_null_scalar(val) else val
        elif key == "generated":
            if inline_val and not _is_null_scalar(inline_val):
                if inline_val.startswith("{") and inline_val.endswith("}"):
                    mp = _parse_inline_mapping(inline_val)
                    result["generated"] = {"at": mp.get("at", ""), "by": mp.get("by", "")}
                else:
                    result["generated"] = {"at": _unquote(inline_val).strip(), "by": ""}
            elif children:
                mp = _parse_indented_mapping(children)
                result["generated"] = {"at": mp.get("at", ""), "by": mp.get("by", "")}
        elif key == "verified":
            entries: list[dict[str, str]] = []
            if inline_val and not _is_null_scalar(inline_val):
                if inline_val.startswith("[") and inline_val.endswith("]"):
                    for item in _parse_inline_list(inline_val):
                        if item:
                            entries.append({"at": item, "by": ""})
                elif inline_val.startswith("{") and inline_val.endswith("}"):
                    mp = _parse_inline_mapping(inline_val)
                    entries.append({"at": mp.get("at", ""), "by": mp.get("by", "")})
                else:
                    entries.append({"at": _unquote(inline_val).strip(), "by": ""})
            elif children:
                for raw_item in _parse_indented_list(children):
                    if isinstance(raw_item, dict):
                        entries.append({"at": raw_item.get("at", ""), "by": raw_item.get("by", "")})
                    elif raw_item:
                        entries.append({"at": raw_item, "by": ""})
            if entries:
                result["verified"] = entries
        elif key == "x-okfkb-verified-at":
            val = _unquote(inline_val).strip()
            if not _is_null_scalar(val):
                result["x-okfkb-verified-at"] = val
        elif key == "sources":
            src_entries: list[dict[str, str]] = []
            if inline_val and inline_val.startswith("[") and inline_val.endswith("]"):
                for item in _parse_inline_list(inline_val):
                    if item:
                        src_entries.append({"id": item, "resource": item})
            elif children:
                for raw_item in _parse_indented_list(children):
                    if isinstance(raw_item, dict):
                        src_entries.append(raw_item)
                    elif raw_item:
                        src_entries.append({"id": raw_item, "resource": raw_item})
            result["sources"] = src_entries
        elif key == "relations":
            rel_entries: list[dict[str, str]] = []
            if children:
                for raw_item in _parse_indented_list(children):
                    if not isinstance(raw_item, dict):
                        continue
                    rel_name = str(raw_item.get("rel") or "").strip()
                    target = str(raw_item.get("target") or "").strip()
                    if not rel_name or not target:
                        continue
                    ev_at = str(raw_item.get("event_at") or "").strip()
                    rel_entries.append(
                        {
                            "rel": rel_name,
                            "target": target,
                            "event_at": ev_at if ev_at and not _is_null_scalar(ev_at) else "",
                        }
                    )
            result["relations"] = rel_entries
        elif key in ("x-okfkb-needs-reaudit", "needs_reaudit"):
            norm = _unquote(inline_val).strip().casefold()
            if children:
                result["needs_reaudit"] = bool(result.get("needs_reaudit")) or bool(_parse_indented_list(children))
            elif norm not in ("", "false", "0", "no", "null", "~", "[]"):
                result["needs_reaudit"] = True
            else:
                result.setdefault("needs_reaudit", False)
        elif key in ("flag_domain_conflict", "x-okfkb-domain-conflict"):
            norm = _unquote(inline_val).strip().casefold()
            if norm not in ("", "false", "0", "no", "null", "~"):
                result["flag_domain_conflict"] = True
            else:
                result.setdefault("flag_domain_conflict", False)

    return result


def _parse_fto_frontmatter(text: str) -> dict[str, Any]:
    """Extract minimal keys (``type``, ``tags``, ``title``, ``description``) for FTO checking."""
    fm_lines = _extract_frontmatter_lines(text)
    if not fm_lines:
        return {}
    out: dict[str, Any] = {}
    for key, inline_val, children in _split_top_level_blocks(fm_lines):
        if key not in ("type", "tags", "title", "description"):
            continue
        if key == "tags":
            if inline_val.startswith("[") and inline_val.endswith("]"):
                out["tags"] = _parse_inline_list(inline_val)
            elif children:
                items: list[str] = []
                for line in children:
                    s = line.strip()
                    if s.startswith("- "):
                        items.append(_unquote(s[2:].strip()))
                out["tags"] = items
            else:
                out["tags"] = _unquote(inline_val).strip()
        else:
            out[key] = _unquote(inline_val).strip()
    return out


# ---------------------------------------------------------------------------
# Relation rules parser & fail-closed validator
# ---------------------------------------------------------------------------


def load_relation_rules(kb_root: Path) -> RuleLoadReport:
    """Parse and validate ``<kb_root>/okfkb-relations.yaml`` (fail-closed for inference)."""
    rules_path = Path(kb_root) / RULES_FILENAME
    if not rules_path.is_file():
        return RuleLoadReport(path=None, loaded=False, rules={}, alias_to_canonical={}, warnings=())

    try:
        raw_text = rules_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return RuleLoadReport(
            path=str(rules_path),
            loaded=False,
            rules={},
            alias_to_canonical={},
            warnings=(f"規則ファイルの読み込みに失敗しました: {exc}",),
        )

    raw_defs: dict[str, dict[str, Any]] = {}
    in_relations = False
    cur_name: str | None = None
    in_aliases_list = False

    for raw_line in raw_text.splitlines():
        line = _strip_yaml_comment(raw_line)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if indent == 0:
            in_aliases_list = False
            cur_name = None
            if stripped.startswith("relations:"):
                in_relations = True
            else:
                in_relations = False
            continue

        if not in_relations:
            continue

        if indent == 2 and stripped.endswith(":"):
            in_aliases_list = False
            name = _unquote(stripped[:-1]).strip()
            if name:
                cur_name = name
                raw_defs.setdefault(cur_name, {"aliases": []})
            continue

        if cur_name is None:
            continue

        entry = raw_defs[cur_name]
        if in_aliases_list and stripped.startswith("- "):
            alias_val = _unquote(stripped[2:].strip())
            if alias_val:
                entry["aliases"].append(alias_val)
            continue

        if ":" not in stripped:
            continue
        in_aliases_list = False
        k, v = stripped.split(":", 1)
        key = _unquote(k).strip()
        val = v.strip()

        if key == "description":
            entry["description"] = _unquote(val).strip()
        elif key == "parent":
            if val.startswith("[") and val.endswith("]"):
                entry["parent_multi"] = _parse_inline_list(val)
            else:
                uval = _unquote(val).strip()
                entry["parent"] = None if _is_null_scalar(uval) else uval
        elif key == "inverse":
            uval = _unquote(val).strip()
            entry["inverse"] = None if _is_null_scalar(uval) else uval
        elif key == "transitive":
            entry["transitive"] = _parse_bool(val)
        elif key == "symmetric":
            entry["symmetric"] = _parse_bool(val)
        elif key == "aliases":
            if val.startswith("[") and val.endswith("]"):
                entry["aliases"].extend(_parse_inline_list(val))
            elif not val:
                in_aliases_list = True
            else:
                uval = _unquote(val).strip()
                if uval:
                    entry["aliases"].append(uval)

    warnings: list[str] = []
    disabled: dict[str, str] = {}
    parents: dict[str, str | None] = {}

    # 1. Check multi-parent and undefined parent.
    for name, entry in raw_defs.items():
        if "parent_multi" in entry:
            parents[name] = None
            disabled[name] = "複数親の指定は許可されません（単一親ツリーのみ）"
            warnings.append(f"規則 '{name}': 複数親が指定されたため推論を無効化しました。")
        else:
            p = entry.get("parent")
            if p is not None and p not in raw_defs:
                warnings.append(f"規則 '{name}': 未定義の親 '{p}' を参照しているため継承をスキップしました。")
                parents[name] = None
            else:
                parents[name] = p

    # 2. Detect parent cycles via DFS.
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    cycle_nodes: set[str] = set()

    def _dfs_cycle(node: str, stack: list[str]) -> None:
        st = state.get(node, 0)
        if st == 2:
            return
        if st == 1:
            idx = stack.index(node)
            for cn in stack[idx:]:
                cycle_nodes.add(cn)
            return
        state[node] = 1
        stack.append(node)
        p = parents.get(node)
        if p is not None and p in raw_defs:
            _dfs_cycle(p, stack)
        stack.pop()
        state[node] = 2

    for name in sorted(raw_defs):
        if state.get(name, 0) == 0:
            _dfs_cycle(name, [])

    if cycle_nodes:
        # Also disable descendants of cycle nodes.
        changed = True
        affected = set(cycle_nodes)
        while changed:
            changed = False
            for name, p in parents.items():
                if name not in affected and p in affected:
                    affected.add(name)
                    changed = True
        for name in sorted(affected):
            if name not in disabled:
                disabled[name] = "親子関係の循環を検出"
                warnings.append(f"規則 '{name}': 親子関係の循環を検出したため推論を無効化しました。")

    # 3. Compute ancestors and single-parent inheritance (root -> child).
    ancestors_map: dict[str, tuple[str, ...]] = {}
    effective_transitive: dict[str, bool] = {}
    effective_symmetric: dict[str, bool] = {}
    effective_inverse: dict[str, str | None] = {}

    def _resolve_chain(name: str) -> None:
        if name in ancestors_map:
            return
        entry = raw_defs[name]
        p = parents.get(name)
        if name in cycle_nodes or p is None or p not in raw_defs:
            ancestors_map[name] = ()
            effective_transitive[name] = bool(entry.get("transitive", False))
            effective_symmetric[name] = bool(entry.get("symmetric", False))
            effective_inverse[name] = entry.get("inverse")
            return
        _resolve_chain(p)
        ancestors_map[name] = (p,) + ancestors_map[p]
        effective_transitive[name] = bool(entry["transitive"]) if "transitive" in entry else effective_transitive[p]
        effective_symmetric[name] = bool(entry["symmetric"]) if "symmetric" in entry else effective_symmetric[p]
        effective_inverse[name] = entry["inverse"] if "inverse" in entry else effective_inverse[p]

    for name in sorted(raw_defs):
        _resolve_chain(name)

    # 4. Symmetric + inverse conflict.
    for name in sorted(raw_defs):
        if effective_symmetric[name] and effective_inverse[name] not in (None, name):
            inv = effective_inverse[name]
            reason = f"symmetric=true と別名 inverse='{inv}' が競合"
            disabled[name] = reason
            warnings.append(f"規則 '{name}': {reason}しているため推論を無効化しました。")

    # 5. Inverse asymmetry conflict.
    for name in sorted(raw_defs):
        inv = effective_inverse[name]
        if inv is None or inv == name or inv not in raw_defs:
            continue
        other_inv = effective_inverse[inv]
        if other_inv is not None and other_inv != name:
            reason_a = f"inverse='{inv}' の逆側が '{other_inv}' で非対称矛盾"
            reason_b = f"inverse='{other_inv}' が '{name}' の inverse='{inv}' と非対称矛盾"
            if name not in disabled:
                disabled[name] = reason_a
                warnings.append(f"規則 '{name}': {reason_a}しているため推論を無効化しました。")
            if inv not in disabled:
                disabled[inv] = reason_b
                warnings.append(f"規則 '{inv}': {reason_b}しているため推論を無効化しました。")

    # 6. Alias resolution with collision exclusion.
    alias_candidates: dict[str, list[str]] = collections.defaultdict(list)
    for name in sorted(raw_defs):
        for alias in raw_defs[name].get("aliases", []):
            if alias == name:
                continue
            alias_candidates[alias].append(name)

    alias_to_canonical: dict[str, str] = {}
    for alias, owners in sorted(alias_candidates.items()):
        if alias in raw_defs:
            warnings.append(f"エイリアス '{alias}' は正規関係名と衝突するため除外しました。")
            continue
        unique_owners = sorted(set(owners))
        if len(unique_owners) > 1:
            warnings.append(f"エイリアス '{alias}' が複数規則 ({', '.join(unique_owners)}) で衝突するため除外しました。")
            continue
        alias_to_canonical[alias] = unique_owners[0]

    rules: dict[str, RelationRule] = {}
    for name in sorted(raw_defs):
        entry = raw_defs[name]
        rules[name] = RelationRule(
            name=name,
            description=str(entry.get("description") or ""),
            parent=parents.get(name),
            inverse=effective_inverse[name],
            transitive=effective_transitive[name],
            symmetric=effective_symmetric[name],
            aliases=tuple(dict.fromkeys(entry.get("aliases", []))),
            ancestors=ancestors_map[name],
            disabled_for_inference=name in disabled,
            disable_reason=disabled.get(name, ""),
        )

    return RuleLoadReport(
        path=str(rules_path),
        loaded=True,
        rules=rules,
        alias_to_canonical=alias_to_canonical,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# EvidenceContextIndex
# ---------------------------------------------------------------------------


def _build_provenance(concept_id: str, concept: dict[str, Any], fm: dict[str, Any], kb_root: Path) -> ConceptProvenance:
    abs_path_raw = str(concept.get("abs_path") or "")
    rel_path = f"concepts/{concept_id}.md"
    if abs_path_raw:
        try:
            rel_path = Path(abs_path_raw).resolve().relative_to(kb_root.resolve()).as_posix()
        except ValueError:
            rel_path = f"concepts/{concept_id}.md"

    basis = str(fm.get("basis") or "").strip()

    gen_raw = fm.get("generated")
    gen_at: TemporalValue | None = None
    gen_by = ""
    if isinstance(gen_raw, dict):
        gen_at = parse_temporal(gen_raw.get("at"))
        gen_by = str(gen_raw.get("by") or "").strip()

    ver_at: TemporalValue | None = None
    ver_by = ""
    ver_raw = fm.get("verified")
    if isinstance(ver_raw, list) and ver_raw:
        best_key: tuple[int, int, int, str] = (0, 0, 0, "")
        for item in ver_raw:
            if not isinstance(item, dict):
                continue
            tv = parse_temporal(item.get("at"))
            if tv is None:
                continue
            key = _temporal_sort_key(tv)
            if ver_at is None or key >= best_key:
                ver_at = tv
                ver_by = str(item.get("by") or "").strip()
                best_key = key
    if ver_at is None and fm.get("x-okfkb-verified-at"):
        ver_at = parse_temporal(fm.get("x-okfkb-verified-at"))

    recorded_at = ver_at if ver_at is not None else gen_at
    event_at = parse_temporal(fm.get("event_at"))

    sources_list: list[SourceRecord] = []
    for raw_src in fm.get("sources") or []:
        if not isinstance(raw_src, dict):
            continue
        resource = str(raw_src.get("resource") or "").strip()
        src_id = str(raw_src.get("id") or "").strip() or resource
        if not src_id:
            continue
        sources_list.append(
            SourceRecord(
                source_id=src_id,
                resource=resource,
                title=str(raw_src.get("title") or "").strip(),
                kind=str(raw_src.get("x-okfkb-kind") or "").strip(),
                issued=str(raw_src.get("x-okfkb-issued") or "").strip(),
                retrieved=str(raw_src.get("x-okfkb-retrieved") or "").strip(),
                via=str(raw_src.get("x-okfkb-via") or "").strip(),
            )
        )

    return ConceptProvenance(
        concept_id=concept_id,
        rel_path=rel_path,
        basis=basis,
        generated_at=gen_at,
        generated_by=gen_by,
        verified_at=ver_at,
        verified_by=ver_by,
        recorded_at=recorded_at,
        event_at=event_at,
        sources=tuple(sources_list),
        needs_reaudit=bool(fm.get("needs_reaudit") or concept.get("needs_reaudit")),
        flag_domain_conflict=bool(fm.get("flag_domain_conflict") or concept.get("flag_domain_conflict")),
    )


class EvidenceContextIndex:
    """In-memory index of concept provenance, temporal literals, explicit relations, and stubs."""

    def __init__(
        self,
        kb_root: Path,
        concepts: dict[str, dict[str, Any]],
        edges: list[dict[str, str]],
        *,
        exclude_fto: bool = True,
        fto_checker: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.kb_root = Path(kb_root).expanduser().resolve()
        self._concepts = concepts
        self._exclude_fto = exclude_fto
        self._fto_checker = fto_checker

        self.rule_report: RuleLoadReport = load_relation_rules(self.kb_root)
        self._rules = self.rule_report.rules
        self._alias_map = self.rule_report.alias_to_canonical

        # Collect excluded FTO/patent concept stems so relations pointing to them are dropped completely.
        self._excluded_fto_ids: set[str] = set()
        if exclude_fto and fto_checker is not None:
            concepts_dir = self.kb_root / "concepts"
            if concepts_dir.is_dir():
                for md_path in sorted(concepts_dir.glob("*.md")):
                    stem = md_path.stem
                    if stem in concepts:
                        continue
                    try:
                        txt = md_path.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    fto_fm = _parse_fto_frontmatter(txt)
                    if fto_checker(stem, fto_fm):
                        self._excluded_fto_ids.add(stem)

        self._provenance: dict[str, ConceptProvenance] = {}
        self._explicit_by_src: dict[str, list[ExplicitRelation]] = collections.defaultdict(list)
        self._explicit_by_dst: dict[str, list[ExplicitRelation]] = collections.defaultdict(list)
        self._stub_meta: dict[str, dict[str, Any]] = {}

        # Scan all loaded (non-excluded) concepts.
        for cid in sorted(concepts):
            concept = concepts[cid]
            abs_path = Path(str(concept.get("abs_path") or ""))
            fm: dict[str, Any] = {}
            if abs_path.is_file():
                try:
                    raw_md = abs_path.read_text(encoding="utf-8", errors="replace")
                    fm = parse_evidence_frontmatter(raw_md)
                except OSError:
                    fm = {}
            prov = _build_provenance(cid, concept, fm, self.kb_root)
            self._provenance[cid] = prov

            for entry in fm.get("relations") or []:
                rel_name = str(entry.get("rel") or "").strip()
                raw_target = str(entry.get("target") or "").strip()
                if not rel_name or not raw_target:
                    continue
                norm_target, is_external = normalize_target_ref(raw_target)
                if not norm_target:
                    continue
                if is_external:
                    # External URLs are outside stub/graph scope (I-7).
                    continue
                if self._is_fto_target(norm_target):
                    # Drop completely: never edge, never stub, no leak.
                    continue

                canonical_rel = self._canonicalize_rel(rel_name)
                rel_ev_raw = str(entry.get("event_at") or "").strip()
                if rel_ev_raw:
                    rel_ev = parse_temporal(rel_ev_raw)
                    ev_inherited = False
                else:
                    rel_ev = prov.event_at
                    ev_inherited = prov.event_at is not None

                if norm_target in concepts:
                    dst = norm_target
                    dst_is_stub = False
                else:
                    dst = _stub_key_from_target(norm_target)
                    if not dst:
                        continue
                    dst_is_stub = True
                    meta = self._stub_meta.setdefault(dst, {"raw_targets": [], "referrers": []})
                    if raw_target not in meta["raw_targets"]:
                        meta["raw_targets"].append(raw_target)
                    meta["referrers"].append((cid, canonical_rel, prov.rel_path))

                exp = ExplicitRelation(
                    src=cid,
                    rel=rel_name,
                    canonical_rel=canonical_rel,
                    dst=dst,
                    raw_target=raw_target,
                    dst_is_stub=dst_is_stub,
                    event_at=rel_ev,
                    event_at_inherited=ev_inherited,
                    evidence_ref=prov.rel_path,
                )
                self._explicit_by_src[cid].append(exp)
                if not dst_is_stub:
                    self._explicit_by_dst[dst].append(exp)

        # Body links from existing toolkit.edges.
        self._body_links_by_src: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
        for edge in edges:
            src = str(edge.get("src") or "")
            dst = str(edge.get("dst") or "")
            if src in concepts and dst in concepts:
                self._body_links_by_src[src].append(edge)

        # Precompute reverse inverse map for active rules: inv_name -> list of rule names S where S.inverse == inv_name.
        self._reverse_inverse_rules: dict[str, list[str]] = collections.defaultdict(list)
        for rname, rule in sorted(self._rules.items()):
            if rule.disabled_for_inference:
                continue
            if rule.inverse and rule.inverse != rname:
                self._reverse_inverse_rules[rule.inverse].append(rname)

    def _is_fto_target(self, norm_target: str) -> bool:
        if not self._exclude_fto:
            return False
        if norm_target in self._excluded_fto_ids:
            return True
        if norm_target in self._concepts:
            return False
        if self._fto_checker is not None:
            return bool(self._fto_checker(norm_target, {}))
        return False

    def _canonicalize_rel(self, rel_name: str) -> str:
        return self._alias_map.get(rel_name, rel_name)

    def _active_rule(self, canonical_rel: str) -> RelationRule | None:
        rule = self._rules.get(canonical_rel)
        if rule is None or rule.disabled_for_inference:
            return None
        return rule

    def _edge_passes_time(
        self,
        edge: ExplicitRelation,
        as_of_tv: TemporalValue | None,
        event_as_of_tv: TemporalValue | None,
    ) -> tuple[bool, TimeCompare]:
        if as_of_tv is not None:
            src_prov = self._provenance.get(edge.src)
            rec_cmp = compare_temporal_as_of(src_prov.recorded_at if src_prov else None, as_of_tv)
            if rec_cmp == "after":
                return False, "after"
        if event_as_of_tv is not None:
            ev_cmp = compare_temporal_as_of(edge.event_at, event_as_of_tv)
            if ev_cmp == "after":
                return False, "after"
            return True, ev_cmp
        return True, "unknown"

    def _dst_title(self, dst: str, raw_target: str, is_stub: bool) -> str:
        if is_stub:
            return raw_target
        concept = self._concepts.get(dst)
        if concept is not None:
            return str(concept.get("title") or dst)
        return dst

    def get_provenance(self, concept_id: str) -> ConceptProvenance | None:
        return self._provenance.get(concept_id)

    def query(
        self,
        concept_id: str,
        *,
        as_of: str | None = None,
        event_as_of: str | None = None,
        relation_filter: str | None = None,
        include_inferred: bool = True,
        include_stubs: bool = False,
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_relations: int = DEFAULT_MAX_RELATIONS,
    ) -> EvidenceContextResult:
        """Query provenance, temporal status, explicit/inferred relations, body links, and stubs."""
        cid = str(concept_id or "").strip()
        if cid.endswith(".md"):
            cid = cid[:-3]

        depth_limit = max(1, min(MAX_ALLOWED_DEPTH, int(max_depth)))
        rel_limit = max(1, min(MAX_ALLOWED_RELATIONS, int(max_relations)))

        if cid not in self._concepts:
            return EvidenceContextResult(
                concept_id=cid,
                found=False,
                provenance=None,
                explicit_relations=(),
                inferred_relations=(),
                body_links=(),
                stub_references=(),
                rule_warnings=self.rule_report.warnings,
                as_of=as_of,
                event_as_of=event_as_of,
            )

        prov = self._provenance[cid]
        as_of_tv = parse_temporal(as_of) if as_of else None
        event_as_of_tv = parse_temporal(event_as_of) if event_as_of else None
        recorded_match: TimeCompare = compare_temporal_as_of(prov.recorded_at, as_of_tv) if as_of_tv is not None else "unknown"
        event_match: TimeCompare = compare_temporal_as_of(prov.event_at, event_as_of_tv) if event_as_of_tv is not None else "unknown"

        filter_canonical: str | None = None
        if relation_filter and str(relation_filter).strip():
            filter_canonical = self._canonicalize_rel(str(relation_filter).strip())

        # Collect stubs referenced by cid (always separated from explicit/inferred/discovered_ids).
        stub_map: dict[str, dict[str, Any]] = {}
        for edge in self._explicit_by_src.get(cid, ()):
            if not edge.dst_is_stub:
                continue
            ok, _tmatch = self._edge_passes_time(edge, as_of_tv, event_as_of_tv)
            if not ok:
                continue
            s_entry = stub_map.setdefault(edge.dst, {"raw_targets": [], "referrers": []})
            if edge.raw_target not in s_entry["raw_targets"]:
                s_entry["raw_targets"].append(edge.raw_target)
            s_entry["referrers"].append((edge.src, edge.canonical_rel, edge.evidence_ref))
        stub_refs = tuple(
            StubReference(
                stub_key=sk,
                raw_targets=tuple(data["raw_targets"]),
                referrers=tuple(data["referrers"]),
            )
            for sk, data in sorted(stub_map.items())
        )

        # Build lookup of incoming explicit edges to cid for explicit_both dedup.
        incoming_by_key: dict[tuple[str, str], list[ExplicitRelation]] = collections.defaultdict(list)
        for in_edge in self._explicit_by_dst.get(cid, ()):
            ok, _tm = self._edge_passes_time(in_edge, as_of_tv, event_as_of_tv)
            if ok:
                incoming_by_key[(in_edge.src, in_edge.canonical_rel)].append(in_edge)

        # 1. Explicit relations from cid.
        explicit_map: dict[tuple[str, str], ExpandedRelation] = {}
        inferred_map: dict[tuple[str, str], ExpandedRelation] = {}

        for edge in self._explicit_by_src.get(cid, ()):
            if edge.dst_is_stub and not include_stubs:
                continue
            ok, tmatch = self._edge_passes_time(edge, as_of_tv, event_as_of_tv)
            if not ok:
                continue

            rule = self._rules.get(edge.canonical_rel)
            ancestors = rule.ancestors if rule is not None else ()

            origin: OriginKind = "explicit"
            ev_refs: list[str] = [edge.evidence_ref]
            if not edge.dst_is_stub:
                active_rule = self._active_rule(edge.canonical_rel)
                reciprocal_rels: list[str] = []
                if active_rule is not None:
                    if active_rule.symmetric:
                        reciprocal_rels.append(edge.canonical_rel)
                    elif active_rule.inverse:
                        reciprocal_rels.append(active_rule.inverse)
                for rev_r in self._reverse_inverse_rules.get(edge.canonical_rel, ()):
                    if rev_r not in reciprocal_rels:
                        reciprocal_rels.append(rev_r)

                for rec_rel in reciprocal_rels:
                    rev_hits = incoming_by_key.get((edge.dst, rec_rel), [])
                    if rev_hits:
                        origin = "explicit_both"
                        for rh in rev_hits:
                            if rh.evidence_ref not in ev_refs:
                                ev_refs.append(rh.evidence_ref)

            step = PathStep(
                src=edge.src,
                rel=edge.canonical_rel,
                dst=edge.dst,
                evidence_ref=edge.evidence_ref,
                event_at=edge.event_at,
            )

            if filter_canonical is not None:
                if edge.canonical_rel == filter_canonical:
                    key = (edge.canonical_rel, edge.dst)
                    explicit_map[key] = ExpandedRelation(
                        src=edge.src,
                        dst=edge.dst,
                        dst_title=self._dst_title(edge.dst, edge.raw_target, edge.dst_is_stub),
                        dst_is_stub=edge.dst_is_stub,
                        rel=edge.canonical_rel,
                        source_relation=edge.rel,
                        origin=origin,
                        inferred_type=None,
                        path=(step,),
                        evidence_refs=tuple(ev_refs),
                        event_at=edge.event_at,
                        time_match=tmatch,
                        parent_chain=ancestors,
                    )
                elif filter_canonical in ancestors and include_inferred:
                    key = (filter_canonical, edge.dst)
                    if key not in explicit_map and key not in inferred_map:
                        inferred_map[key] = ExpandedRelation(
                            src=edge.src,
                            dst=edge.dst,
                            dst_title=self._dst_title(edge.dst, edge.raw_target, edge.dst_is_stub),
                            dst_is_stub=edge.dst_is_stub,
                            rel=filter_canonical,
                            source_relation=edge.rel,
                            origin="inferred",
                            inferred_type="parent_rollup",
                            path=(step,),
                            evidence_refs=tuple(ev_refs),
                            event_at=edge.event_at,
                            time_match=tmatch,
                            parent_chain=ancestors,
                        )
            else:
                key = (edge.canonical_rel, edge.dst)
                explicit_map[key] = ExpandedRelation(
                    src=edge.src,
                    dst=edge.dst,
                    dst_title=self._dst_title(edge.dst, edge.raw_target, edge.dst_is_stub),
                    dst_is_stub=edge.dst_is_stub,
                    rel=edge.canonical_rel,
                    source_relation=edge.rel,
                    origin=origin,
                    inferred_type=None,
                    path=(step,),
                    evidence_refs=tuple(ev_refs),
                    event_at=edge.event_at,
                    time_match=tmatch,
                    parent_chain=ancestors,
                )

        # 2. Inferred relations (symmetric, inverse, transitive).
        if include_inferred:
            # 2a & 2b: symmetric and inverse from incoming edges B --R--> cid.
            for in_edge in self._explicit_by_dst.get(cid, ()):
                ok, tmatch = self._edge_passes_time(in_edge, as_of_tv, event_as_of_tv)
                if not ok:
                    continue
                r_active = self._active_rule(in_edge.canonical_rel)
                step = PathStep(
                    src=in_edge.src,
                    rel=in_edge.canonical_rel,
                    dst=in_edge.dst,
                    evidence_ref=in_edge.evidence_ref,
                    event_at=in_edge.event_at,
                )

                inferred_targets: list[tuple[str, InferredType]] = []
                if r_active is not None and r_active.symmetric:
                    inferred_targets.append((in_edge.canonical_rel, "symmetric"))
                elif r_active is not None and r_active.inverse:
                    inferred_targets.append((r_active.inverse, "inverse"))
                else:
                    for rev_r in self._reverse_inverse_rules.get(in_edge.canonical_rel, ()):
                        inferred_targets.append((rev_r, "inverse"))

                for inf_rel, inf_type in inferred_targets:
                    inf_rule = self._rules.get(inf_rel)
                    inf_anc = inf_rule.ancestors if inf_rule is not None else ()
                    emit_rel = inf_rel
                    emit_type = inf_type
                    if filter_canonical is not None:
                        if inf_rel == filter_canonical:
                            pass
                        elif filter_canonical in inf_anc:
                            emit_rel = filter_canonical
                            emit_type = "parent_rollup"
                        else:
                            continue
                    key = (emit_rel, in_edge.src)
                    if key in explicit_map or key in inferred_map:
                        continue
                    inferred_map[key] = ExpandedRelation(
                        src=cid,
                        dst=in_edge.src,
                        dst_title=self._dst_title(in_edge.src, in_edge.src, False),
                        dst_is_stub=False,
                        rel=emit_rel,
                        source_relation=in_edge.rel,
                        origin="inferred",
                        inferred_type=emit_type,
                        path=(step,),
                        evidence_refs=(in_edge.evidence_ref,),
                        event_at=in_edge.event_at,
                        time_match=tmatch,
                        parent_chain=inf_anc,
                    )

            # 2c: transitive BFS for active transitive rules (bounded, cycle-safe, real nodes only).
            if depth_limit >= 2:
                trans_rules = [r for r in self._rules.values() if not r.disabled_for_inference and r.transitive]
                for tr in sorted(trans_rules, key=lambda x: x.name):
                    if filter_canonical is not None:
                        if tr.name != filter_canonical and filter_canonical not in tr.ancestors:
                            continue
                    # BFS queue: (current_node, depth, path_steps, combined_time_match)
                    visited: set[str] = {cid}
                    queue: collections.deque[tuple[str, int, tuple[PathStep, ...], TimeCompare]] = collections.deque(
                        [(cid, 0, (), "before_or_equal")]
                    )
                    while queue:
                        cur, cur_depth, cur_path, cur_tm = queue.popleft()
                        if cur_depth >= depth_limit:
                            continue
                        for edge in self._explicit_by_src.get(cur, ()):
                            if edge.dst_is_stub:
                                continue
                            e_rule = self._active_rule(edge.canonical_rel)
                            if e_rule is None:
                                continue
                            is_match = edge.canonical_rel == tr.name or (tr.name in e_rule.ancestors and e_rule.transitive)
                            if not is_match:
                                continue
                            ok, e_tm = self._edge_passes_time(edge, as_of_tv, event_as_of_tv)
                            if not ok:
                                continue
                            next_node = edge.dst
                            if next_node in visited:
                                continue
                            visited.add(next_node)
                            step = PathStep(
                                src=edge.src,
                                rel=edge.canonical_rel,
                                dst=edge.dst,
                                evidence_ref=edge.evidence_ref,
                                event_at=edge.event_at,
                            )
                            next_path = cur_path + (step,)
                            next_tm = e_tm if cur_depth == 0 else _combine_time_match(cur_tm, e_tm)
                            if event_as_of_tv is None:
                                next_tm = "unknown"
                            next_depth = cur_depth + 1
                            if next_depth >= 2:
                                emit_rel = tr.name
                                key = (emit_rel, next_node)
                                if key not in explicit_map and key not in inferred_map:
                                    ev_refs = tuple(dict.fromkeys(s.evidence_ref for s in next_path))
                                    inferred_map[key] = ExpandedRelation(
                                        src=cid,
                                        dst=next_node,
                                        dst_title=self._dst_title(next_node, next_node, False),
                                        dst_is_stub=False,
                                        rel=emit_rel,
                                        source_relation=emit_rel,
                                        origin="inferred",
                                        inferred_type="transitive",
                                        path=next_path,
                                        evidence_refs=ev_refs,
                                        event_at=edge.event_at,
                                        time_match=next_tm,
                                        parent_chain=tr.ancestors,
                                    )
                            queue.append((next_node, next_depth, next_path, next_tm))

        # 3. Body links from toolkit.edges.
        body_list: list[ExpandedRelation] = []
        seen_body: set[tuple[str, str]] = set()
        for edge in self._body_links_by_src.get(cid, ()):
            etype = str(edge.get("type") or "related")
            dst = str(edge.get("dst") or "")
            if not dst or dst not in self._concepts:
                continue
            bkey = (etype, dst)
            if bkey in seen_body:
                continue
            seen_body.add(bkey)
            body_list.append(
                ExpandedRelation(
                    src=cid,
                    dst=dst,
                    dst_title=self._dst_title(dst, dst, False),
                    dst_is_stub=False,
                    rel=etype,
                    source_relation=etype,
                    origin="body_link",
                    inferred_type=None,
                    path=(),
                    evidence_refs=(prov.rel_path,),
                    event_at=None,
                    time_match="unknown",
                )
            )

        explicit_sorted = sorted(explicit_map.values(), key=lambda r: (r.rel, r.dst))
        inferred_sorted = sorted(inferred_map.values(), key=lambda r: (r.rel, r.dst))
        body_sorted = sorted(body_list, key=lambda r: (r.rel, r.dst))

        omitted_explicit = max(0, len(explicit_sorted) - rel_limit)
        omitted_inferred = max(0, len(inferred_sorted) - rel_limit)
        omitted_body = max(0, len(body_sorted) - rel_limit)

        return EvidenceContextResult(
            concept_id=cid,
            found=True,
            provenance=prov,
            explicit_relations=tuple(explicit_sorted[:rel_limit]),
            inferred_relations=tuple(inferred_sorted[:rel_limit]),
            body_links=tuple(body_sorted[:rel_limit]),
            stub_references=stub_refs,
            omitted_explicit=omitted_explicit,
            omitted_inferred=omitted_inferred,
            omitted_body_links=omitted_body,
            rule_warnings=self.rule_report.warnings,
            as_of=as_of,
            event_as_of=event_as_of,
            recorded_time_match=recorded_match,
            event_time_match=event_match,
        )


# ---------------------------------------------------------------------------
# Japanese readable formatters
# ---------------------------------------------------------------------------


def _format_temporal_ja(tv: TemporalValue | None, match: TimeCompare = "unknown") -> str:
    if tv is None:
        return "不明（正本に記載なし）"
    prec = _PRECISION_LABEL_JA.get(tv.precision, tv.precision)
    suffix = "（粗精度・期間重複）" if match == "overlap" else ""
    return f"`{tv.raw}`（精度: {prec}）{suffix}"


def _format_recorded_line(prov: ConceptProvenance) -> str:
    parts: list[str] = []
    if prov.verified_at is not None:
        parts.append(f"検証 `{prov.verified_at.raw}`")
    if prov.generated_at is not None:
        parts.append(f"生成 `{prov.generated_at.raw}`")
    if not parts:
        return "記録時刻: 不明（正本に記載なし）"
    return "記録時刻: " + " / ".join(parts)


def _format_source_line(src: SourceRecord) -> str:
    meta: list[str] = []
    if src.issued:
        meta.append(f"発行: {src.issued}")
    if src.retrieved:
        meta.append(f"取得: {src.retrieved}")
    meta_txt = f" ({' / '.join(meta)})" if meta else ""
    res_txt = f" {src.resource}" if src.resource else ""
    return f"- `{src.source_id}`{meta_txt}{res_txt}"


def _format_path_steps(steps: tuple[PathStep, ...]) -> str:
    if not steps:
        return ""
    segs: list[str] = [f"`{steps[0].src}`"]
    for step in steps:
        segs.append(f"--(`{step.rel}`)--> `{step.dst}`")
    return " ".join(segs)


def _format_flag_badges(prov: ConceptProvenance) -> list[str]:
    badges: list[str] = []
    if prov.needs_reaudit:
        badges.append("NEEDS_REAUDIT")
    if prov.flag_domain_conflict:
        badges.append("DOMAIN_CONFLICT")
    return badges


def format_evidence_context_text(
    result: EvidenceContextResult,
    concepts: dict[str, dict[str, Any]],
    *,
    max_sources: int = DEFAULT_MAX_SOURCES,
    include_stubs: bool = False,
) -> str:
    """Format an ``EvidenceContextResult`` as readable Japanese Markdown."""
    if not result.found or result.provenance is None:
        return f"概念 '{result.concept_id}' は見つかりませんでした（または除外対象）。"

    prov = result.provenance
    title = str(concepts.get(result.concept_id, {}).get("title") or result.concept_id)
    lines: list[str] = [f"### 根拠・時間軸コンテキスト: {title} (`{result.concept_id}`)"]

    if prov.needs_reaudit:
        lines.append("- ⚠ 再監査フラグ: NEEDS_REAUDIT（親概念の更新により要再監査）")
    if prov.flag_domain_conflict:
        lines.append("- ⚠ 矛盾フラグ: DOMAIN_CONFLICT（ドメイン制約の矛盾あり）")
    if prov.basis:
        lines.append(f"- 根拠区分: `{prov.basis}`")
    lines.append(f"- {_format_recorded_line(prov)}")
    ev_txt = _format_temporal_ja(prov.event_at, result.event_time_match)
    lines.append(f"- 出来事時刻: {ev_txt}")
    if result.as_of:
        lines.append(f"- 参照時点フィルタ（記録時刻 `as_of`）: `{result.as_of}`（判定: `{result.recorded_time_match}`）")
    if result.event_as_of:
        lines.append(f"- 参照時点フィルタ（出来事時刻 `event_as_of`）: `{result.event_as_of}`（判定: `{result.event_time_match}`）")

    if prov.sources:
        lines.append(f"- 出典（{len(prov.sources)} 件）:")
        for src in prov.sources[:max_sources]:
            lines.append("  " + _format_source_line(src))
        if len(prov.sources) > max_sources:
            lines.append(f"  - …（ほか {len(prov.sources) - max_sources} 件）")
    else:
        lines.append("- 出典: なし")

    # Explicit relations
    lines.append("")
    if result.explicit_relations:
        total_exp = len(result.explicit_relations) + result.omitted_explicit
        lines.append(f"#### 明示関係（正本 YAML 記載: {total_exp} 件）")
        for rel in result.explicit_relations:
            label = "両側明示" if rel.origin == "explicit_both" else "明示"
            ev_meta: list[str] = []
            if rel.event_at is not None:
                ov = "（粗精度・期間重複）" if rel.time_match == "overlap" else ""
                ev_meta.append(f"出来事時刻: `{rel.event_at.raw}`{ov}")
            if rel.evidence_refs:
                ev_meta.append("根拠: " + ", ".join(f"`{r}`" for r in rel.evidence_refs))
            meta_txt = f" [{' / '.join(ev_meta)}]" if ev_meta else ""
            stub_tag = "【未作成stub】 " if rel.dst_is_stub else ""
            lines.append(f"- 【{label}】 {stub_tag}`{rel.rel}` → **{rel.dst_title}** (`{rel.dst}`){meta_txt}")
        if result.omitted_explicit > 0:
            lines.append(f"- …（ほか {result.omitted_explicit} 件）")
    else:
        lines.append("#### 明示関係（正本 YAML 記載）: なし")

    # Inferred relations
    lines.append("")
    if result.inferred_relations:
        total_inf = len(result.inferred_relations) + result.omitted_inferred
        lines.append(f"#### 規則による推論関係（正本未記載・導出: {total_inf} 件）")
        for rel in result.inferred_relations:
            itype_label = _INFERRED_LABEL_JA.get(rel.inferred_type or "inverse", "推論")
            lines.append(f"- 【推論: {itype_label}】 `{rel.rel}` → **{rel.dst_title}** (`{rel.dst}`)")
            path_txt = _format_path_steps(rel.path)
            ev_txt_ref = ", ".join(f"`{r}`" for r in rel.evidence_refs)
            detail_parts: list[str] = []
            if path_txt:
                detail_parts.append(f"経路: {path_txt}")
            if ev_txt_ref:
                detail_parts.append(f"根拠: {ev_txt_ref}")
            if detail_parts:
                lines.append("  " + " / ".join(detail_parts))
        if result.omitted_inferred > 0:
            lines.append(f"- …（ほか {result.omitted_inferred} 件）")
    else:
        lines.append("#### 規則による推論関係: なし")

    # Body links
    lines.append("")
    if result.body_links:
        total_body = len(result.body_links) + result.omitted_body_links
        lines.append(f"#### 本文リンク（Markdown リンク: {total_body} 件）")
        for rel in result.body_links:
            lines.append(f"- 【本文リンク: {rel.rel}】 → **{rel.dst_title}** (`{rel.dst}`)")
        if result.omitted_body_links > 0:
            lines.append(f"- …（ほか {result.omitted_body_links} 件）")
    else:
        lines.append("#### 本文リンク（Markdown リンク）: なし")

    # Stubs (only shown when explicitly requested)
    if include_stubs and result.stub_references:
        lines.append("")
        lines.append(f"#### 未作成の牽引先候補（stub・実体未存在: {len(result.stub_references)} 件）")
        for sref in result.stub_references:
            raw_label = sref.raw_targets[0] if sref.raw_targets else sref.stub_key
            rels = ", ".join(sorted(set(r for _s, r, _e in sref.referrers)))
            evs = ", ".join(sorted(set(f"`{e}`" for _s, _r, e in sref.referrers)))
            lines.append(f"- 【未作成stub】 `{rels}` → `{raw_label}`（参照元: {evs}）")

    if result.rule_warnings:
        lines.append("")
        lines.append("#### 規則検証警告")
        for w in result.rule_warnings:
            lines.append(f"- ⚠ {w}")

    return "\n".join(lines)


def format_concept_provenance_block(
    result: EvidenceContextResult,
    *,
    max_sources: int = 3,
    max_relations: int = 5,
) -> str:
    """Format a compact 3-6 line provenance/temporal block appended inside ``get_concept``."""
    if not result.found or result.provenance is None:
        return ""
    prov = result.provenance
    lines: list[str] = ["### 根拠・時刻メタ"]
    badges = _format_flag_badges(prov)
    if badges:
        lines.append(f"- ⚠ 状態フラグ: {' / '.join(badges)}")
    meta_parts: list[str] = []
    if prov.basis:
        meta_parts.append(f"根拠区分: `{prov.basis}`")
    meta_parts.append(_format_recorded_line(prov))
    meta_parts.append(f"出来事時刻: {_format_temporal_ja(prov.event_at)}")
    lines.append("- " + " / ".join(meta_parts))

    if prov.sources:
        shown = prov.sources[:max_sources]
        src_labels = [f"`{s.source_id}`" for s in shown]
        rem = len(prov.sources) - len(shown)
        suffix = f"（ほか {rem} 件）" if rem > 0 else ""
        lines.append(f"- 出典（{len(prov.sources)} 件）: {', '.join(src_labels)}{suffix}")
    else:
        lines.append("- 出典: なし")

    if result.explicit_relations:
        shown_rels = result.explicit_relations[:max_relations]
        rel_labels = [f"`{r.rel}`→`{r.dst}`" for r in shown_rels]
        rem_r = len(result.explicit_relations) + result.omitted_explicit - len(shown_rels)
        suffix_r = f"（ほか {rem_r} 件）" if rem_r > 0 else ""
        lines.append(f"- 明示関係: {', '.join(rel_labels)}{suffix_r}")
    return "\n".join(lines)


def format_graph_evidence_block(
    results: Sequence[EvidenceContextResult],
    concepts: dict[str, dict[str, Any]],
    *,
    max_relations_per_concept: int = 5,
    max_sources_per_concept: int = 3,
    include_paths: bool = True,
) -> str:
    """Format provenance, temporal info, and explicit/inferred relations for graph-map views."""
    blocks: list[str] = []
    for res in results:
        if not res.found or res.provenance is None:
            continue
        prov = res.provenance
        title = str(concepts.get(res.concept_id, {}).get("title") or res.concept_id)
        lines: list[str] = [f"### {title} (`{res.concept_id}`)"]
        badges = _format_flag_badges(prov)
        if badges:
            lines.append(f"- ⚠ 状態フラグ: {' / '.join(badges)}")
        meta: list[str] = []
        if prov.basis:
            meta.append(f"根拠区分: `{prov.basis}`")
        meta.append(_format_recorded_line(prov))
        meta.append(f"出来事時刻: {_format_temporal_ja(prov.event_at)}")
        lines.append("- " + " / ".join(meta))

        if prov.sources:
            lines.append(f"- 出典（{len(prov.sources)} 件）:")
            for src in prov.sources[:max_sources_per_concept]:
                lines.append("  " + _format_source_line(src))
            if len(prov.sources) > max_sources_per_concept:
                lines.append(f"  - …（ほか {len(prov.sources) - max_sources_per_concept} 件）")
        else:
            lines.append("- 出典: なし")

        combined_rels = list(res.explicit_relations) + list(res.inferred_relations)
        if combined_rels:
            shown = combined_rels[:max_relations_per_concept]
            for rel in shown:
                if rel.origin == "inferred":
                    lbl = f"推論: {_INFERRED_LABEL_JA.get(rel.inferred_type or 'inverse', '推論')}"
                elif rel.origin == "explicit_both":
                    lbl = "両側明示"
                else:
                    lbl = "明示"
                path_part = ""
                if include_paths and rel.origin == "inferred" and rel.path:
                    path_part = f" / 経路: {_format_path_steps(rel.path)}"
                lines.append(f"- 【{lbl}】 `{rel.rel}` → **{rel.dst_title}** (`{rel.dst}`){path_part}")
            rem = len(combined_rels) + res.omitted_explicit + res.omitted_inferred - len(shown)
            if rem > 0:
                lines.append(f"- …（ほか {rem} 件）")
        else:
            lines.append(f"- 本文リンク: {len(res.body_links) + res.omitted_body_links} 件 / 明示関係: なし")

        if res.stub_references:
            stub_names = ", ".join(f"`{s.raw_targets[0] if s.raw_targets else s.stub_key}`" for s in res.stub_references[:5])
            lines.append(f"- 未作成stub候補（{len(res.stub_references)} 件）: {stub_names}")

        if res.rule_warnings:
            lines.append(f"- 規則警告: {len(res.rule_warnings)} 件")

        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
