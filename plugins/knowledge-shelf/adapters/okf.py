"""OKF (Open Knowledge Format) knowledge base reader with FTO/patent exclusion.

Stdlib-only reader for Markdown concept graphs under ``<kb_root>/concepts/``
(skipping generated ``index*.md`` files) plus optional ``<kb_root>/synonyms.json``.

By default, concepts identified as FTO (Freedom-to-Operate) or Patent entries
are strictly excluded from loading and graph construction.
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any

# Edge types derived strictly from explicit links found in the KB:
#   related    : outgoing link in "## 関連概念"
#   inline     : outgoing link to another concept .md outside "## 関連概念"
#   related_in : reverse traversal of "## 関連概念"
DEFAULT_EDGE_TYPES: tuple[str, ...] = ("related", "inline")
ALL_EDGE_TYPES: tuple[str, ...] = ("related", "inline", "related_in")

INDEX_NAME_RE = re.compile(r"^index(?:-\d+)?\.md$")
MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.M)
PATENT_TAG_RE = re.compile(r"(^|[\s,\[])patent([\]\s,]|$)")
FTO_WORD_RE = re.compile(r"\bfto\b")

CLAIM_SECTION_CANDIDATES: tuple[str, ...] = (
    "主張",
    "抄録の要旨",
    "技術サマリ（明細書記載・出願人主張）",
    "Claim",
    "Summary",
)


def strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return value[1:-1]
    return value


def parse_inline_list(value: str) -> list[str]:
    value = value.strip()
    if not (value.startswith("[") and value.endswith("]")):
        return []
    inner = value[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    for part in inner.split(","):
        item = strip_quotes(part.strip())
        if item:
            items.append(item)
    return items


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Minimal stdlib YAML-subset parser for OKF concept frontmatter."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end == -1:
        return {}, text
    raw = text[4:end]
    body = text[end + 4 :].lstrip("\n")

    data: dict[str, Any] = {}
    lines = raw.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        if not line[0].isspace() and ":" in line:
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            if val == "":
                block: list[str] = []
                i += 1
                while i < len(lines) and (lines[i].startswith(" ") or lines[i].startswith("\t") or not lines[i].strip()):
                    if lines[i].strip():
                        block.append(lines[i])
                    i += 1
                data[key] = block
                continue
            elif val.startswith("[") and val.endswith("]"):
                data[key] = parse_inline_list(val)
            else:
                data[key] = strip_quotes(val)
        i += 1
    return data, body


def split_sections(body: str) -> dict[str, str]:
    """Split Markdown body into a mapping of ``'## Heading' -> content``."""
    matches = list(HEADING_RE.finditer(body))
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        name = m.group(1).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        sections[name] = body[start:end].strip()
    return sections


def extract_md_concept_links(text: str, valid_ids: set[str], self_id: str) -> list[str]:
    """Extract unique outgoing concept IDs referenced by relative Markdown links."""
    targets: list[str] = []
    seen: set[str] = set()
    for m in MD_LINK_RE.finditer(text):
        url = m.group(1).strip()
        if url.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = url.split("#", 1)[0].strip()
        if clean.startswith("./"):
            clean = clean[2:]
        if clean.endswith(".md"):
            clean = clean[:-3]
        if clean in valid_ids and clean != self_id and clean not in seen:
            seen.add(clean)
            targets.append(clean)
    return targets


def is_fto_or_patent_concept(
    concept_id: str,
    frontmatter: dict[str, Any],
) -> bool:
    """Return True if a concept is marked as FTO (Freedom-to-Operate) or Patent."""
    stem = concept_id.casefold()
    if "fto" in stem or stem.startswith("patent-") or stem.startswith("hea-patent-"):
        return True

    ctype = str(frontmatter.get("type") or "").strip().casefold()
    if ctype in ("patent", "fto"):
        return True

    raw_tags = frontmatter.get("tags", "")
    if isinstance(raw_tags, list):
        tag_str = " ".join(str(t) for t in raw_tags).casefold()
    else:
        tag_str = str(raw_tags).casefold()
    if "fto" in tag_str or PATENT_TAG_RE.search(tag_str):
        return True

    title = str(frontmatter.get("title") or "").casefold()
    desc = str(frontmatter.get("description") or "").casefold()
    if FTO_WORD_RE.search(title) or FTO_WORD_RE.search(desc):
        return True

    return False


def is_fto_or_patent_file(path: Path, text: str) -> bool:
    """Return True if an OKF Markdown file should be excluded as FTO/Patent."""
    fm, _ = parse_frontmatter(text)
    return is_fto_or_patent_concept(path.stem, fm)


def load_synonyms(kb_root: Path) -> dict[str, list[str]]:
    """Load optional ``synonyms.json`` mapping canonical ID -> alias list."""
    syn_path = kb_root / "synonyms.json"
    if not syn_path.is_file():
        return {}
    raw = json.loads(syn_path.read_text(encoding="utf-8"))
    groups = raw.get("groups", []) if isinstance(raw, dict) else []
    alias_map: dict[str, list[str]] = collections.defaultdict(list)
    for grp in groups:
        if not isinstance(grp, list) or not grp:
            continue
        canonical = grp[0]
        if not isinstance(canonical, str):
            continue
        for item in grp:
            if isinstance(item, str):
                alias_map[canonical].append(item)
    return dict(alias_map)


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, list):
        return bool(val)
    if isinstance(val, str):
        norm = val.strip().casefold()
        if norm in ("", "false", "0", "no", "null", "~", "[]"):
            return False
        return True
    return bool(val)


def _extract_block_list_items(lines: list[str], key: str) -> list[str]:
    """Extract string items from an indented ``key:`` block list or inline list."""
    found = False
    base_indent = -1
    items: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if not found:
            if stripped.startswith(f"{key}:"):
                rest = stripped.split(":", 1)[1].strip()
                if rest.startswith("[") and rest.endswith("]"):
                    return parse_inline_list(rest)
                found = True
                base_indent = indent
            continue
        if indent <= base_indent:
            break
        if stripped.startswith("- "):
            item = strip_quotes(stripped[2:].strip())
            if item:
                items.append(item)
    return items


def _parse_x_okfkb_domain(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, list) or not raw:
        return None
    category = ""
    is_negated = False
    for line in raw:
        stripped = line.strip()
        if not stripped or ":" not in stripped or stripped.startswith("- "):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent > 4:
            continue
        k, v = stripped.split(":", 1)
        k = k.strip()
        v = strip_quotes(v.strip())
        if k == "category":
            category = v
        elif k == "is_negated":
            is_negated = v.casefold() == "true"
    chem = _extract_block_list_items(raw, "chemical_symbols")
    excl = _extract_block_list_items(raw, "excluded_elements")
    return {
        "category": category,
        "chemical_symbols": chem,
        "excluded_elements": excl,
        "is_negated": is_negated,
    }


def _extract_verified_flag_and_at(fm: dict[str, Any]) -> tuple[bool, str | None]:
    raw_ver = fm.get("verified")
    if isinstance(raw_ver, list) and raw_ver:
        dates: list[str] = []
        for entry in raw_ver:
            s = str(entry).strip()
            if s.startswith("at:") or s.startswith("- at:"):
                val = strip_quotes(s.split(":", 1)[1].strip())
                if val and val.casefold() not in ("null", "~"):
                    dates.append(val)
            elif s.startswith("at ") or ":" not in s:
                val = strip_quotes(s.lstrip("- ").strip())
                if val and val.casefold() not in ("null", "~"):
                    dates.append(val)
        return True, (sorted(dates)[-1] if dates else None)
    if isinstance(raw_ver, str):
        val = raw_ver.strip()
        if val and val.casefold() not in ("false", "0", "null", "~", "[]"):
            return True, val
    return False, None


def _extract_recorded_at(fm: dict[str, Any], verified_at: str | None) -> str | None:
    if verified_at:
        return verified_at
    ts = str(fm.get("timestamp") or "").strip()
    if ts and ts.casefold() not in ("null", "~"):
        return ts
    x_ver = str(fm.get("x-okfkb-verified-at") or "").strip()
    if x_ver and x_ver.casefold() not in ("null", "~"):
        return x_ver
    raw_gen = fm.get("generated")
    if isinstance(raw_gen, list):
        for entry in raw_gen:
            s = str(entry).strip()
            if s.startswith("at:"):
                val = strip_quotes(s.split(":", 1)[1].strip())
                if val and val.casefold() not in ("null", "~"):
                    return val
    elif isinstance(raw_gen, str) and raw_gen.strip().casefold() not in ("", "null", "~"):
        return raw_gen.strip()
    return None


def _compute_epistemic_tier(basis: str, verified: bool, tags: list[str]) -> int:
    b = basis.strip().casefold()
    if verified or b in ("external", "ops-record"):
        return 0
    tag_set = {str(t).strip().casefold() for t in tags}
    if b in ("derived", "dreaming", "candidate") or (tag_set & {"derived", "dreaming", "seed", "draft"}):
        return 2
    return 1


def load_kb(
    kb_root: Path | str,
    *,
    exclude_fto: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    """Load OKF concepts and explicit link edges from ``<kb_root>/concepts/``.

    When ``exclude_fto=True`` (the default), all FTO and Patent concepts are
    omitted from both the returned concept dictionary and link edges.
    """
    kb_path = Path(kb_root).expanduser().resolve()
    concepts_dir = kb_path / "concepts"
    if not concepts_dir.is_dir():
        raise FileNotFoundError(f"concepts directory not found: {concepts_dir}")

    md_files = sorted(p for p in concepts_dir.glob("*.md") if not INDEX_NAME_RE.match(p.name))
    synonyms = load_synonyms(kb_path)

    parsed_items: list[tuple[Path, str, dict[str, Any], dict[str, str]]] = []
    valid_ids: set[str] = set()
    for p in md_files:
        cid = p.stem
        text = p.read_text(encoding="utf-8", errors="replace")
        fm, body = parse_frontmatter(text)
        if exclude_fto and is_fto_or_patent_concept(cid, fm):
            continue
        sections = split_sections(body)
        parsed_items.append((p, cid, fm, sections))
        valid_ids.add(cid)

    concepts: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    for p, cid, fm, sections in parsed_items:
        title = str(fm.get("title") or cid)
        description = str(fm.get("description") or "")
        tags = fm.get("tags") if isinstance(fm.get("tags"), list) else []
        aliases = sorted(set(synonyms.get(cid, [])))
        basis = str(fm.get("basis") or "").strip()
        raw_event_at = str(fm.get("event_at") or "").strip()
        event_at = raw_event_at if raw_event_at and raw_event_at.casefold() not in ("null", "~") else None
        verified, verified_at = _extract_verified_flag_and_at(fm)
        recorded_at = _extract_recorded_at(fm, verified_at)
        needs_reaudit = _is_truthy_flag(fm.get("x-okfkb-needs-reaudit")) or _is_truthy_flag(fm.get("needs_reaudit"))
        x_okfkb_domain = _parse_x_okfkb_domain(fm.get("x-okfkb-domain"))
        domain_overlap = bool(x_okfkb_domain and (set(x_okfkb_domain["chemical_symbols"]) & set(x_okfkb_domain["excluded_elements"])))
        flag_domain_conflict = (
            _is_truthy_flag(fm.get("flag_domain_conflict")) or _is_truthy_flag(fm.get("x-okfkb-domain-conflict")) or domain_overlap
        )
        epistemic_tier = _compute_epistemic_tier(basis, verified, tags)

        claim_text = ""
        for sec_name in CLAIM_SECTION_CANDIDATES:
            if sec_name in sections and sections[sec_name].strip():
                claim_text = sections[sec_name].strip()
                break

        concepts[cid] = {
            "id": cid,
            "path": str(p.relative_to(kb_path)),
            "abs_path": str(p),
            "title": title,
            "description": description,
            "claim": claim_text,
            "tags": tags,
            "aliases": aliases,
            "has_fm": bool(fm),
            "basis": basis,
            "event_at": event_at,
            "recorded_at": recorded_at,
            "verified": verified,
            "needs_reaudit": needs_reaudit,
            "flag_domain_conflict": flag_domain_conflict,
            "x_okfkb_domain": x_okfkb_domain,
            "epistemic_tier": epistemic_tier,
        }

        rel_sec = sections.get("関連概念", "")
        rel_targets = extract_md_concept_links(rel_sec, valid_ids, cid)
        for dst in rel_targets:
            key = (cid, dst, "related")
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append({"src": cid, "dst": dst, "type": "related"})
            rkey = (dst, cid, "related_in")
            if rkey not in seen_edges:
                seen_edges.add(rkey)
                edges.append({"src": dst, "dst": cid, "type": "related_in"})

        non_rel_text = "\n".join(v for k, v in sections.items() if k != "関連概念")
        inline_targets = extract_md_concept_links(non_rel_text, valid_ids, cid)
        for dst in inline_targets:
            key = (cid, dst, "inline")
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append({"src": cid, "dst": dst, "type": "inline"})

    edges.sort(key=lambda e: (e["src"], e["dst"], e["type"]))
    return concepts, edges


def filter_kb_summary(
    kb_root: Path | str,
) -> dict[str, Any]:
    """Return counts of kept vs excluded FTO/Patent concepts (read-only)."""
    kb_path = Path(kb_root).expanduser().resolve()
    concepts_dir = kb_path / "concepts"
    if not concepts_dir.is_dir():
        raise FileNotFoundError(f"concepts directory not found: {concepts_dir}")

    kept: list[str] = []
    excluded: list[str] = []
    for p in sorted(concepts_dir.glob("*.md")):
        if INDEX_NAME_RE.match(p.name):
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if is_fto_or_patent_file(p, text):
            excluded.append(p.stem)
        else:
            kept.append(p.stem)
    return {
        "kept_count": len(kept),
        "excluded_count": len(excluded),
        "excluded_ids": excluded,
    }
