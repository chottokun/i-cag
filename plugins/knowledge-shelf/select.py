"""Deterministic subgraph excerpt selection under a token budget (stdlib-only).

Supports:
- IDF/raw term anchor selection (in addition to BM25/embedding/RRF anchor lists from ``search.py``)
- Deterministic BFS expansion (1-2 hops) over explicit link edges
- Compact (title + 1-sentence claim + ``rel:`` footer) and full card rendering
- Strict character-derived token budget enforcement with manifest accounting
"""

from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Any

from .search import normalize

CARD_FORMATS: tuple[str, ...] = ("compact", "full")
DEFAULT_TOKEN_BUDGET = 1200
DEFAULT_TOKENS_PER_CHAR = 0.7


def estimate_tokens(text: str, ratio: float = DEFAULT_TOKENS_PER_CHAR) -> float:
    return len(text) * ratio


def compute_term_idf(
    concepts: dict[str, dict[str, Any]],
    terms: list[str],
) -> dict[str, dict[str, Any]]:
    """Compute document frequency and IDF over concept title + description + aliases."""
    n_docs = len(concepts)
    haystacks = [
        " ".join([
            normalize(str(c.get("title", ""))),
            normalize(str(c.get("description", ""))),
            " ".join(normalize(str(a)) for a in c.get("aliases", [])),
        ])
        for c in concepts.values()
    ]
    stats: dict[str, dict[str, Any]] = {}
    for term in terms:
        nt = normalize(term)
        if not nt or nt in stats:
            continue
        df = sum(1 for hay in haystacks if nt in hay)
        idf = math.log((n_docs + 1) / (df + 1))
        stats[nt] = {"df": df, "idf": round(idf, 6)}
    if len(stats) == 1:
        sole = next(iter(stats.values()))
        if sole["idf"] <= 0.0:
            sole["idf"] = 1.0
    return stats


def score_anchor(
    concept: dict[str, Any],
    terms: list[str],
    term_idf: dict[str, dict[str, Any]] | None = None,
    scoring: str = "idf",
) -> tuple[float, list[str]]:
    """Score a concept against query terms across id, title, aliases, tags, description."""
    norm_id = normalize(str(concept.get("id", "")))
    norm_title = normalize(str(concept.get("title", "")))
    norm_aliases = [normalize(str(a)) for a in concept.get("aliases", [])]
    norm_tags = [normalize(str(t)) for t in concept.get("tags", [])]
    norm_desc = normalize(str(concept.get("description", "")))

    score = 0.0
    matched: list[str] = []
    seen_terms: set[str] = set()
    for term in terms:
        nt = normalize(term)
        if not nt or nt in seen_terms:
            continue
        seen_terms.add(nt)
        term_score = 0.0
        if nt == norm_id:
            term_score += 10
        elif nt in norm_id:
            term_score += 6
        if nt in norm_title:
            term_score += 5
        if any(nt == a for a in norm_aliases):
            term_score += 6
        elif any(nt in a for a in norm_aliases):
            term_score += 4
        if any(nt == t for t in norm_tags):
            term_score += 4
        elif any(nt in t for t in norm_tags):
            term_score += 2
        if nt in norm_desc:
            term_score += 1
        if term_score > 0:
            weight = 1.0
            if scoring == "idf" and term_idf is not None and nt in term_idf:
                weight = float(term_idf[nt]["idf"])
            score += term_score * weight
            matched.append(term)
    return round(score, 6), matched


def select_anchors(
    concepts: dict[str, dict[str, Any]],
    terms: list[str],
    max_anchors: int,
    scoring: str = "idf",
) -> tuple[list[tuple[str, float, list[str]]], dict[str, dict[str, Any]]]:
    term_idf = compute_term_idf(concepts, terms) if scoring == "idf" else {}
    scored: list[tuple[float, str, list[str]]] = []
    for cid, c in concepts.items():
        s, matched = score_anchor(c, terms, term_idf=term_idf, scoring=scoring)
        if s > 0:
            scored.append((s, cid, matched))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [(cid, round(s, 3), matched) for s, cid, matched in scored[:max_anchors]], term_idf


def expand_subgraph(
    anchors: list[str],
    edges: list[dict[str, str]],
    allowed_types: set[str],
    max_hops: int,
) -> tuple[dict[str, int], list[dict[str, str]]]:
    """BFS expansion up to ``max_hops`` over allowed edge types."""
    adj: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for e in edges:
        if e["type"] in allowed_types:
            adj[e["src"]].append((e["dst"], e["type"]))
    for src in adj:
        adj[src].sort()

    hop: dict[str, int] = {}
    queue: collections.deque[str] = collections.deque()
    for a in anchors:
        if a not in hop:
            hop[a] = 0
            queue.append(a)

    while queue:
        cur = queue.popleft()
        cur_hop = hop[cur]
        if cur_hop >= max_hops:
            continue
        for dst, _etype in adj.get(cur, []):
            if dst not in hop:
                hop[dst] = cur_hop + 1
                queue.append(dst)

    used_edges = [
        e
        for e in edges
        if e["type"] in allowed_types and e["src"] in hop and e["dst"] in hop
    ]
    used_edges.sort(key=lambda e: (e["src"], e["dst"], e["type"]))
    return hop, used_edges


def extract_first_sentence(text: str, max_chars: int = 120) -> str:
    """Return the first sentence of claim text, capped at ``max_chars``."""
    s = " ".join(text.split())
    if s.startswith(("- ", "* ")):
        s = s[2:].lstrip()
    if not s:
        return ""
    jp_pos = s.find("。")
    en_pos = s.find(". ")
    ends = [p + 1 for p in (jp_pos, en_pos) if p != -1]
    if ends:
        s = s[: min(ends)].strip()
    if len(s) > max_chars:
        s = s[: max(1, max_chars - 1)].rstrip() + "…"
    return s


def format_concept_block(
    concept: dict[str, Any],
    claim_max_chars: int = 120,
    card_format: str = "compact",
    neighbor_ids: list[str] | None = None,
) -> str:
    """Format a concept block in ``'compact'`` or ``'full'`` mode."""
    parts = [f"### {concept['title']} ({concept['id']})"]
    if card_format == "compact":
        raw_claim = str(concept.get("claim", "")).strip() or str(concept.get("description", "")).strip()
        one_sent = extract_first_sentence(raw_claim, max_chars=claim_max_chars)
        if one_sent:
            parts.append(one_sent)
        if neighbor_ids:
            parts.append(f"rel: {', '.join(neighbor_ids)}")
        return "\n".join(parts)

    desc = str(concept.get("description", "")).strip()
    if desc:
        parts.append(desc)
    claim = " ".join(str(concept.get("claim", "")).split())
    if claim and claim != desc:
        if len(claim) > claim_max_chars:
            cut = claim[:claim_max_chars]
            jp_end = max(cut.rfind("。"), cut.rfind(". "))
            if jp_end > claim_max_chars // 2:
                claim = cut[: jp_end + 1]
            else:
                claim = cut.rstrip() + "…"
        parts.append(f"主張: {claim}")
    return "\n".join(parts)


def render_excerpt(
    header: str,
    included_ids: list[str],
    concepts: dict[str, dict[str, Any]],
    all_subgraph_edges: list[dict[str, str]],
    card_format: str = "compact",
    claim_max_chars: int = 120,
) -> str:
    """Render the full excerpt text for a given ordered list of concept IDs."""
    if not included_ids:
        return header
    included_set = set(included_ids)
    neighbors_by_id: dict[str, set[str]] = collections.defaultdict(set)
    if card_format == "compact":
        for e in all_subgraph_edges:
            if e["src"] in included_set and e["dst"] in included_set:
                neighbors_by_id[e["src"]].add(e["dst"])

    blocks = [
        format_concept_block(
            concepts[cid],
            claim_max_chars=claim_max_chars,
            card_format=card_format,
            neighbor_ids=sorted(neighbors_by_id[cid]) if card_format == "compact" else None,
        )
        for cid in included_ids
    ]
    return header + "\n\n".join(blocks) + "\n"


def build_excerpt_and_manifest(
    topic: str,
    terms: list[str],
    kb_root: Path | str,
    concepts: dict[str, dict[str, Any]],
    anchors_info: list[tuple[str, float, list[str]]],
    term_idf: dict[str, dict[str, Any]],
    hop_map: dict[str, int],
    all_subgraph_edges: list[dict[str, str]],
    allowed_types: list[str],
    max_hops: int,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    tokens_per_char: float = DEFAULT_TOKENS_PER_CHAR,
    claim_max_chars: int = 120,
    card_format: str = "compact",
    scoring: str = "hybrid",
    query_text: str | None = None,
    retrieval_meta: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Deterministically pack subgraph concepts into ``token_budget`` and return ``(excerpt, manifest)``."""
    ordered_ids = sorted(hop_map.keys(), key=lambda cid: (hop_map[cid], cid))

    header = f"# {topic}\n\n"
    max_chars = int(token_budget / tokens_per_char)

    included_ids: list[str] = []
    cut_ids: list[str] = []

    for cid in ordered_ids:
        trial_ids = included_ids + [cid]
        trial_excerpt = render_excerpt(
            header=header,
            included_ids=trial_ids,
            concepts=concepts,
            all_subgraph_edges=all_subgraph_edges,
            card_format=card_format,
            claim_max_chars=claim_max_chars,
        )
        if len(trial_excerpt) <= max_chars:
            included_ids.append(cid)
        else:
            cut_ids.append(cid)

    excerpt = render_excerpt(
        header=header,
        included_ids=included_ids,
        concepts=concepts,
        all_subgraph_edges=all_subgraph_edges,
        card_format=card_format,
        claim_max_chars=claim_max_chars,
    )
    char_count = len(excerpt)
    token_est = round(char_count * tokens_per_char, 1)

    included_set = set(included_ids)
    relations_used = [
        e for e in all_subgraph_edges if e["src"] in included_set and e["dst"] in included_set
    ]
    edge_type_counts = dict(
        sorted(collections.Counter(e["type"] for e in relations_used).items())
    )
    anchor_score_map = {cid: {"score": s, "matched_terms": m} for cid, s, m in anchors_info}

    manifest: dict[str, Any] = {
        "topic": topic,
        "query_terms": terms,
        "query_text": query_text if query_text is not None else " ".join(terms),
        "kb_root": str(kb_root),
        "parameters": {
            "card_format": card_format,
            "scoring": scoring,
            "term_idf": term_idf,
            "token_budget": token_budget,
            "tokens_per_char": tokens_per_char,
            "max_chars": max_chars,
            "max_hops": max_hops,
            "allowed_edge_types": allowed_types,
            "claim_max_chars": claim_max_chars,
        },
        "retrieval": retrieval_meta or {},
        "size": {
            "chars": char_count,
            "token_estimate": token_est,
            "budget_tokens": token_budget,
            "fits_budget": token_est <= token_budget,
        },
        "anchors": [
            {"id": cid, "score": s, "matched_terms": m}
            for cid, s, m in anchors_info
        ],
        "included_concepts": [
            {
                "id": cid,
                "hop": hop_map[cid],
                "is_anchor": cid in anchor_score_map,
                "title": concepts[cid]["title"],
                "path": concepts[cid]["path"],
            }
            for cid in included_ids
        ],
        "cut_concepts": [
            {
                "id": cid,
                "hop": hop_map[cid],
                "title": concepts[cid]["title"],
                "path": concepts[cid]["path"],
            }
            for cid in cut_ids
        ],
        "counts": {
            "anchors": len(anchors_info),
            "subgraph_candidates": len(ordered_ids),
            "included": len(included_ids),
            "cut_by_budget": len(cut_ids),
            "relations_used": len(relations_used),
            "relations_by_type": edge_type_counts,
        },
        "relations_used": relations_used,
        "provenance_paths": [concepts[cid]["path"] for cid in included_ids],
    }
    return excerpt, manifest
