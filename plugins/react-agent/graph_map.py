"""Deterministic graph-map builder over OKF-KB concept graphs (no LLM required)."""

from __future__ import annotations

import collections
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tools import OkfKbToolkit, _clamp_int, _load_evidence_context_module

COMPACT_CARD_MAX_CHARS = 1900
COMPACT_CARD_MAX_MESSAGES = 2
COMPACT_CARD_MAX_PERIPHERY = 10
COMPACT_CARD_MAX_FIELDS = 10
COMPACT_CARD_MAX_REFS = 10
COMPACT_CARD_MAX_RELATIONS = 10
THREAD_CHUNK_MAX_CHARS = 1900
DEFAULT_MIN_SEED_SCORE = 6.0
DEFAULT_MIN_SEED_COVERAGE = 0.30
_LEADING_NOTE_RE = re.compile(r"^[（(]要旨[^）)]*[）)]\s*")
_TRAILING_PAREN_RE = re.compile(r"\s*[（(][^（()）]*[）)]\s*$")
_NON_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass(frozen=True)
class GraphMapConfig:
    """Configuration for deterministic seed-and-expand graph mapping."""

    seed_top_k: int = 3
    hops: int = 2
    max_nodes: int = 40
    max_edges: int = 60
    edge_types: tuple[str, ...] | None = None
    summary_max_chars: int = 120
    compact_max_chars: int = COMPACT_CARD_MAX_CHARS
    compact_max_bridges: int = 6
    compact_max_periphery: int = COMPACT_CARD_MAX_PERIPHERY
    compact_max_fields: int = COMPACT_CARD_MAX_FIELDS
    compact_max_refs: int = COMPACT_CARD_MAX_REFS
    compact_max_relations: int | None = COMPACT_CARD_MAX_RELATIONS
    compact_show_all: bool = False
    min_seed_score: float = 0.0
    min_seed_coverage: float = 0.0


@dataclass(frozen=True)
class GraphMapNode:
    """A concept node placed in the deterministic graph map."""

    concept_id: str
    title: str
    summary: str
    hop: int
    score: float | None = None
    strand: str | None = None


@dataclass(frozen=True)
class GraphMapEdge:
    """A directed typed relation edge inside the deterministic graph map."""

    src: str
    dst: str
    edge_type: str
    hop: int


@dataclass(frozen=True)
class MergedEdge:
    """A deduplicated relation edge combining reciprocal/inverse edge types."""

    src: str
    dst: str
    symbol: str
    edge_types: tuple[str, ...]
    hop: int
    category: str


@dataclass(frozen=True)
class GraphMapResult:
    """Structured output of a deterministic graph-map query."""

    question: str
    seed_ids: list[str]
    center_nodes: list[GraphMapNode]
    periphery_nodes: list[GraphMapNode]
    edges: list[GraphMapEdge]
    citations: list[str]
    markdown: str
    total_nodes_found: int
    total_edges_found: int
    truncated_nodes: bool
    truncated_edges: bool
    elapsed_ms: float
    kb_concept_count: int
    ranking_mode: str = "bm25"
    narration: str | None = None
    merged_edges: tuple[MergedEdge, ...] = ()
    unique_edges_found: int = 0
    bridge_ids: tuple[str, ...] = ()
    strand_counts: tuple[tuple[str, int], ...] = ()
    compact_card: str = ""
    relation_card: str = ""
    concepts_card: str = ""
    thread_title: str = ""
    thread_chunks: tuple[str, ...] = ()
    attachment_filename: str = ""
    attachment_markdown: str = ""
    kb_name: str = ""
    top_seed_score: float = 0.0
    top_seed_coverage: float = 0.0
    below_threshold: bool = False
    evidence_summary: dict[str, Any] = field(default_factory=dict)
    broker_context: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the graph map result to a JSON-compatible dictionary."""
        return {
            "question": self.question,
            "kb_name": self.kb_name,
            "top_seed_score": round(self.top_seed_score, 6),
            "top_seed_coverage": round(self.top_seed_coverage, 4),
            "below_threshold": self.below_threshold,
            "seed_ids": self.seed_ids,
            "ranking_mode": self.ranking_mode,
            "kb_concept_count": self.kb_concept_count,
            "total_nodes_found": self.total_nodes_found,
            "total_edges_found": self.total_edges_found,
            "unique_edges_found": self.unique_edges_found,
            "truncated_nodes": self.truncated_nodes,
            "truncated_edges": self.truncated_edges,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "center_nodes": [
                {
                    "concept_id": n.concept_id,
                    "title": n.title,
                    "summary": n.summary,
                    "hop": n.hop,
                    "score": round(n.score, 6) if n.score is not None else None,
                    "strand": n.strand,
                }
                for n in self.center_nodes
            ],
            "periphery_nodes": [
                {
                    "concept_id": n.concept_id,
                    "title": n.title,
                    "summary": n.summary,
                    "hop": n.hop,
                    "score": None,
                    "strand": n.strand,
                }
                for n in self.periphery_nodes
            ],
            "edges": [
                {
                    "src": e.src,
                    "dst": e.dst,
                    "edge_type": e.edge_type,
                    "hop": e.hop,
                }
                for e in self.edges
            ],
            "merged_edges": [
                {
                    "src": e.src,
                    "dst": e.dst,
                    "symbol": e.symbol,
                    "edge_types": list(e.edge_types),
                    "hop": e.hop,
                    "category": e.category,
                }
                for e in self.merged_edges
            ],
            "bridge_ids": list(self.bridge_ids),
            "strand_counts": dict(self.strand_counts),
            "attachment_filename": self.attachment_filename,
            "citations": self.citations,
            "narration": self.narration,
            "evidence_summary": self.evidence_summary,
            "broker_context": self.broker_context,
        }


def _short_title(title: str) -> str:
    """Drop a trailing parenthetical subtitle when a non-empty prefix remains."""
    cleaned = str(title or "").strip()
    short = _TRAILING_PAREN_RE.sub("", cleaned).strip()
    return short if short else cleaned


def _concept_strand(concept: dict[str, Any]) -> str | None:
    """Return the first ``strand/*`` tag name (without prefix) for a concept."""
    tags = concept.get("tags")
    if not isinstance(tags, (list, tuple)):
        return None
    for tag in tags:
        text = str(tag or "").strip()
        if text.startswith("strand/") and len(text) > len("strand/"):
            return text[len("strand/") :]
    return None


def _full_description(concept: dict[str, Any]) -> str:
    """Return the full untruncated description (falling back to claim) normalized to single line."""
    desc = str(concept.get("description") or "").strip()
    if desc:
        return re.sub(r"\s+", " ", desc).strip()
    claim = str(concept.get("claim") or "").strip()
    if claim:
        claim = _LEADING_NOTE_RE.sub("", claim).strip()
        return re.sub(r"\s+", " ", claim).strip()
    return ""


def _short_summary(toolkit: OkfKbToolkit, concept: dict[str, Any], max_chars: int) -> str:
    """Extract a concise single-sentence summary, preferring ``description`` over ``claim``."""
    desc = str(concept.get("description") or "").strip()
    if desc:
        return str(toolkit._select.extract_first_sentence(desc, max_chars=max_chars))
    claim = str(concept.get("claim") or "").strip()
    if claim:
        claim = _LEADING_NOTE_RE.sub("", claim).strip()
        return str(toolkit._select.extract_first_sentence(claim, max_chars=max_chars))
    return ""


def _clip_text(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 1].rstrip(" 、。・,.;:") + "…"


def _safe_filename_slug(seed_ids: list[str], fallback: str = "map") -> str:
    base = seed_ids[0] if seed_ids else fallback
    slug = _NON_SLUG_RE.sub("-", str(base)).strip("-").lower()
    return f"graph-map_{slug[:48] or fallback}.md"


def _mermaid_label(text: str, max_chars: int = 44) -> str:
    clipped = _clip_text(text, max_chars)
    return clipped.replace('"', "'").replace("[", "(").replace("]", ")")


def _build_seed_neighbor_map(
    raw_edges: list[tuple[str, str, str, int]],
    seed_set: set[str],
) -> dict[str, set[str]]:
    """Map each non-seed concept ID to the set of seed IDs directly connected to it."""
    touch: dict[str, set[str]] = collections.defaultdict(set)
    for src, dst, _etype, _ehop in raw_edges:
        if src in seed_set and dst not in seed_set:
            touch[dst].add(src)
        elif dst in seed_set and src not in seed_set:
            touch[src].add(dst)
    return touch


def deduplicate_and_prioritize_edges(
    raw_edges: list[tuple[str, str, str, int]],
    seed_ids: list[str],
    degree_in_bfs: dict[str, int],
    max_edges: int,
) -> tuple[list[MergedEdge], int, dict[str, set[str]]]:
    """Deduplicate bidirectional/inverse edges and select with bridge priority + seed round-robin.

    Returns ``(selected_merged_edges, unique_pairs_total, node_seed_neighbors)``.
    """
    seed_set = set(seed_ids)
    seed_order = {cid: idx for idx, cid in enumerate(seed_ids)}
    node_seed_neighbors = _build_seed_neighbor_map(raw_edges, seed_set)

    # Group logical directed edges by unordered node pair.
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for src, dst, etype, ehop in raw_edges:
        if src == dst:
            continue
        if etype == "related_in":
            lsrc, ldst, ltype = dst, src, "related"
        elif etype == "inline":
            lsrc, ldst, ltype = src, dst, "inline"
        else:
            lsrc, ldst, ltype = src, dst, "related"

        u, v = (lsrc, ldst) if lsrc < ldst else (ldst, lsrc)
        entry = pairs.get((u, v))
        if entry is None:
            entry = {
                "fwd": set(),  # u -> v logical types
                "bwd": set(),  # v -> u logical types
                "raw_types": set(),
                "hop": ehop,
            }
            pairs[(u, v)] = entry
        if lsrc == u:
            entry["fwd"].add(ltype)
        else:
            entry["bwd"].add(ltype)
        entry["raw_types"].add(etype)
        if ehop < entry["hop"]:
            entry["hop"] = ehop

    tier_seed: list[MergedEdge] = []
    tier_bridge: list[MergedEdge] = []
    unique_by_seed: dict[str, list[MergedEdge]] = {sid: [] for sid in seed_ids}
    tier_other: list[MergedEdge] = []

    for (u, v), entry in pairs.items():
        fwd_types: set[str] = entry["fwd"]
        bwd_types: set[str] = entry["bwd"]
        ehop = int(entry["hop"])
        raw_types = tuple(sorted(entry["raw_types"]))
        is_bi = bool(fwd_types and bwd_types)

        if is_bi:
            symbol = "↔"
            if u in seed_set and v in seed_set:
                src, dst = (u, v) if seed_order[u] <= seed_order[v] else (v, u)
            elif u in seed_set:
                src, dst = u, v
            elif v in seed_set:
                src, dst = v, u
            else:
                src, dst = u, v
        else:
            single_types = fwd_types if fwd_types else bwd_types
            src, dst = (u, v) if fwd_types else (v, u)
            symbol = "→[inline]" if single_types == {"inline"} else "→"

        if u in seed_set and v in seed_set:
            tier_seed.append(MergedEdge(src=src, dst=dst, symbol=symbol, edge_types=raw_types, hop=ehop, category="seed_to_seed"))
        elif u in seed_set or v in seed_set:
            seed_ep = u if u in seed_set else v
            other_ep = v if u in seed_set else u
            touch_count = len(node_seed_neighbors.get(other_ep, ()))
            if touch_count >= 2:
                tier_bridge.append(MergedEdge(src=src, dst=dst, symbol=symbol, edge_types=raw_types, hop=ehop, category="bridge"))
            else:
                unique_by_seed[seed_ep].append(
                    MergedEdge(src=src, dst=dst, symbol=symbol, edge_types=raw_types, hop=ehop, category="seed_unique")
                )
        else:
            tier_other.append(MergedEdge(src=src, dst=dst, symbol=symbol, edge_types=raw_types, hop=ehop, category="other"))

    def _pair_seed_rank(edge: MergedEdge) -> tuple[int, int, int, str, str]:
        o1 = seed_order.get(edge.src, 999)
        o2 = seed_order.get(edge.dst, 999)
        lo, hi = (o1, o2) if o1 <= o2 else (o2, o1)
        return (lo, hi, edge.hop, edge.src, edge.dst)

    tier_seed.sort(key=_pair_seed_rank)

    def _bridge_rank(edge: MergedEdge) -> tuple[int, int, str, int, str, str]:
        other_ep = edge.dst if edge.src in seed_set else edge.src
        seed_ep = edge.src if edge.src in seed_set else edge.dst
        return (-len(node_seed_neighbors.get(other_ep, ())), edge.hop, other_ep, seed_order.get(seed_ep, 999), edge.src, edge.dst)

    tier_bridge.sort(key=_bridge_rank)

    # Round-robin unique edges across seeds so no single seed monopolizes the budget.
    for sid in seed_ids:
        unique_by_seed[sid].sort(
            key=lambda e: (
                e.hop,
                -degree_in_bfs.get(e.dst if e.src == sid else e.src, 0),
                e.dst if e.src == sid else e.src,
                e.src,
            )
        )
    tier_unique_rr: list[MergedEdge] = []
    if seed_ids:
        max_bucket = max((len(unique_by_seed[sid]) for sid in seed_ids), default=0)
        for idx in range(max_bucket):
            for sid in seed_ids:
                bucket = unique_by_seed[sid]
                if idx < len(bucket):
                    tier_unique_rr.append(bucket[idx])

    tier_other.sort(key=lambda e: (e.hop, e.src, e.dst))

    ordered = tier_seed + tier_bridge + tier_unique_rr + tier_other
    unique_total = len(ordered)
    return ordered[:max_edges], unique_total, node_seed_neighbors


def _classify_periphery(
    periphery_nodes: list[GraphMapNode],
    seed_ids: list[str],
    node_seed_neighbors: dict[str, set[str]],
) -> tuple[list[tuple[int, list[GraphMapNode]]], dict[str, list[GraphMapNode]], list[GraphMapNode]]:
    """Group periphery nodes into bridge tiers (by seed count), per-seed unique, and hop>=2/other."""
    bridge_groups: dict[int, list[GraphMapNode]] = collections.defaultdict(list)
    unique_by_seed: dict[str, list[GraphMapNode]] = {sid: [] for sid in seed_ids}
    other_nodes: list[GraphMapNode] = []

    for node in periphery_nodes:
        touch = node_seed_neighbors.get(node.concept_id, set())
        if len(touch) >= 2:
            bridge_groups[len(touch)].append(node)
        elif len(touch) == 1:
            only_seed = next(iter(touch))
            unique_by_seed.setdefault(only_seed, []).append(node)
        else:
            other_nodes.append(node)

    sorted_bridges = [(count, bridge_groups[count]) for count in sorted(bridge_groups.keys(), reverse=True)]
    return sorted_bridges, unique_by_seed, other_nodes


def _compute_strand_counts(nodes: list[GraphMapNode]) -> tuple[tuple[str, int], ...]:
    counter: collections.Counter[str] = collections.Counter()
    for node in nodes:
        key = node.strand or "untagged"
        counter[key] += 1
    return tuple(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def _format_edge_line(edge: MergedEdge, concepts: dict[str, dict[str, Any]], *, short: bool = True) -> str:
    src_raw = str(concepts.get(edge.src, {}).get("title") or edge.src)
    dst_raw = str(concepts.get(edge.dst, {}).get("title") or edge.dst)
    src_title = _short_title(src_raw) if short else src_raw
    dst_title = _short_title(dst_raw) if short else dst_raw
    return f"- **{src_title}** (`{edge.src}`) {edge.symbol} **{dst_title}** (`{edge.dst}`)"


def _format_direct_relations_inline(merged_edges: list[MergedEdge]) -> str:
    direct = [e for e in merged_edges if e.category == "seed_to_seed"]
    if not direct:
        return "（中心概念間の直接関係なし）"
    return " ／ ".join(f"`{e.src}` {e.symbol} `{e.dst}`" for e in direct)


def format_graph_map_markdown(
    *,
    concepts: dict[str, dict[str, Any]],
    center_nodes: list[GraphMapNode],
    periphery_nodes: list[GraphMapNode],
    edges: list[GraphMapEdge],
    citations: list[str],
    total_nodes_found: int,
    total_edges_found: int,
    truncated_nodes: bool,
    truncated_edges: bool,
    narration: str | None = None,
    merged_edges: list[MergedEdge] | None = None,
) -> str:
    """Format graph-map nodes, relations, and citations as structured Markdown."""
    sections: list[str] = []

    if narration and narration.strip():
        sections.append(f"## 概要\n{narration.strip()}")

    center_lines = ["## 中心概念"]
    if center_nodes:
        for node in center_nodes:
            if node.summary:
                center_lines.append(f"- **{node.title} ({node.concept_id})**: {node.summary}")
            else:
                center_lines.append(f"- **{node.title} ({node.concept_id})**")
    else:
        center_lines.append("- 該当する中心概念は見つかりませんでした。")
    sections.append("\n".join(center_lines))

    periphery_lines = ["## 周辺・関連概念"]
    if periphery_nodes:
        for node in periphery_nodes:
            if node.summary:
                periphery_lines.append(f"- [hop {node.hop}] **{node.title} ({node.concept_id})**: {node.summary}")
            else:
                periphery_lines.append(f"- [hop {node.hop}] **{node.title} ({node.concept_id})**")
        if truncated_nodes:
            shown_total = len(center_nodes) + len(periphery_nodes)
            omitted = max(0, total_nodes_found - shown_total)
            periphery_lines.append(f"- …（全 {total_nodes_found} 概念中 {omitted} 概念を省略）")
    else:
        periphery_lines.append("- 周辺・関連概念はありません。")
    sections.append("\n".join(periphery_lines))

    relation_lines = ["## 関係・構造マップ"]
    if merged_edges:
        for edge in merged_edges:
            relation_lines.append(_format_edge_line(edge, concepts, short=True))
        if truncated_edges:
            omitted = max(0, total_edges_found - len(merged_edges))
            relation_lines.append(f"- …（全 {total_edges_found} エッジ中 {omitted} エッジを省略）")
    elif edges:
        for edge in edges:
            src_title = _short_title(str(concepts.get(edge.src, {}).get("title") or edge.src))
            dst_title = _short_title(str(concepts.get(edge.dst, {}).get("title") or edge.dst))
            relation_lines.append(f"- **{src_title} ({edge.src})** -[{edge.edge_type}]-> **{dst_title} ({edge.dst})**")
        if truncated_edges:
            omitted = max(0, total_edges_found - len(edges))
            relation_lines.append(f"- …（全 {total_edges_found} エッジ中 {omitted} エッジを省略）")
    else:
        relation_lines.append("- 該当する関係エッジはありません。")
    sections.append("\n".join(relation_lines))

    citation_lines = ["## 参照概念"]
    if citations:
        citation_lines.append(", ".join(citations))
    else:
        citation_lines.append("（なし）")
    sections.append("\n".join(citation_lines))

    return "\n\n".join(sections)


def _format_strand_summary_line(
    strand_counts: tuple[tuple[str, int], ...],
    all_nodes: list[GraphMapNode],
    *,
    max_examples: int = 3,
) -> str:
    if not strand_counts:
        return "（なし）"
    primary, primary_count = strand_counts[0]
    parts = [f"`{primary}` ({primary_count})"]
    if len(strand_counts) > 1:
        cross_parts: list[str] = []
        by_strand: dict[str, list[str]] = collections.defaultdict(list)
        for node in all_nodes:
            key = node.strand or "untagged"
            if key != primary:
                by_strand[key].append(node.concept_id)
        for name, count in strand_counts[1:]:
            ids = by_strand.get(name, [])[:max_examples]
            sample = ", ".join(f"`{cid}`" for cid in ids)
            if count > len(ids):
                sample += f" ほか{count - len(ids)}"
            cross_parts.append(f"`{name}` ({sample})" if sample else f"`{name}` ({count})")
        parts.append("異分野: " + " / ".join(cross_parts))
    return " · ".join(parts)


def split_card_messages(
    text: str,
    max_chars: int = COMPACT_CARD_MAX_CHARS,
    max_messages: int = COMPACT_CARD_MAX_MESSAGES,
) -> list[str]:
    """Split a card into ``<= max_messages`` messages of ``<= max_chars`` at section boundaries."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sections = [s for s in cleaned.split("\n\n") if s.strip()]
    chunks: list[str] = []
    cur = ""
    for sec in sections:
        candidate = f"{cur}\n\n{sec}" if cur else sec
        if len(candidate) <= max_chars:
            cur = candidate
            continue
        if cur:
            chunks.append(cur)
            cur = ""
        if len(sec) <= max_chars:
            cur = sec
            continue
        # Single section exceeds max_chars: fall back to line boundaries.
        for line in sec.splitlines():
            lcand = f"{cur}\n{line}" if cur else line
            if len(lcand) <= max_chars:
                cur = lcand
            else:
                if cur:
                    chunks.append(cur)
                if len(line) <= max_chars:
                    cur = line
                else:
                    for i in range(0, len(line), max_chars):
                        piece = line[i : i + max_chars]
                        if len(piece) == max_chars:
                            chunks.append(piece)
                        else:
                            cur = piece
    if cur:
        chunks.append(cur)

    if len(chunks) <= max_messages:
        return chunks
    # Keep within max_messages by capping the final chunk to max_chars if unavoidable.
    merged_tail = "\n\n".join(chunks[max_messages - 1 :])
    return [*chunks[: max_messages - 1], _clip_text(merged_tail, max_chars)]


def format_compact_card(
    *,
    question: str,
    seed_ids: list[str],
    center_nodes: list[GraphMapNode],
    periphery_nodes: list[GraphMapNode],
    merged_edges: list[MergedEdge],
    total_nodes_found: int,
    total_edges_found: int,
    unique_edges_found: int,
    elapsed_ms: float,
    node_seed_neighbors: dict[str, set[str]],
    strand_counts: tuple[tuple[str, int], ...],
    attachment_filename: str,
    max_chars: int = COMPACT_CARD_MAX_CHARS,
    max_bridges: int = 6,
    max_periphery: int = COMPACT_CARD_MAX_PERIPHERY,
    max_fields: int = COMPACT_CARD_MAX_FIELDS,
    max_refs: int = COMPACT_CARD_MAX_REFS,
    max_relations: int | None = COMPACT_CARD_MAX_RELATIONS,
    concepts: dict[str, dict[str, Any]] | None = None,
    center_descriptions: dict[str, str] | None = None,
    citations: Sequence[str] | None = None,
    show_all: bool = False,
    max_messages: int = COMPACT_CARD_MAX_MESSAGES,
    kb_name: str = "",
) -> str:
    """Format the main-channel Discord compact card for ``!deep`` / ``!deepall``.

    Shows strictly in order:
    1. Center concepts with full untruncated description.
    2. Periphery concepts Top ``max_periphery`` (default 10; all when ``show_all=True``).
    3. Fields (``strand/*``) Top ``max_fields`` (default 10; all when ``show_all=True``).
    4. Refs (``参照概念``) Top ``max_refs`` (default 10; all when ``show_all=True``).
    Nothing after (no relation map, no attachment line, no timing footer).
    """
    _ = (max_bridges, max_relations, merged_edges, total_edges_found, unique_edges_found, elapsed_ms, attachment_filename, max_messages)
    _ = concepts
    title_q = _clip_text(question, 60)
    shown_nodes = len(center_nodes) + len(periphery_nodes)
    bridge_groups, _unique_by_seed, _other = _classify_periphery(periphery_nodes, seed_ids, node_seed_neighbors)
    all_bridges = [n for _cnt, grp in bridge_groups for n in grp]
    bridge_total = len(all_bridges)

    if not center_nodes:
        empty_card = f"**🗺️ 知識マップ: `{title_q}`**\n該当する中心概念は見つかりませんでした。"
        return _clip_text(empty_card, max_chars)

    # Build deterministic periphery order: bridges first (highest seed touch), then remaining periphery.
    ordered_periphery: list[GraphMapNode] = []
    seen_p: set[str] = set()
    for n in (*all_bridges, *periphery_nodes):
        if n.concept_id not in seen_p:
            seen_p.add(n.concept_id)
            ordered_periphery.append(n)

    total_periphery_all = max(len(ordered_periphery), max(0, total_nodes_found - len(center_nodes)))
    if show_all:
        shown_periphery = ordered_periphery
    else:
        shown_periphery = ordered_periphery[: max(0, max_periphery)]
    rem_periphery = max(0, total_periphery_all - len(shown_periphery))

    lines: list[str] = [f"**🗺️ 知識マップ: `{title_q}`**", ""]
    lines.append(f"**🎯 中心概念（{len(center_nodes)} 件）**")
    for node in center_nodes:
        short = _short_title(node.title)
        full_desc = (center_descriptions.get(node.concept_id) if center_descriptions else None) or node.summary
        if full_desc:
            lines.append(f"- **{short}** (`{node.concept_id}`): {full_desc}")
        else:
            lines.append(f"- **{short}** (`{node.concept_id}`)")

    if ordered_periphery and (show_all or max_periphery > 0):
        lines.append("")
        if show_all:
            header = f"**🌐 周辺概念（全 {len(shown_periphery)} / {total_periphery_all} 件）**"
        else:
            header = f"**🌐 周辺概念（上位 {len(shown_periphery)} / {total_periphery_all} 件）**"
        if bridge_total:
            if show_all:
                header = f"**🌐 周辺概念（全 {len(shown_periphery)} / {total_periphery_all} 件・橋渡し {bridge_total} 件）**"
            else:
                header = f"**🌐 周辺概念（上位 {len(shown_periphery)} / {total_periphery_all} 件・橋渡し {bridge_total} 件）**"
        names_compact = " · ".join(_short_title(n.title) for n in shown_periphery)
        if rem_periphery > 0:
            names_compact += f"（ほか {rem_periphery} 概念）"
        lines.append(header)
        lines.append(names_compact)
    elif total_periphery_all > 0:
        lines.append("")
        lines.append(f"**🌐 周辺概念**: {total_periphery_all} 件")

    # Fields (strand/*)
    total_fields = len(strand_counts)
    shown_fields = strand_counts if show_all else strand_counts[: max(0, max_fields)]
    rem_fields = max(0, total_fields - len(shown_fields))
    strand_counts_text = " · ".join(f"`{name}` {count}" for name, count in shown_fields) if shown_fields else "（なし）"
    if rem_fields > 0:
        strand_counts_text += f"（ほか {rem_fields} 分野）"
    kb_tag = f" / kb={kb_name}" if kb_name else ""
    lines.append("")
    if show_all or total_fields <= len(shown_fields):
        lines.append(f"**🏷️ 分野（{shown_nodes} / {total_nodes_found} 概念{kb_tag}）**: {strand_counts_text}")
    else:
        lines.append(f"**🏷️ 分野（上位 {len(shown_fields)} / {total_fields} 件{kb_tag}）**: {strand_counts_text}")

    # Refs (参照概念)
    all_refs = list(citations) if citations is not None else [n.concept_id for n in (*center_nodes, *ordered_periphery)]
    total_refs = len(all_refs)
    shown_refs = all_refs if show_all else all_refs[: max(0, max_refs)]
    rem_refs = max(0, total_refs - len(shown_refs))
    if shown_refs:
        refs_text = ", ".join(f"`{cid}`" for cid in shown_refs)
        if rem_refs > 0:
            refs_text += f"（ほか {rem_refs} 件）"
        lines.append("")
        if show_all or total_refs <= len(shown_refs):
            lines.append(f"**📚 参照概念（{len(shown_refs)} 件）**: {refs_text}")
        else:
            lines.append(f"**📚 参照概念（上位 {len(shown_refs)} / {total_refs} 件）**: {refs_text}")

    return "\n".join(lines)


def _summarize_evidence_results(evidence_results: Sequence[Any] | None) -> dict[str, Any]:
    if not evidence_results:
        return {}
    found_res = [r for r in evidence_results if getattr(r, "found", False) and getattr(r, "provenance", None) is not None]
    if not found_res:
        return {}
    total_sources = sum(len(r.provenance.sources) for r in found_res)
    total_explicit = sum(len(r.explicit_relations) + int(getattr(r, "omitted_explicit", 0)) for r in found_res)
    total_inferred = sum(len(r.inferred_relations) + int(getattr(r, "omitted_inferred", 0)) for r in found_res)
    total_stubs = sum(len(r.stub_references) for r in found_res)
    recorded_dates = sorted({r.provenance.recorded_at.raw for r in found_res if r.provenance.recorded_at is not None})
    event_dates = sorted({r.provenance.event_at.raw for r in found_res if r.provenance.event_at is not None})
    warnings: list[str] = []
    for r in found_res:
        for w in getattr(r, "rule_warnings", ()):
            if w not in warnings:
                warnings.append(w)
    reaudit_ids = sorted({r.concept_id for r in found_res if bool(getattr(r.provenance, "needs_reaudit", False))})
    conflict_ids = sorted({r.concept_id for r in found_res if bool(getattr(r.provenance, "flag_domain_conflict", False))})
    return {
        "center_count": len(found_res),
        "sources_total": total_sources,
        "explicit_total": total_explicit,
        "inferred_total": total_inferred,
        "stub_total": total_stubs,
        "recorded_dates": recorded_dates,
        "event_dates": event_dates,
        "rule_warnings": warnings,
        "needs_reaudit_ids": reaudit_ids,
        "domain_conflict_ids": conflict_ids,
    }


def _format_relation_card_evidence_lines(
    evidence_results: Sequence[Any] | None,
    *,
    max_items: int = 5,
) -> list[str]:
    if not evidence_results:
        return []
    found_res = [r for r in evidence_results if getattr(r, "found", False) and getattr(r, "provenance", None) is not None]
    if not found_res:
        return []
    summary = _summarize_evidence_results(found_res)
    flag_parts: list[str] = []
    if summary.get("needs_reaudit_ids"):
        flag_parts.append(f"NEEDS_REAUDIT: {', '.join(summary['needs_reaudit_ids'])}")
    if summary.get("domain_conflict_ids"):
        flag_parts.append(f"DOMAIN_CONFLICT: {', '.join(summary['domain_conflict_ids'])}")
    flag_line = f"⚠ 状態フラグ: {' / '.join(flag_parts)}" if flag_parts else ""

    combined: list[Any] = []
    for r in found_res:
        combined.extend(r.explicit_relations)
        combined.extend(r.inferred_relations)
    if combined:
        shown = combined[:max_items]
        lines = ["", "**🧭 明示・推論関係（frontmatter）**"]
        if flag_line:
            lines.append(flag_line)
        for rel in shown:
            if rel.origin == "inferred":
                label = "推論"
            elif rel.origin == "explicit_both":
                label = "両側明示"
            else:
                label = "明示"
            lines.append(f"- 【{label}】 `{rel.src}` `{rel.rel}` → `{rel.dst}`")
        rem = len(combined) - len(shown)
        if rem > 0:
            lines.append(f"（ほか {rem} 件）")
        return lines

    rec_txt = summary["recorded_dates"][-1] if summary.get("recorded_dates") else "不明"
    ev_txt = ", ".join(summary["event_dates"]) if summary.get("event_dates") else "不明"
    out = [
        "",
        f"🗂️ 根拠メタ: 中心 {summary['center_count']} 概念（記録日 {rec_txt} / 出来事時刻: {ev_txt} / 出典計 {summary['sources_total']} 件）",
    ]
    if flag_line:
        out.append(flag_line)
    return out


def format_relation_map_card(
    *,
    question: str,
    center_nodes: list[GraphMapNode],
    periphery_nodes: list[GraphMapNode],
    merged_edges: list[MergedEdge],
    total_nodes_found: int,
    total_edges_found: int,
    unique_edges_found: int,
    elapsed_ms: float,
    max_chars: int = COMPACT_CARD_MAX_CHARS,
    max_relations: int | None = COMPACT_CARD_MAX_RELATIONS,
    concepts: dict[str, dict[str, Any]] | None = None,
    kb_name: str = "",
    evidence_results: Sequence[Any] | None = None,
) -> str:
    """Format a relations-only Discord card for ``!map`` / ``!map<N>`` / ``!mapall``."""
    title_q = _clip_text(question, 60)
    shown_nodes = len(center_nodes) + len(periphery_nodes)
    kb_suffix = f" / kb={kb_name}" if kb_name else ""
    footer = (
        f"⏱ `relation_map`{kb_suffix} / nodes={shown_nodes}/{total_nodes_found}"
        f" / edges={unique_edges_found} unique ({total_edges_found} found) / {elapsed_ms:.1f}ms"
    )
    if not center_nodes:
        empty_card = f"**🔗 関係マップ: `{title_q}`**\n該当する関係は見つかりませんでした。\n{footer}"
        return _clip_text(empty_card, max_chars) if max_chars > 0 else empty_card

    name_map: dict[str, str] = {}
    for n in (*center_nodes, *periphery_nodes):
        name_map[n.concept_id] = _short_title(n.title)
    if concepts:
        for cid, cdata in concepts.items():
            if cid not in name_map:
                name_map[cid] = _short_title(str(cdata.get("title") or cid))

    show_all = max_relations is None
    shown_relations = merged_edges if show_all else merged_edges[: max(0, max_relations)]
    rem_relations = max(0, unique_edges_found - len(shown_relations))

    lines: list[str] = [f"**🔗 関係マップ: `{title_q}`**", ""]
    if shown_relations:
        if show_all:
            lines.append(f"**🔗 関係（全 {len(shown_relations)} / {unique_edges_found} ペア）**")
        else:
            lines.append(f"**🔗 関係（上位 {len(shown_relations)} / {unique_edges_found} ペア）**")
        for edge in shown_relations:
            src_name = name_map.get(edge.src, edge.src)
            dst_name = name_map.get(edge.dst, edge.dst)
            lines.append(f"- {src_name} {edge.symbol} {dst_name}")
        if rem_relations > 0:
            lines.append(f"（ほか {rem_relations} ペア）")
    else:
        lines.append("該当する関係エッジはありません。")

    lines.extend(_format_relation_card_evidence_lines(evidence_results, max_items=5))
    lines.append("")
    lines.append(footer)
    text = "\n".join(lines)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    body_lines = lines[:-2]
    suffix = f"\n\n{footer}"
    budget = max(0, max_chars - len(suffix))
    if budget <= 1:
        return footer[:max_chars]
    body = "\n".join(body_lines)
    if len(body) > budget:
        body = body[: budget - 1].rstrip() + "…"
    return f"{body}{suffix}"


def format_concepts_card(
    *,
    question: str,
    center_nodes: list[GraphMapNode],
    periphery_nodes: list[GraphMapNode],
    total_nodes_found: int,
    elapsed_ms: float,
    max_chars: int = COMPACT_CARD_MAX_CHARS,
    kb_name: str = "",
) -> str:
    """Format a concept-names-only Discord card for ``!concepts`` (no descriptions, no relations)."""
    title_q = _clip_text(question, 60)
    shown_nodes = len(center_nodes) + len(periphery_nodes)
    kb_suffix = f" / kb={kb_name}" if kb_name else ""
    footer = f"⏱ `concepts_list`{kb_suffix} / nodes={shown_nodes}/{total_nodes_found} / {elapsed_ms:.1f}ms"
    if not center_nodes and not periphery_nodes:
        empty_card = f"**📚 関連概念: `{title_q}`**\n該当する概念は見つかりませんでした。\n{footer}"
        return _clip_text(empty_card, max_chars)

    lines: list[str] = [f"**📚 関連概念: `{title_q}`**", ""]
    if center_nodes:
        center_names = " · ".join(_short_title(n.title) for n in center_nodes)
        lines.append(f"**🎯 中心（{len(center_nodes)} 件）**: {center_names}")
    if periphery_nodes:
        periph_names = " · ".join(_short_title(n.title) for n in periphery_nodes)
        omitted = max(0, total_nodes_found - shown_nodes)
        if omitted > 0:
            periph_names += f"（ほか {omitted} 概念）"
        lines.append(
            f"**🌐 周辺（{len(periphery_nodes)} / {max(len(periphery_nodes), max(0, total_nodes_found - len(center_nodes)))} 件）**"
        )
        lines.append(periph_names)
    lines.append("")
    lines.append(footer)
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    body_lines = lines[:-2]
    suffix = f"\n\n{footer}"
    budget = max(0, max_chars - len(suffix))
    if budget <= 1:
        return footer[:max_chars]
    body = "\n".join(body_lines)
    if len(body) > budget:
        body = body[: budget - 1].rstrip() + "…"
    return f"{body}{suffix}"


def _pack_lines_into_chunks(header: str, lines: list[str], max_chars: int = THREAD_CHUNK_MAX_CHARS) -> list[str]:
    if not lines:
        return []
    chunks: list[str] = []
    cur = header
    for line in lines:
        safe_line = line if len(line) <= max_chars - 20 else _clip_text(line, max_chars - 20)
        candidate = f"{cur}\n{safe_line}"
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur != header:
                chunks.append(cur)
            cur = f"{header}（続き）\n{safe_line}"
    if cur != header:
        chunks.append(cur)
    return chunks


def format_detail_chunks(
    *,
    concepts: dict[str, dict[str, Any]],
    seed_ids: list[str],
    periphery_nodes: list[GraphMapNode],
    merged_edges: list[MergedEdge],
    citations: list[str],
    node_seed_neighbors: dict[str, set[str]],
    unique_edges_found: int,
    max_chunk_chars: int = THREAD_CHUNK_MAX_CHARS,
    skip_top_bridges: int = 6,
    evidence_results: Sequence[Any] | None = None,
) -> list[str]:
    """Format detailed periphery clusters and deduplicated edges for Discord thread posts."""
    bridge_groups, unique_by_seed, other_nodes = _classify_periphery(periphery_nodes, seed_ids, node_seed_neighbors)

    # Flatten bridges so we can skip the ones already featured in the compact card.
    remaining_bridge_lines: list[str] = []
    seen_bridge = 0
    for count, grp in bridge_groups:
        rem: list[str] = []
        for node in grp:
            seen_bridge += 1
            if seen_bridge <= skip_top_bridges:
                continue
            rem.append(f"`{node.concept_id}`")
        if rem:
            label = f"全 {len(seed_ids)} 中心共通" if count == len(seed_ids) else f"{count} 中心共通"
            remaining_bridge_lines.append(f"- **{label}（{len(rem)} 件）**: " + ", ".join(rem))

    node_lines: list[str] = list(remaining_bridge_lines)
    for sid in seed_ids:
        u_nodes = unique_by_seed.get(sid, [])
        if u_nodes:
            ids_text = ", ".join(f"`{n.concept_id}`" for n in u_nodes)
            node_lines.append(f"- **`{sid}` 固有（{len(u_nodes)} 件）**: {ids_text}")
    if other_nodes:
        ids_text = ", ".join(f"`{n.concept_id}`" for n in other_nodes)
        node_lines.append(f"- **hop 2 / その他（{len(other_nodes)} 件）**: {ids_text}")

    body_limit = max(200, max_chunk_chars - 16)
    chunks: list[str] = []
    chunks.extend(_pack_lines_into_chunks("**周辺概念（橋渡し残り＋シード別固有）**", node_lines, body_limit))

    edge_lines = [_format_edge_line(e, concepts, short=True) for e in merged_edges]
    if unique_edges_found > len(merged_edges):
        edge_lines.append(f"- …（ユニーク全 {unique_edges_found} ペア中 {unique_edges_found - len(merged_edges)} ペアを省略）")
    chunks.extend(
        _pack_lines_into_chunks(
            f"**重複統合済み関係マップ（上位 {len(merged_edges)} / {unique_edges_found} ペア）**", edge_lines, body_limit
        )
    )

    if citations:
        cit_text = ", ".join(f"`{cid}`" for cid in citations)
        chunks.extend(_pack_lines_into_chunks(f"**参照概念一覧（{len(citations)} 件）**", [cit_text], body_limit))

    if evidence_results:
        ev_mod = _load_evidence_context_module()
        ev_block = ev_mod.format_graph_evidence_block(
            evidence_results,
            concepts,
            max_relations_per_concept=10,
            max_sources_per_concept=5,
            include_paths=True,
        )
        if ev_block.strip():
            chunks.extend(
                _pack_lines_into_chunks(
                    "**根拠・時間軸・関係詳細（中心概念）**",
                    ev_block.splitlines(),
                    body_limit,
                )
            )

    total = len(chunks)
    if total <= 1:
        return chunks
    return [f"**{idx}/{total}**\n{chunk}" for idx, chunk in enumerate(chunks, start=1)]


def build_mermaid_diagram(
    *,
    center_nodes: list[GraphMapNode],
    periphery_nodes: list[GraphMapNode],
    merged_edges: list[MergedEdge],
    node_seed_neighbors: dict[str, set[str]],
    max_bridges: int = 8,
) -> str:
    """Render a deterministic Mermaid ``graph LR`` diagram of seeds and top bridge nodes."""
    if not center_nodes:
        return ""
    seed_ids = [n.concept_id for n in center_nodes]
    bridge_groups, _unique, _other = _classify_periphery(periphery_nodes, seed_ids, node_seed_neighbors)
    top_bridges = [n for _cnt, grp in bridge_groups for n in grp][:max_bridges]

    id_map: dict[str, str] = {}
    lines = ["```mermaid", "graph LR"]

    for idx, node in enumerate(center_nodes):
        mid = f"S{idx}"
        id_map[node.concept_id] = mid
        label = _mermaid_label(_short_title(node.title), 36)
        lines.append(f'  {mid}["{label}<br/>({node.concept_id})"]')

    if top_bridges:
        lines.append('  subgraph Bridge["共通の橋渡し概念"]')
        for idx, node in enumerate(top_bridges):
            mid = f"B{idx}"
            id_map[node.concept_id] = mid
            label = _mermaid_label(_short_title(node.title), 32)
            lines.append(f'    {mid}["{label}"]')
        lines.append("  end")

    for edge in merged_edges:
        if edge.src not in id_map or edge.dst not in id_map:
            continue
        s = id_map[edge.src]
        d = id_map[edge.dst]
        if edge.symbol == "↔":
            lines.append(f"  {s} <--> {d}")
        elif edge.symbol == "→[inline]":
            lines.append(f"  {s} -->|inline| {d}")
        else:
            lines.append(f"  {s} --> {d}")

    lines.append("```")
    return "\n".join(lines)


def format_full_markdown_with_mermaid(
    *,
    question: str,
    concepts: dict[str, dict[str, Any]],
    seed_ids: list[str],
    center_nodes: list[GraphMapNode],
    periphery_nodes: list[GraphMapNode],
    merged_edges: list[MergedEdge],
    citations: list[str],
    total_nodes_found: int,
    total_edges_found: int,
    unique_edges_found: int,
    node_seed_neighbors: dict[str, set[str]],
    strand_counts: tuple[tuple[str, int], ...],
    elapsed_ms: float,
    evidence_results: Sequence[Any] | None = None,
    broker_context: str = "",
) -> str:
    """Format the complete Markdown attachment report including a Mermaid diagram."""
    sections: list[str] = [
        f"# 知識マップ: {question}",
        f"- 中心概念: {', '.join(f'`{s}`' for s in seed_ids) or '（なし）'}",
        f"- 規模: nodes={len(citations)}/{total_nodes_found}, edges={unique_edges_found} unique ({total_edges_found} raw), elapsed={elapsed_ms:.1f}ms",
    ]

    mermaid = build_mermaid_diagram(
        center_nodes=center_nodes,
        periphery_nodes=periphery_nodes,
        merged_edges=merged_edges,
        node_seed_neighbors=node_seed_neighbors,
    )
    if mermaid:
        sections.append("## 関係図（Mermaid）\n\n" + mermaid)

    center_lines = ["## 中心概念"]
    for node in center_nodes:
        if node.summary:
            center_lines.append(f"- **{node.title}** (`{node.concept_id}`): {node.summary}")
        else:
            center_lines.append(f"- **{node.title}** (`{node.concept_id}`)")
    if not center_nodes:
        center_lines.append("- 該当する中心概念は見つかりませんでした。")
    sections.append("\n".join(center_lines))

    bridge_groups, unique_by_seed, other_nodes = _classify_periphery(periphery_nodes, seed_ids, node_seed_neighbors)
    cluster_lines = ["## 構造クラスタ（橋渡し・シード別固有）"]
    for count, grp in bridge_groups:
        label = f"全 {len(seed_ids)} 中心共通の橋渡し" if count == len(seed_ids) else f"{count} 中心共通の橋渡し"
        cluster_lines.append(f"\n### {label}（{len(grp)} 件）")
        for node in grp:
            detail = f": {node.summary}" if node.summary else ""
            cluster_lines.append(f"- **{node.title}** (`{node.concept_id}`){detail}")
    for sid in seed_ids:
        grp = unique_by_seed.get(sid, [])
        if grp:
            cluster_lines.append(f"\n### `{sid}` 固有（{len(grp)} 件）")
            for node in grp:
                detail = f": {node.summary}" if node.summary else ""
                cluster_lines.append(f"- **{node.title}** (`{node.concept_id}`){detail}")
    if other_nodes:
        cluster_lines.append(f"\n### hop 2 / その他（{len(other_nodes)} 件）")
        for node in other_nodes:
            detail = f": {node.summary}" if node.summary else ""
            cluster_lines.append(f"- [hop {node.hop}] **{node.title}** (`{node.concept_id}`){detail}")
    if not periphery_nodes:
        cluster_lines.append("- 周辺・関連概念はありません。")
    sections.append("\n".join(cluster_lines))

    strand_lines = ["## 分野別内訳（strand/*）"]
    for name, count in strand_counts:
        strand_lines.append(f"- `{name}`: {count} 件")
    if not strand_counts:
        strand_lines.append("- （なし）")
    sections.append("\n".join(strand_lines))

    rel_lines = ["## 関係・構造マップ（重複統合済み）"]
    if merged_edges:
        for edge in merged_edges:
            rel_lines.append(_format_edge_line(edge, concepts, short=False))
        if unique_edges_found > len(merged_edges):
            rel_lines.append(f"- …（ユニーク全 {unique_edges_found} ペア中 {unique_edges_found - len(merged_edges)} ペアを省略）")
    else:
        rel_lines.append("- 該当する関係エッジはありません。")
    sections.append("\n".join(rel_lines))

    if evidence_results:
        ev_mod = _load_evidence_context_module()
        ev_block = ev_mod.format_graph_evidence_block(
            evidence_results,
            concepts,
            max_relations_per_concept=30,
            max_sources_per_concept=10,
            include_paths=True,
        )
        if ev_block.strip():
            sections.append("## 根拠・時間軸・関係詳細\n\n" + ev_block)

    if broker_context.strip():
        sections.append("## 権威順・時系列コンテキスト (MemoryBroker)\n\n" + broker_context.strip())

    cit_lines = ["## 参照概念", ", ".join(citations) if citations else "（なし）"]
    sections.append("\n".join(cit_lines))

    return "\n\n".join(sections)


def parse_kb_roots(raw: str | Path | Sequence[str | Path]) -> list[Path]:
    """Parse one or more KB root paths from a ``:``/``,``-delimited string or sequence."""
    items: list[str] = []
    if isinstance(raw, Path):
        items.append(str(raw))
    elif isinstance(raw, str):
        for chunk in raw.replace(",", os.pathsep).split(os.pathsep):
            items.append(chunk)
    else:
        for entry in raw:
            items.append(str(entry))

    roots: list[Path] = []
    seen: set[Path] = set()
    for item in items:
        text = item.strip()
        if not text:
            continue
        resolved = Path(text).expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def _empty_result(
    toolkit: OkfKbToolkit | None,
    question: str,
    t0: float,
    *,
    kb_name: str = "",
    kb_concept_count: int | None = None,
    top_seed_score: float = 0.0,
    top_seed_coverage: float = 0.0,
    below_threshold: bool = False,
) -> GraphMapResult:
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    concepts = toolkit.concepts if toolkit is not None else {}
    concept_count = kb_concept_count if kb_concept_count is not None else (toolkit.concept_count if toolkit is not None else 0)
    resolved_kb_name = kb_name or (toolkit.kb_root.name if toolkit is not None else "")
    markdown = format_graph_map_markdown(
        concepts=concepts,
        center_nodes=[],
        periphery_nodes=[],
        edges=[],
        citations=[],
        total_nodes_found=0,
        total_edges_found=0,
        truncated_nodes=False,
        truncated_edges=False,
    )
    compact = format_compact_card(
        question=question or "（空の質問）",
        seed_ids=[],
        center_nodes=[],
        periphery_nodes=[],
        merged_edges=[],
        total_nodes_found=0,
        total_edges_found=0,
        unique_edges_found=0,
        elapsed_ms=elapsed_ms,
        node_seed_neighbors={},
        strand_counts=(),
        attachment_filename="",
        kb_name=resolved_kb_name if not below_threshold else "",
    )
    relation_card = format_relation_map_card(
        question=question or "（空の質問）",
        center_nodes=[],
        periphery_nodes=[],
        merged_edges=[],
        total_nodes_found=0,
        total_edges_found=0,
        unique_edges_found=0,
        elapsed_ms=elapsed_ms,
        kb_name=resolved_kb_name if not below_threshold else "",
    )
    concepts_card = format_concepts_card(
        question=question or "（空の質問）",
        center_nodes=[],
        periphery_nodes=[],
        total_nodes_found=0,
        elapsed_ms=elapsed_ms,
        kb_name=resolved_kb_name if not below_threshold else "",
    )
    return GraphMapResult(
        question=question,
        seed_ids=[],
        center_nodes=[],
        periphery_nodes=[],
        edges=[],
        citations=[],
        markdown=markdown,
        total_nodes_found=0,
        total_edges_found=0,
        truncated_nodes=False,
        truncated_edges=False,
        elapsed_ms=elapsed_ms,
        kb_concept_count=concept_count,
        ranking_mode="bm25",
        compact_card=compact,
        relation_card=relation_card,
        concepts_card=concepts_card,
        thread_title="",
        thread_chunks=(),
        attachment_filename="",
        attachment_markdown="",
        kb_name="" if below_threshold else resolved_kb_name,
        top_seed_score=top_seed_score,
        top_seed_coverage=top_seed_coverage,
        below_threshold=below_threshold,
    )


def _passes_seed_gate(
    top_score: float,
    top_matched: Sequence[str],
    q_tokens: Sequence[str],
    min_seed_score: float,
    min_seed_coverage: float,
) -> tuple[bool, float]:
    """Return ``(passed, coverage)`` for the low-similarity gate."""
    coverage = (len(top_matched) / len(q_tokens)) if q_tokens else 0.0
    if min_seed_score > 0.0 and top_score < min_seed_score:
        return False, coverage
    if min_seed_coverage > 0.0 and coverage < min_seed_coverage:
        return False, coverage
    return True, coverage


def _build_graph_map_from_seeds(
    toolkit: OkfKbToolkit,
    cleaned: str,
    seed_ids: list[str],
    seed_scores: dict[str, float],
    cfg: GraphMapConfig,
    t0: float,
    *,
    kb_name: str = "",
    kb_concept_count: int | None = None,
    top_seed_score: float = 0.0,
    top_seed_coverage: float = 0.0,
) -> GraphMapResult:
    """Expand pre-selected seeds inside ``toolkit`` and format all graph-map outputs."""
    max_hops = _clamp_int(cfg.hops, default=2, minimum=1, maximum=2)
    max_nodes = _clamp_int(cfg.max_nodes, default=40, minimum=1, maximum=200)
    max_edges = _clamp_int(cfg.max_edges, default=60, minimum=1, maximum=2000)
    summary_chars = _clamp_int(cfg.summary_max_chars, default=120, minimum=20, maximum=400)
    compact_max_chars = _clamp_int(cfg.compact_max_chars, default=COMPACT_CARD_MAX_CHARS, minimum=200, maximum=1900)
    compact_max_bridges = _clamp_int(cfg.compact_max_bridges, default=6, minimum=0, maximum=12)
    compact_max_periphery = _clamp_int(cfg.compact_max_periphery, default=COMPACT_CARD_MAX_PERIPHERY, minimum=0, maximum=200)
    compact_max_fields = _clamp_int(cfg.compact_max_fields, default=COMPACT_CARD_MAX_FIELDS, minimum=0, maximum=200)
    compact_max_refs = _clamp_int(cfg.compact_max_refs, default=COMPACT_CARD_MAX_REFS, minimum=0, maximum=200)
    compact_max_relations: int | None = (
        None
        if cfg.compact_max_relations is None
        else _clamp_int(cfg.compact_max_relations, default=COMPACT_CARD_MAX_RELATIONS, minimum=0, maximum=2000)
    )
    compact_show_all = bool(cfg.compact_show_all)

    resolved_kb_name = kb_name or toolkit.kb_root.name
    concept_count = kb_concept_count if kb_concept_count is not None else toolkit.concept_count

    allowed_all = set(toolkit._okf.ALL_EDGE_TYPES)
    if cfg.edge_types:
        active_types = [t for t in cfg.edge_types if t in allowed_all]
    else:
        active_types = list(toolkit._okf.ALL_EDGE_TYPES)
    active_set = set(active_types)

    adj: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for edge in toolkit.edges:
        src = edge["src"]
        dst = edge["dst"]
        etype = edge["type"]
        if etype in active_set and src in toolkit.concepts and dst in toolkit.concepts:
            adj[src].append((dst, etype))
    for src in adj:
        adj[src].sort()

    # Deterministic BFS expansion from seeds.
    visited_hop: dict[str, int] = {cid: 0 for cid in seed_ids}
    queue: collections.deque[str] = collections.deque(seed_ids)
    discovered_edges: dict[tuple[str, str, str], int] = {}
    seed_touch_count: dict[str, int] = collections.defaultdict(int)
    seed_set = set(seed_ids)

    while queue:
        cur = queue.popleft()
        cur_hop = visited_hop[cur]
        if cur_hop >= max_hops:
            continue
        for dst, etype in adj.get(cur, []):
            ekey = (cur, dst, etype)
            edge_hop = cur_hop + 1
            if ekey not in discovered_edges or edge_hop < discovered_edges[ekey]:
                discovered_edges[ekey] = edge_hop
            if cur in seed_set and dst not in seed_set:
                seed_touch_count[dst] += 1
            if dst not in visited_hop:
                visited_hop[dst] = edge_hop
                queue.append(dst)

    # Rank periphery deterministically: closer hop first, then more connections from seeds, then degree, then ID.
    periphery_candidates = [cid for cid in visited_hop if cid not in seed_set]
    degree_in_bfs: dict[str, int] = collections.defaultdict(int)
    for src, dst, _etype in discovered_edges:
        degree_in_bfs[src] += 1
        degree_in_bfs[dst] += 1
    periphery_candidates.sort(
        key=lambda cid: (
            visited_hop[cid],
            -seed_touch_count[cid],
            -degree_in_bfs[cid],
            cid,
        )
    )

    total_nodes_found = len(visited_hop)
    center_ids = seed_ids[:max_nodes]
    remaining_node_budget = max(0, max_nodes - len(center_ids))
    selected_periphery_ids = periphery_candidates[:remaining_node_budget]
    selected_node_set = set(center_ids) | set(selected_periphery_ids)
    truncated_nodes = total_nodes_found > len(selected_node_set)

    center_nodes = [
        GraphMapNode(
            concept_id=cid,
            title=str(toolkit.concepts[cid]["title"]),
            summary=_short_summary(toolkit, toolkit.concepts[cid], summary_chars),
            hop=0,
            score=seed_scores.get(cid),
            strand=_concept_strand(toolkit.concepts[cid]),
        )
        for cid in center_ids
    ]
    periphery_nodes = [
        GraphMapNode(
            concept_id=cid,
            title=str(toolkit.concepts[cid]["title"]),
            summary=_short_summary(toolkit, toolkit.concepts[cid], summary_chars),
            hop=visited_hop[cid],
            strand=_concept_strand(toolkit.concepts[cid]),
        )
        for cid in selected_periphery_ids
    ]

    # Deduplicate edges and prioritize: seed-to-seed -> bridges -> round-robin seed-unique -> other.
    total_edges_found = len(discovered_edges)
    kept_edge_items = [
        (src, dst, etype, ehop)
        for (src, dst, etype), ehop in discovered_edges.items()
        if src in selected_node_set and dst in selected_node_set
    ]
    merged_edges, unique_edges_found, node_seed_neighbors = deduplicate_and_prioritize_edges(
        kept_edge_items,
        center_ids,
        degree_in_bfs,
        max_edges=max_edges,
    )
    selected_edges = [
        GraphMapEdge(
            src=e.src,
            dst=e.dst,
            edge_type=e.edge_types[0] if e.edge_types else "related",
            hop=e.hop,
        )
        for e in merged_edges
    ]
    truncated_edges = total_edges_found > len(selected_edges)

    citations = list(center_ids) + list(selected_periphery_ids)
    bridge_groups, _unique_by_seed, _other = _classify_periphery(periphery_nodes, center_ids, node_seed_neighbors)
    bridge_ids = tuple(n.concept_id for _cnt, grp in bridge_groups for n in grp)
    strand_counts = _compute_strand_counts(center_nodes + periphery_nodes)
    attachment_filename = _safe_filename_slug(center_ids)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    markdown = format_graph_map_markdown(
        concepts=toolkit.concepts,
        center_nodes=center_nodes,
        periphery_nodes=periphery_nodes,
        edges=selected_edges,
        citations=citations,
        total_nodes_found=total_nodes_found,
        total_edges_found=total_edges_found,
        truncated_nodes=truncated_nodes,
        truncated_edges=truncated_edges,
        merged_edges=merged_edges,
    )
    center_descriptions = {cid: _full_description(toolkit.concepts[cid]) for cid in center_ids}
    compact_card = format_compact_card(
        question=cleaned,
        seed_ids=center_ids,
        center_nodes=center_nodes,
        periphery_nodes=periphery_nodes,
        merged_edges=merged_edges,
        total_nodes_found=total_nodes_found,
        total_edges_found=total_edges_found,
        unique_edges_found=unique_edges_found,
        elapsed_ms=elapsed_ms,
        node_seed_neighbors=node_seed_neighbors,
        strand_counts=strand_counts,
        attachment_filename=attachment_filename,
        max_chars=compact_max_chars,
        max_bridges=compact_max_bridges,
        max_periphery=compact_max_periphery,
        max_fields=compact_max_fields,
        max_refs=compact_max_refs,
        max_relations=compact_max_relations,
        concepts=toolkit.concepts,
        center_descriptions=center_descriptions,
        citations=citations,
        show_all=compact_show_all,
        kb_name=resolved_kb_name,
    )
    evidence_results: list[Any] = []
    if center_ids:
        ev_idx = toolkit.get_evidence_index()
        for cid in center_ids:
            evidence_results.append(
                ev_idx.query(
                    cid,
                    include_inferred=True,
                    include_stubs=True,
                    max_depth=2,
                    max_relations=20,
                )
            )
    evidence_summary = _summarize_evidence_results(evidence_results)
    broker_bundle = toolkit.build_broker_context(citations)
    evidence_summary["authority_ordered_ids"] = list(broker_bundle["ordered_ids"])
    evidence_summary["subject_conflicts"] = list(broker_bundle["conflicts"])
    evidence_summary["needs_reaudit_ids"] = sorted(
        set(evidence_summary.get("needs_reaudit_ids") or ()) | set(broker_bundle["needs_reaudit_ids"])
    )
    evidence_summary["domain_conflict_ids"] = sorted(
        set(evidence_summary.get("domain_conflict_ids") or ()) | set(broker_bundle["domain_conflict_ids"])
    )
    warn_parts: list[str] = []
    if evidence_summary["needs_reaudit_ids"]:
        warn_parts.append(f"NEEDS_REAUDIT={len(evidence_summary['needs_reaudit_ids'])}")
    if evidence_summary["domain_conflict_ids"]:
        warn_parts.append(f"DOMAIN_CONFLICT={len(evidence_summary['domain_conflict_ids'])}")
    subject_conflict_count = sum(1 for c in broker_bundle["conflicts"] if c.get("kind") == "conflict")
    if subject_conflict_count:
        warn_parts.append(f"CONFLICT={subject_conflict_count}")
    if warn_parts:
        warn_line = "⚠️ 要確認: " + " / ".join(warn_parts)
        candidate_card = f"{compact_card}\n{warn_line}" if compact_card else warn_line
        if compact_max_chars > 0 and len(candidate_card) > compact_max_chars:
            keep_len = max(0, compact_max_chars - len(warn_line) - 2)
            trimmed_card = compact_card[:keep_len].rstrip()
            compact_card = f"{trimmed_card}…\n{warn_line}" if trimmed_card else warn_line[:compact_max_chars]
        else:
            compact_card = candidate_card

    relation_card_max_chars = (
        0 if (compact_max_relations is None or compact_max_relations > COMPACT_CARD_MAX_RELATIONS) else compact_max_chars
    )
    relation_card = format_relation_map_card(
        question=cleaned,
        center_nodes=center_nodes,
        periphery_nodes=periphery_nodes,
        merged_edges=merged_edges,
        total_nodes_found=total_nodes_found,
        total_edges_found=total_edges_found,
        unique_edges_found=unique_edges_found,
        elapsed_ms=elapsed_ms,
        max_chars=relation_card_max_chars,
        max_relations=compact_max_relations,
        concepts=toolkit.concepts,
        kb_name=resolved_kb_name,
        evidence_results=evidence_results,
    )
    concepts_card = format_concepts_card(
        question=cleaned,
        center_nodes=center_nodes,
        periphery_nodes=periphery_nodes,
        total_nodes_found=total_nodes_found,
        elapsed_ms=elapsed_ms,
        max_chars=compact_max_chars,
        kb_name=resolved_kb_name,
    )
    thread_title = _clip_text(f"📚 詳細マップ: {cleaned}", 95)
    thread_chunks = format_detail_chunks(
        concepts=toolkit.concepts,
        seed_ids=center_ids,
        periphery_nodes=periphery_nodes,
        merged_edges=merged_edges,
        citations=citations,
        node_seed_neighbors=node_seed_neighbors,
        unique_edges_found=unique_edges_found,
        max_chunk_chars=THREAD_CHUNK_MAX_CHARS,
        skip_top_bridges=compact_max_bridges,
        evidence_results=evidence_results,
    )
    attachment_markdown = format_full_markdown_with_mermaid(
        question=cleaned,
        concepts=toolkit.concepts,
        seed_ids=center_ids,
        center_nodes=center_nodes,
        periphery_nodes=periphery_nodes,
        merged_edges=merged_edges,
        citations=citations,
        total_nodes_found=total_nodes_found,
        total_edges_found=total_edges_found,
        unique_edges_found=unique_edges_found,
        node_seed_neighbors=node_seed_neighbors,
        strand_counts=strand_counts,
        elapsed_ms=elapsed_ms,
        evidence_results=evidence_results,
        broker_context=broker_bundle["formatted"],
    )

    return GraphMapResult(
        question=cleaned,
        seed_ids=center_ids,
        center_nodes=center_nodes,
        periphery_nodes=periphery_nodes,
        edges=selected_edges,
        citations=citations,
        markdown=markdown,
        total_nodes_found=total_nodes_found,
        total_edges_found=total_edges_found,
        truncated_nodes=truncated_nodes,
        truncated_edges=truncated_edges,
        elapsed_ms=elapsed_ms,
        kb_concept_count=concept_count,
        ranking_mode="bm25",
        merged_edges=tuple(merged_edges),
        unique_edges_found=unique_edges_found,
        bridge_ids=bridge_ids,
        strand_counts=strand_counts,
        compact_card=compact_card,
        relation_card=relation_card,
        concepts_card=concepts_card,
        thread_title=thread_title,
        thread_chunks=tuple(thread_chunks),
        attachment_filename=attachment_filename,
        attachment_markdown=attachment_markdown,
        kb_name=resolved_kb_name,
        top_seed_score=top_seed_score,
        top_seed_coverage=top_seed_coverage,
        below_threshold=False,
        evidence_summary=evidence_summary,
        broker_context=broker_bundle["formatted"],
    )


def build_graph_map(
    toolkit: OkfKbToolkit,
    question: str,
    config: GraphMapConfig | None = None,
) -> GraphMapResult:
    """Build a deterministic 1-2 hop concept map using existing KB BM25 search and graph edges.

    FTO/patent concepts are excluded whenever ``toolkit`` was initialized with ``exclude_fto=True``.
    No LLM calls are performed.
    """
    t0 = time.perf_counter()
    cfg = config or GraphMapConfig()
    seed_top_k = _clamp_int(cfg.seed_top_k, default=3, minimum=1, maximum=10)

    cleaned = str(question or "").strip()
    if not cleaned:
        return _empty_result(toolkit, cleaned, t0)

    bm25_ranked, q_tokens = toolkit._search.rank_bm25(toolkit.bm25_index, cleaned)
    seed_rows = bm25_ranked[:seed_top_k]
    valid_rows = [(cid, float(score), matched) for cid, score, matched in seed_rows if cid in toolkit.concepts]
    if not valid_rows:
        return _empty_result(toolkit, cleaned, t0, below_threshold=True)

    _top_cid, top_score, top_matched = valid_rows[0]
    passed, coverage = _passes_seed_gate(top_score, top_matched, q_tokens, cfg.min_seed_score, cfg.min_seed_coverage)
    if not passed:
        return _empty_result(
            toolkit,
            cleaned,
            t0,
            top_seed_score=top_score,
            top_seed_coverage=coverage,
            below_threshold=True,
        )

    seed_ids = [cid for cid, _score, _matched in valid_rows]
    seed_scores = {cid: score for cid, score, _matched in valid_rows}
    return _build_graph_map_from_seeds(
        toolkit,
        cleaned,
        seed_ids,
        seed_scores,
        cfg,
        t0,
        top_seed_score=top_score,
        top_seed_coverage=coverage,
    )


def build_multi_kb_graph_map(
    toolkits: Sequence[OkfKbToolkit] | Mapping[str, OkfKbToolkit],
    question: str,
    config: GraphMapConfig | None = None,
) -> GraphMapResult:
    """Search seeds across multiple KBs using a shared BM25 IDF index and map the best KB.

    Using a shared global BM25 index makes scores comparable across KBs even when
    a domain term (e.g. "entropy" in ``kb-lw-hea``) appears in most documents of
    its own KB. If the top hit falls below ``min_seed_score`` or
    ``min_seed_coverage``, returns an empty ``below_threshold=True`` result so
    callers reply "not found" instead of noise.
    """
    t0 = time.perf_counter()
    cfg = config or GraphMapConfig(
        min_seed_score=DEFAULT_MIN_SEED_SCORE,
        min_seed_coverage=DEFAULT_MIN_SEED_COVERAGE,
    )
    seed_top_k = _clamp_int(cfg.seed_top_k, default=3, minimum=1, maximum=10)

    if isinstance(toolkits, Mapping):
        named_toolkits = list(toolkits.items())
    else:
        named_toolkits = [(tk.kb_root.name, tk) for tk in toolkits]

    cleaned = str(question or "").strip()
    if not named_toolkits:
        return _empty_result(None, cleaned, t0, kb_concept_count=0, below_threshold=True)

    total_concepts = sum(tk.concept_count for _name, tk in named_toolkits)
    if not cleaned:
        return _empty_result(None, cleaned, t0, kb_concept_count=total_concepts)

    if len(named_toolkits) == 1:
        only_name, only_tk = named_toolkits[0]
        res = build_graph_map(only_tk, cleaned, cfg)
        if not res.below_threshold and res.kb_name != only_name:
            return GraphMapResult(**{**res.__dict__, "kb_name": only_name})
        return res

    search_mod = named_toolkits[0][1]._search
    combined_concepts: dict[str, dict[str, Any]] = {}
    key_to_kb: dict[str, tuple[str, OkfKbToolkit, str]] = {}
    for idx, (kb_name, tk) in enumerate(named_toolkits):
        prefix = f"{idx}:{kb_name}::"
        for cid, concept in tk.concepts.items():
            key = prefix + cid
            combined_concepts[key] = concept
            key_to_kb[key] = (kb_name, tk, cid)

    global_index = search_mod.build_bm25_index(combined_concepts)
    ranked, q_tokens = search_mod.rank_bm25(global_index, cleaned)
    if not ranked:
        return _empty_result(None, cleaned, t0, kb_concept_count=total_concepts, below_threshold=True)

    top_key, top_score_raw, top_matched = ranked[0]
    top_score = float(top_score_raw)
    passed, coverage = _passes_seed_gate(top_score, top_matched, q_tokens, cfg.min_seed_score, cfg.min_seed_coverage)
    if not passed:
        return _empty_result(
            None,
            cleaned,
            t0,
            kb_concept_count=total_concepts,
            top_seed_score=top_score,
            top_seed_coverage=coverage,
            below_threshold=True,
        )

    best_kb_name, best_tk, _top_cid = key_to_kb[top_key]
    seed_ids: list[str] = []
    seed_scores: dict[str, float] = {}
    for key, score, _matched in ranked:
        kb_name, _tk, cid = key_to_kb[key]
        if kb_name != best_kb_name:
            continue
        if cid not in seed_scores:
            seed_ids.append(cid)
            seed_scores[cid] = float(score)
        if len(seed_ids) >= seed_top_k:
            break

    return _build_graph_map_from_seeds(
        best_tk,
        cleaned,
        seed_ids,
        seed_scores,
        cfg,
        t0,
        kb_name=best_kb_name,
        kb_concept_count=total_concepts,
        top_seed_score=top_score,
        top_seed_coverage=coverage,
    )
