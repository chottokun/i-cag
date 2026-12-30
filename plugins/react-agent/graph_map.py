"""Deterministic graph-map builder over OKF-KB concept graphs (no LLM required)."""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass
from typing import Any

from .tools import OkfKbToolkit, _clamp_int


@dataclass(frozen=True)
class GraphMapConfig:
    """Configuration for deterministic seed-and-expand graph mapping."""

    seed_top_k: int = 3
    hops: int = 2
    max_nodes: int = 40
    max_edges: int = 60
    edge_types: tuple[str, ...] | None = None
    summary_max_chars: int = 120


@dataclass(frozen=True)
class GraphMapNode:
    """A concept node placed in the deterministic graph map."""

    concept_id: str
    title: str
    summary: str
    hop: int
    score: float | None = None


@dataclass(frozen=True)
class GraphMapEdge:
    """A directed typed relation edge inside the deterministic graph map."""

    src: str
    dst: str
    edge_type: str
    hop: int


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

    def to_dict(self) -> dict[str, Any]:
        """Serialize the graph map result to a JSON-compatible dictionary."""
        return {
            "question": self.question,
            "seed_ids": self.seed_ids,
            "ranking_mode": self.ranking_mode,
            "kb_concept_count": self.kb_concept_count,
            "total_nodes_found": self.total_nodes_found,
            "total_edges_found": self.total_edges_found,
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
            "citations": self.citations,
            "narration": self.narration,
        }


def _short_summary(toolkit: OkfKbToolkit, concept: dict[str, Any], max_chars: int) -> str:
    raw = str(concept.get("claim") or "").strip() or str(concept.get("description") or "").strip()
    return str(toolkit._select.extract_first_sentence(raw, max_chars=max_chars))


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
    if edges:
        for edge in edges:
            src_title = str(concepts.get(edge.src, {}).get("title") or edge.src)
            dst_title = str(concepts.get(edge.dst, {}).get("title") or edge.dst)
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
    max_hops = _clamp_int(cfg.hops, default=2, minimum=1, maximum=2)
    max_nodes = _clamp_int(cfg.max_nodes, default=40, minimum=1, maximum=200)
    max_edges = _clamp_int(cfg.max_edges, default=60, minimum=1, maximum=300)
    summary_chars = _clamp_int(cfg.summary_max_chars, default=120, minimum=20, maximum=400)

    cleaned = str(question or "").strip()
    if not cleaned:
        markdown = format_graph_map_markdown(
            concepts=toolkit.concepts,
            center_nodes=[],
            periphery_nodes=[],
            edges=[],
            citations=[],
            total_nodes_found=0,
            total_edges_found=0,
            truncated_nodes=False,
            truncated_edges=False,
        )
        return GraphMapResult(
            question=cleaned,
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
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            kb_concept_count=toolkit.concept_count,
            ranking_mode="bm25",
        )

    bm25_ranked, _q_tokens = toolkit._search.rank_bm25(toolkit.bm25_index, cleaned)
    seed_rows = bm25_ranked[:seed_top_k]
    seed_ids = [cid for cid, _score, _matched in seed_rows if cid in toolkit.concepts]
    seed_scores = {cid: float(score) for cid, score, _matched in seed_rows if cid in toolkit.concepts}

    if not seed_ids:
        markdown = format_graph_map_markdown(
            concepts=toolkit.concepts,
            center_nodes=[],
            periphery_nodes=[],
            edges=[],
            citations=[],
            total_nodes_found=0,
            total_edges_found=0,
            truncated_nodes=False,
            truncated_edges=False,
        )
        return GraphMapResult(
            question=cleaned,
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
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            kb_concept_count=toolkit.concept_count,
            ranking_mode="bm25",
        )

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

    # Rank periphery deterministically: closer hop first, then more connections from seeds, then lexicographical ID.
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
        )
        for cid in center_ids
    ]
    periphery_nodes = [
        GraphMapNode(
            concept_id=cid,
            title=str(toolkit.concepts[cid]["title"]),
            summary=_short_summary(toolkit, toolkit.concepts[cid], summary_chars),
            hop=visited_hop[cid],
        )
        for cid in selected_periphery_ids
    ]

    # Select edges within the kept subgraph; prioritize seed-to-seed edges, then hop, then deterministic tuple order.
    total_edges_found = len(discovered_edges)
    kept_edge_items = [
        (src, dst, etype, ehop)
        for (src, dst, etype), ehop in discovered_edges.items()
        if src in selected_node_set and dst in selected_node_set
    ]
    kept_edge_items.sort(
        key=lambda item: (
            0 if (item[0] in seed_set and item[1] in seed_set) else 1,
            item[3],
            item[0],
            item[2],
            item[1],
        )
    )
    selected_edges = [GraphMapEdge(src=src, dst=dst, edge_type=etype, hop=ehop) for src, dst, etype, ehop in kept_edge_items[:max_edges]]
    truncated_edges = total_edges_found > len(selected_edges)

    citations = list(center_ids) + list(selected_periphery_ids)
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
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        kb_concept_count=toolkit.concept_count,
        ranking_mode="bm25",
    )
