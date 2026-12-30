"""Tool registry and OKF-KB read/search/expand toolkit reusing plugins/knowledge-shelf."""

from __future__ import annotations

import collections
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._kb_loader import load_knowledge_shelf_modules


@dataclass(frozen=True)
class ToolResult:
    """Structured outcome of a single tool invocation."""

    content: str
    summary: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSpec:
    """Tool metadata and execution handler exposed to ReactAgent."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], ToolResult]


class ToolRegistry:
    """Simple registry for ReACT tools with prompt-friendly descriptions."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def describe_for_prompt(self) -> str:
        lines: list[str] = []
        for spec in self._tools.values():
            schema_txt = json.dumps(spec.parameters_schema, ensure_ascii=False)
            lines.append(f"- {spec.name}: {spec.description}\n  引数スキーマ: {schema_txt}")
        return "\n".join(lines)

    def execute(self, name: str, args: dict[str, Any]) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            available = ", ".join(self._tools.keys())
            return ToolResult(
                content=f"未知のツール '{name}' です。利用可能: {available}",
                summary=f"未知のツール: {name}",
                meta={"error": "unknown_tool", "tool": name},
            )
        return spec.handler(args)


def _clamp_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _format_id_preview(ids: list[str], limit: int = 3) -> str:
    if not ids:
        return ""
    head = ", ".join(ids[:limit])
    if len(ids) > limit:
        return f"{head}, ..."
    return head


class OkfKbToolkit:
    """Cold-RAG OKF-KB toolkit wrapping plugins/knowledge-shelf with FTO/patent exclusion."""

    def __init__(
        self,
        kb_root: Path | str,
        *,
        exclude_fto: bool = True,
        embed_backend: Any | None = None,
        max_concept_chars: int = 1600,
        max_links: int = 12,
    ) -> None:
        self._okf, self._search, self._select = load_knowledge_shelf_modules()
        self.kb_root = Path(kb_root).expanduser().resolve()
        self.exclude_fto = exclude_fto
        self.max_concept_chars = max(200, max_concept_chars)
        self.max_links = max(1, max_links)

        self.concepts: dict[str, dict[str, Any]]
        self.edges: list[dict[str, str]]
        self.concepts, self.edges = self._okf.load_kb(self.kb_root, exclude_fto=exclude_fto)
        self.bm25_index: dict[str, Any] = self._search.build_bm25_index(self.concepts)

        self._embed_backend = embed_backend
        self._doc_ids: list[str] = []
        self._doc_vectors: list[list[float]] = []
        if embed_backend is not None:
            ok, _reason = embed_backend.available()
            if ok:
                self._doc_ids, self._doc_vectors, _meta = self._search.load_or_build_concept_embeddings(
                    self.concepts,
                    embed_backend,
                )

        self._links_by_src: dict[str, dict[str, list[str]]] = collections.defaultdict(
            lambda: {etype: [] for etype in self._okf.ALL_EDGE_TYPES}
        )
        for edge in self.edges:
            etype = edge["type"]
            if etype in self._links_by_src[edge["src"]]:
                self._links_by_src[edge["src"]][etype].append(edge["dst"])
        for src_links in self._links_by_src.values():
            for dsts in src_links.values():
                dsts.sort()

    @property
    def concept_count(self) -> int:
        return len(self.concepts)

    def _one_sentence_summary(self, concept: dict[str, Any]) -> str:
        raw = str(concept.get("claim") or "").strip() or str(concept.get("description") or "").strip()
        return self._select.extract_first_sentence(raw, max_chars=120)

    def _format_link_lines(
        self,
        links: dict[str, list[str]],
        *,
        max_links: int | None = None,
    ) -> tuple[list[str], int, int]:
        """Format typed relation links as capped title (id) entries with no body text."""
        limit = self.max_links if max_links is None else max(1, max_links)
        link_lines: list[str] = []
        shown = 0
        total = 0
        for etype in self._okf.ALL_EDGE_TYPES:
            dsts = links.get(etype, [])
            if not dsts:
                continue
            total += len(dsts)
            remaining = limit - shown
            if remaining <= 0:
                continue
            picked = dsts[:remaining]
            labels: list[str] = []
            for dst in picked:
                nc = self.concepts.get(dst)
                if nc is not None:
                    labels.append(f"{nc['title']} ({dst})")
                else:
                    labels.append(dst)
            suffix = f", ...（他 {len(dsts) - len(picked)} 件）" if len(dsts) > len(picked) else ""
            link_lines.append(f"- {etype}: {', '.join(labels)}{suffix}")
            shown += len(picked)
        omitted = max(0, total - shown)
        if omitted > 0:
            link_lines.append(
                f"…（関連リンク計 {total} 件中 {omitted} 件を省略。絞り込みには follow_links の edge_types / limit を使用してください）"
            )
        return link_lines, shown, omitted

    def _neighbor_ids(self, cid: str) -> list[str]:
        links = self._links_by_src.get(cid, {})
        ordered: list[str] = []
        seen: set[str] = set()
        for etype in self._okf.ALL_EDGE_TYPES:
            for dst in links.get(etype, []):
                if dst not in seen:
                    seen.add(dst)
                    ordered.append(dst)
        return ordered

    def search_kb(self, query: str, top_k: int = 5) -> ToolResult:
        cleaned = str(query or "").strip()
        if not cleaned:
            return ToolResult(
                content="検索クエリが空です。キーワードを指定してください。",
                summary="空クエリ",
                meta={"concept_ids": [], "hit_count": 0},
            )
        k = _clamp_int(top_k, default=5, minimum=1, maximum=10)
        bm25_ranked, q_tokens = self._search.rank_bm25(self.bm25_index, cleaned)

        ranking_mode = "bm25"
        score_rows: list[tuple[str, float, list[str]]] = []
        if self._embed_backend is not None and self._doc_ids and self._doc_vectors:
            emb_ranked, _ = self._search.rank_embeddings(self._doc_ids, self._doc_vectors, self._embed_backend, cleaned)
            fused = self._search.reciprocal_rank_fusion(
                {
                    "bm25": [cid for cid, _, _ in bm25_ranked[: max(k * 4, 20)]],
                    "embed": [cid for cid, _ in emb_ranked[: max(k * 4, 20)]],
                }
            )
            matched_map = {cid: toks for cid, _, toks in bm25_ranked}
            ranking_mode = "hybrid_rrf"
            for cid, rrf_score, _rmap in fused[:k]:
                score_rows.append((cid, rrf_score, matched_map.get(cid, [])))
        else:
            score_rows = bm25_ranked[:k]

        if not score_rows:
            return ToolResult(
                content=f"'{cleaned}' に一致する概念は見つかりませんでした。",
                summary="該当なし",
                meta={"concept_ids": [], "hit_count": 0, "mode": ranking_mode, "q_tokens": q_tokens},
            )

        lines = [f"検索クエリ '{cleaned}' の上位 {len(score_rows)} 件（mode={ranking_mode}）:"]
        hit_ids: list[str] = []
        for rank, (cid, score, matched) in enumerate(score_rows, start=1):
            concept = self.concepts[cid]
            hit_ids.append(cid)
            summary_line = self._one_sentence_summary(concept)
            matched_txt = f" / 一致語: {', '.join(matched)}" if matched else ""
            lines.append(f"{rank}. {concept['title']} ({cid}) [score={score:.4f}{matched_txt}]")
            if summary_line:
                lines.append(f"   {summary_line}")

        return ToolResult(
            content="\n".join(lines),
            summary=f"{len(hit_ids)}件ヒット ({_format_id_preview(hit_ids)})",
            meta={
                "concept_ids": hit_ids,
                "hit_count": len(hit_ids),
                "mode": ranking_mode,
                "q_tokens": q_tokens,
            },
        )

    def _suggest_similar_ids(self, raw_id: str, limit: int = 3) -> list[str]:
        query = raw_id.replace("-", " ").replace("_", " ").strip()
        if not query:
            return []
        ranked, _ = self._search.rank_bm25(self.bm25_index, query)
        return [cid for cid, _, _ in ranked[:limit]]

    def get_concept(self, concept_id: str, mode: str = "compact") -> ToolResult:
        cid = str(concept_id or "").strip()
        if cid.endswith(".md"):
            cid = cid[:-3]
        resolved_mode = "full" if str(mode).strip().lower() == "full" else "compact"

        if not cid or cid not in self.concepts:
            suggestions = self._suggest_similar_ids(cid)
            hint = f" 近い候補: {', '.join(suggestions)}" if suggestions else ""
            return ToolResult(
                content=f"概念 '{cid}' は見つかりませんでした（または除外対象）。{hint}",
                summary=f"未発見: {cid or '(empty)'}",
                meta={"concept_id": cid, "found": False, "suggestions": suggestions},
            )

        concept = self.concepts[cid]
        links = self._links_by_src.get(cid, {etype: [] for etype in self._okf.ALL_EDGE_TYPES})
        total_links = sum(len(v) for v in links.values())
        link_lines, shown_links, omitted_links = self._format_link_lines(links)
        all_link_ids = self._neighbor_ids(cid)
        if all_link_ids:
            link_summary = f" / 関連リンク {total_links}件 ({_format_id_preview(all_link_ids, 2)})"
        else:
            link_summary = ""

        if resolved_mode == "compact":
            text = self._select.format_concept_block(
                concept,
                card_format="compact",
                neighbor_ids=None,
            )
            if link_lines:
                text += "\n\n### 関連リンク\n" + "\n".join(link_lines)
            return ToolResult(
                content=text,
                summary=f"取得完了: {concept['title']} ({cid}){link_summary}",
                meta={
                    "concept_id": cid,
                    "found": True,
                    "mode": "compact",
                    "links": links,
                    "links_total": total_links,
                    "links_shown": shown_links,
                    "links_omitted": omitted_links,
                },
            )

        parts = [f"### {concept['title']} ({cid})"]
        desc = str(concept.get("description") or "").strip()
        if desc:
            parts.append(f"概要: {desc}")
        tags = concept.get("tags") or []
        if tags:
            parts.append(f"タグ: {', '.join(str(t) for t in tags)}")
        aliases = concept.get("aliases") or []
        if aliases:
            parts.append(f"別名: {', '.join(str(a) for a in aliases)}")

        abs_path = Path(str(concept.get("abs_path") or ""))
        section_loaded = False
        if abs_path.is_file():
            raw_md = abs_path.read_text(encoding="utf-8", errors="replace")
            _fm, body = self._okf.parse_frontmatter(raw_md)
            sections = self._okf.split_sections(body)
            for sec_name, sec_body in sections.items():
                if sec_name == "関連概念":
                    continue
                cleaned_body = sec_body.strip()
                if cleaned_body:
                    parts.append(f"## {sec_name}\n{cleaned_body}")
                    section_loaded = True

        if not section_loaded:
            claim = str(concept.get("claim") or "").strip()
            if claim:
                parts.append(f"主張: {claim}")

        body_text = "\n\n".join(parts)
        truncated = False
        if len(body_text) > self.max_concept_chars:
            body_text = body_text[: self.max_concept_chars].rstrip() + "\n…（以下省略）"
            truncated = True

        if link_lines:
            body_text += "\n\n### 関連リンク\n" + "\n".join(link_lines)

        return ToolResult(
            content=body_text,
            summary=f"取得完了: {concept['title']} ({cid}){link_summary}",
            meta={
                "concept_id": cid,
                "found": True,
                "mode": "full",
                "truncated": truncated,
                "links": links,
                "links_total": total_links,
                "links_shown": shown_links,
                "links_omitted": omitted_links,
            },
        )

    def expand_links(self, concept_id: str, hops: int = 1, limit: int = 15) -> ToolResult:
        cid = str(concept_id or "").strip()
        if cid.endswith(".md"):
            cid = cid[:-3]
        max_hops = _clamp_int(hops, default=1, minimum=1, maximum=2)
        max_items = _clamp_int(limit, default=15, minimum=1, maximum=30)

        if not cid or cid not in self.concepts:
            suggestions = self._suggest_similar_ids(cid)
            hint = f" 近い候補: {', '.join(suggestions)}" if suggestions else ""
            return ToolResult(
                content=f"概念 '{cid}' は見つかりませんでした（または除外対象）。{hint}",
                summary=f"未発見: {cid or '(empty)'}",
                meta={"concept_id": cid, "found": False, "discovered_ids": []},
            )

        hop_map, _used_edges = self._select.expand_subgraph(
            [cid],
            self.edges,
            set(self._okf.ALL_EDGE_TYPES),
            max_hops=max_hops,
        )
        discovered_by_hop: dict[int, list[str]] = collections.defaultdict(list)
        for node_id, dist in hop_map.items():
            if dist > 0:
                discovered_by_hop[dist].append(node_id)
        for dist in discovered_by_hop:
            discovered_by_hop[dist].sort()

        discovered_ids = [nid for dist in sorted(discovered_by_hop) for nid in discovered_by_hop[dist]]
        if not discovered_ids:
            return ToolResult(
                content=f"概念 '{cid}' から {max_hops} hop 以内に到達できる関連概念はありません。",
                summary=f"{cid}: 関連概念 0件",
                meta={"concept_id": cid, "hops": max_hops, "discovered_ids": [], "found": True},
            )

        lines = [f"起点 '{cid}' からの関連概念展開（hops={max_hops}, limit={max_items}）:"]
        shown = 0
        for dist in sorted(discovered_by_hop):
            if shown >= max_items:
                break
            lines.append(f"[hop {dist}]")
            for nid in discovered_by_hop[dist]:
                if shown >= max_items:
                    break
                nc = self.concepts[nid]
                summary_line = self._select.extract_first_sentence(
                    str(nc.get("claim") or "").strip() or str(nc.get("description") or "").strip(),
                    max_chars=80,
                )
                if summary_line:
                    lines.append(f"- {nc['title']} ({nid}): {summary_line}")
                else:
                    lines.append(f"- {nc['title']} ({nid})")
                shown += 1

        omitted = max(0, len(discovered_ids) - shown)
        if omitted > 0:
            lines.append(f"…（他 {omitted} 件の関連概念を省略。必要なら follow_links で edge_types を指定してください）")

        return ToolResult(
            content="\n".join(lines),
            summary=f"{len(discovered_ids)}件展開 ({_format_id_preview(discovered_ids)})",
            meta={
                "concept_id": cid,
                "hops": max_hops,
                "found": True,
                "discovered_ids": discovered_ids,
                "omitted": omitted,
            },
        )

    def follow_links(
        self,
        concept_id: str,
        edge_types: list[str] | None = None,
        hops: int = 1,
        limit: int = 15,
    ) -> ToolResult:
        """Follow explicit KB graph edges from ``concept_id`` (FTO/patent excluded via loaded graph)."""
        cid = str(concept_id or "").strip()
        if cid.endswith(".md"):
            cid = cid[:-3]
        max_hops = _clamp_int(hops, default=1, minimum=1, maximum=2)
        max_edges = _clamp_int(limit, default=15, minimum=1, maximum=30)

        allowed_all = set(self._okf.ALL_EDGE_TYPES)
        if isinstance(edge_types, list) and edge_types:
            active_types = [t for t in (str(x).strip() for x in edge_types) if t in allowed_all]
        else:
            active_types = list(self._okf.ALL_EDGE_TYPES)
        # Preserve deterministic order and deduplicate
        active_types = list(dict.fromkeys(active_types))

        if not cid or cid not in self.concepts:
            suggestions = self._suggest_similar_ids(cid)
            hint = f" 近い候補: {', '.join(suggestions)}" if suggestions else ""
            return ToolResult(
                content=f"概念 '{cid}' は見つかりませんでした（または除外対象）。{hint}",
                summary=f"未発見: {cid or '(empty)'}",
                meta={"concept_id": cid, "found": False, "discovered_ids": [], "edges": []},
            )

        if not active_types:
            return ToolResult(
                content=f"有効な edge_types が指定されていません。利用可能: {', '.join(self._okf.ALL_EDGE_TYPES)}",
                summary="無効な edge_types",
                meta={"concept_id": cid, "found": True, "edge_types": [], "discovered_ids": [], "edges": []},
            )

        active_set = set(active_types)
        adj: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
        for edge in self.edges:
            if edge["type"] in active_set and edge["src"] in self.concepts and edge["dst"] in self.concepts:
                adj[edge["src"]].append((edge["dst"], edge["type"]))
        for src in adj:
            adj[src].sort()

        visited_hop: dict[str, int] = {cid: 0}
        queue: collections.deque[str] = collections.deque([cid])
        edges_by_hop: dict[int, list[dict[str, str]]] = collections.defaultdict(list)
        seen_edge: set[tuple[str, str, str]] = set()
        discovered_ids: list[str] = []

        while queue:
            cur = queue.popleft()
            cur_hop = visited_hop[cur]
            if cur_hop >= max_hops:
                continue
            for dst, etype in adj.get(cur, []):
                ekey = (cur, dst, etype)
                if ekey not in seen_edge:
                    seen_edge.add(ekey)
                    edges_by_hop[cur_hop + 1].append({"src": cur, "dst": dst, "type": etype})
                if dst not in visited_hop:
                    visited_hop[dst] = cur_hop + 1
                    discovered_ids.append(dst)
                    queue.append(dst)

        followed_edges = [e for dist in sorted(edges_by_hop) for e in edges_by_hop[dist]]
        if not followed_edges:
            return ToolResult(
                content=f"概念 '{cid}' から指定エッジ ({', '.join(active_types)}) で {max_hops} hop 以内に辿れる関連概念はありません。",
                summary=f"{cid}: 該当エッジ 0件",
                meta={
                    "concept_id": cid,
                    "hops": max_hops,
                    "edge_types": active_types,
                    "discovered_ids": [],
                    "edges": [],
                    "found": True,
                },
            )

        lines = [f"起点 '{cid}' からのエッジ追跡（hops={max_hops}, edge_types={', '.join(active_types)}, limit={max_edges}）:"]
        shown = 0
        for dist in sorted(edges_by_hop):
            if shown >= max_edges:
                break
            lines.append(f"[hop {dist}]")
            for edge in edges_by_hop[dist]:
                if shown >= max_edges:
                    break
                dst = edge["dst"]
                nc = self.concepts[dst]
                summary_line = self._select.extract_first_sentence(
                    str(nc.get("claim") or "").strip() or str(nc.get("description") or "").strip(),
                    max_chars=60,
                )
                prefix = f"- {edge['src']} -[{edge['type']}]-> {nc['title']} ({dst})"
                lines.append(f"{prefix}: {summary_line}" if summary_line else prefix)
                shown += 1

        omitted = max(0, len(followed_edges) - shown)
        if omitted > 0:
            lines.append(f"…（他 {omitted} エッジ省略。edge_types の絞り込みや別の起点を利用してください）")

        return ToolResult(
            content="\n".join(lines),
            summary=f"{len(followed_edges)}エッジ / {len(discovered_ids)}概念 ({_format_id_preview(discovered_ids)})",
            meta={
                "concept_id": cid,
                "hops": max_hops,
                "edge_types": active_types,
                "found": True,
                "discovered_ids": discovered_ids,
                "edges": followed_edges[:max_edges],
                "total_edges": len(followed_edges),
                "omitted_edges": omitted,
            },
        )

    def register_tools(self, registry: ToolRegistry) -> None:
        registry.register(
            ToolSpec(
                name="search_kb",
                description="OKF 知識ベースからキーワードで概念を検索し、上位候補の ID・タイトル・1文要約を返します。",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "検索クエリ（日本語・英語可）"},
                        "top_k": {"type": "integer", "description": "返す件数（1〜10、既定 5）"},
                    },
                    "required": ["query"],
                },
                handler=lambda args: self.search_kb(str(args.get("query") or ""), args.get("top_k", 5)),
            )
        )
        registry.register(
            ToolSpec(
                name="get_concept",
                description=(
                    "指定した概念 ID の要約＋関連リンク一覧（compact・既定）を取得します。"
                    "詳細な本文が本当に必要な場合のみ mode='full' を明示してください。"
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "concept_id": {"type": "string", "description": "取得する概念 ID"},
                        "mode": {
                            "type": "string",
                            "enum": ["compact", "full"],
                            "description": "取得詳細度（既定 compact。本文が必要な時のみ full）",
                        },
                    },
                    "required": ["concept_id"],
                },
                handler=lambda args: self.get_concept(str(args.get("concept_id") or ""), str(args.get("mode", "compact"))),
            )
        )
        registry.register(
            ToolSpec(
                name="expand_links",
                description="指定した概念 ID から related / inline / related_in リンクを BFS 展開して関連概念を列挙します。",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "concept_id": {"type": "string", "description": "起点となる概念 ID"},
                        "hops": {"type": "integer", "description": "展開するホップ数（1〜2、既定 1）"},
                        "limit": {"type": "integer", "description": "返す上限件数（1〜30、既定 15）"},
                    },
                    "required": ["concept_id"],
                },
                handler=lambda args: self.expand_links(
                    str(args.get("concept_id") or ""),
                    args.get("hops", 1),
                    args.get("limit", 15),
                ),
            )
        )
        registry.register(
            ToolSpec(
                name="follow_links",
                description=(
                    "指定した概念 ID から知識グラフの明示エッジ（related / inline / related_in）を辿り、"
                    "関係種別付きで関連概念と1文要約を返します（FTO/特許は除外）。"
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "concept_id": {"type": "string", "description": "起点となる概念 ID"},
                        "edge_types": {
                            "type": "array",
                            "items": {"type": "string", "enum": ["related", "inline", "related_in"]},
                            "description": "辿るエッジ種別（省略時は全種別）",
                        },
                        "hops": {"type": "integer", "description": "辿るホップ数（1〜2、既定 1）"},
                        "limit": {"type": "integer", "description": "返すエッジ上限数（1〜30、既定 15）"},
                    },
                    "required": ["concept_id"],
                },
                handler=lambda args: self.follow_links(
                    str(args.get("concept_id") or ""),
                    args.get("edge_types") if isinstance(args.get("edge_types"), list) else None,
                    args.get("hops", 1),
                    args.get("limit", 15),
                ),
            )
        )
