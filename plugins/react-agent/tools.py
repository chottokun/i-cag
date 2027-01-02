"""Tool registry and OKF-KB read/search/expand toolkit reusing plugins/knowledge-shelf."""

from __future__ import annotations

import collections
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._kb_loader import load_cognitive_circuit_modules, load_knowledge_shelf_modules


def _load_evidence_context_module() -> Any:
    """Lazy-load sibling evidence_context.py by file path without mutating loader lists."""
    pkg_name = __package__ or "react_agent"
    mod_name = f"{pkg_name}.evidence_context"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    mod_path = Path(__file__).resolve().parent / "evidence_context.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_name} from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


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
        self._evidence_index: Any | None = None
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
        needs_reaudit_ids: list[str] = []
        conflict_ids: list[str] = []
        for rank, (cid, score, matched) in enumerate(score_rows, start=1):
            concept = self.concepts[cid]
            hit_ids.append(cid)
            badges: list[str] = []
            if bool(concept.get("needs_reaudit")):
                needs_reaudit_ids.append(cid)
                badges.append("[NEEDS_REAUDIT]")
            if bool(concept.get("flag_domain_conflict")):
                conflict_ids.append(cid)
                badges.append("[DOMAIN_CONFLICT]")
            badge_txt = f" {' '.join(badges)}" if badges else ""
            summary_line = self._one_sentence_summary(concept)
            matched_txt = f" / 一致語: {', '.join(matched)}" if matched else ""
            lines.append(f"{rank}. {concept['title']} ({cid}) [score={score:.4f}{matched_txt}]{badge_txt}")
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
                "needs_reaudit_ids": needs_reaudit_ids,
                "conflict_ids": conflict_ids,
            },
        )

    def _suggest_similar_ids(self, raw_id: str, limit: int = 3) -> list[str]:
        query = raw_id.replace("-", " ").replace("_", " ").strip()
        if not query:
            return []
        ranked, _ = self._search.rank_bm25(self.bm25_index, query)
        return [cid for cid, _, _ in ranked[:limit]]

    def build_broker_context(self, concept_ids: Sequence[str] | None = None) -> dict[str, Any]:
        """Order concepts by epistemic authority + chronology and surface conflicts/flags."""
        _ws_mod, broker_mod, _fail_mod = load_cognitive_circuit_modules()
        items = broker_mod.memory_items_from_okf_concepts(self.concepts, concept_ids)
        ordered = broker_mod.order_for_presentation(items)
        conflicts = broker_mod.detect_subject_conflicts(ordered)
        formatted = broker_mod.format_broker_context(ordered)
        return {
            "ordered_ids": [it.item_id for it in ordered],
            "conflicts": conflicts,
            "needs_reaudit_ids": sorted({it.item_id for it in ordered if it.needs_reaudit}),
            "domain_conflict_ids": sorted({it.item_id for it in ordered if it.flag_domain_conflict}),
            "formatted": formatted,
        }

    def get_evidence_index(self) -> Any:
        """Return lazily constructed EvidenceContextIndex for this toolkit."""
        if self._evidence_index is None:
            ev_mod = _load_evidence_context_module()
            self._evidence_index = ev_mod.EvidenceContextIndex(
                self.kb_root,
                self.concepts,
                self.edges,
                exclude_fto=self.exclude_fto,
                fto_checker=self._okf.is_fto_or_patent_concept,
            )
        return self._evidence_index

    def _build_provenance_meta(self, ev_res: Any) -> dict[str, Any]:
        if not ev_res.found or ev_res.provenance is None:
            return {}
        prov = ev_res.provenance
        return {
            "basis": prov.basis,
            "generated_at": prov.generated_at.raw if prov.generated_at else None,
            "generated_by": prov.generated_by,
            "verified_at": prov.verified_at.raw if prov.verified_at else None,
            "verified_by": prov.verified_by,
            "recorded_at": prov.recorded_at.raw if prov.recorded_at else None,
            "event_at": prov.event_at.raw if prov.event_at else None,
            "event_precision": prov.event_at.precision if prov.event_at else None,
            "sources_count": len(prov.sources),
            "source_ids": [s.source_id for s in prov.sources],
            "explicit_relations_count": len(ev_res.explicit_relations) + ev_res.omitted_explicit,
            "stub_count": len(ev_res.stub_references),
            "needs_reaudit": bool(prov.needs_reaudit),
            "flag_domain_conflict": bool(prov.flag_domain_conflict),
        }

    def evidence_context(
        self,
        concept_id: str,
        *,
        as_of: str | None = None,
        event_as_of: str | None = None,
        relation_filter: str | None = None,
        include_inferred: bool = True,
        include_stubs: bool = False,
        max_depth: int = 2,
        max_relations: int = 20,
    ) -> ToolResult:
        """Return temporal, provenance, explicit/inferred relations, and body links for ``concept_id``."""
        cid = str(concept_id or "").strip()
        if cid.endswith(".md"):
            cid = cid[:-3]
        depth_limit = _clamp_int(max_depth, default=2, minimum=1, maximum=3)
        rel_limit = _clamp_int(max_relations, default=20, minimum=1, maximum=50)

        if not cid or cid not in self.concepts:
            suggestions = self._suggest_similar_ids(cid)
            hint = f" 近い候補: {', '.join(suggestions)}" if suggestions else ""
            return ToolResult(
                content=f"概念 '{cid}' は見つかりませんでした（または除外対象）。{hint}",
                summary=f"未発見: {cid or '(empty)'}",
                meta={
                    "concept_id": cid,
                    "found": False,
                    "discovered_ids": [],
                    "suggestions": suggestions,
                },
            )

        ev_mod = _load_evidence_context_module()
        ev_idx = self.get_evidence_index()
        res = ev_idx.query(
            cid,
            as_of=as_of,
            event_as_of=event_as_of,
            relation_filter=relation_filter,
            include_inferred=bool(include_inferred),
            include_stubs=bool(include_stubs),
            max_depth=depth_limit,
            max_relations=rel_limit,
        )
        text = ev_mod.format_evidence_context_text(
            res,
            self.concepts,
            max_sources=ev_mod.DEFAULT_MAX_SOURCES,
            include_stubs=bool(include_stubs),
        )
        discovered_ids: list[str] = []
        seen_ids: set[str] = set()
        for rel in (*res.explicit_relations, *res.inferred_relations, *res.body_links):
            if rel.dst_is_stub:
                continue
            if rel.dst in self.concepts and rel.dst not in seen_ids:
                seen_ids.add(rel.dst)
                discovered_ids.append(rel.dst)

        exp_total = len(res.explicit_relations) + res.omitted_explicit
        inf_total = len(res.inferred_relations) + res.omitted_inferred
        body_total = len(res.body_links) + res.omitted_body_links
        summary = f"根拠確認: {self.concepts[cid]['title']} ({cid}) [明示{exp_total}/推論{inf_total}/本文{body_total}]"
        return ToolResult(
            content=text,
            summary=summary,
            meta={
                "concept_id": cid,
                "found": True,
                "discovered_ids": discovered_ids,
                "explicit_count": exp_total,
                "inferred_count": inf_total,
                "body_link_count": body_total,
                "stub_count": len(res.stub_references),
                "as_of": as_of,
                "event_as_of": event_as_of,
                "rule_warnings": list(res.rule_warnings),
                "provenance": self._build_provenance_meta(res),
            },
        )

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

        ev_mod = _load_evidence_context_module()
        ev_idx = self.get_evidence_index()
        ev_res = ev_idx.query(
            cid,
            include_inferred=False,
            include_stubs=False,
            max_depth=1,
            max_relations=5,
        )
        prov_block = ev_mod.format_concept_provenance_block(ev_res, max_sources=3, max_relations=5)
        prov_meta = self._build_provenance_meta(ev_res)

        if resolved_mode == "compact":
            text = self._select.format_concept_block(
                concept,
                card_format="compact",
                neighbor_ids=None,
            )
            if prov_block:
                text += "\n\n" + prov_block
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
                    "provenance": prov_meta,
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

        if prov_block:
            body_text += "\n\n" + prov_block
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
                "provenance": prov_meta,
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
        registry.register(
            ToolSpec(
                name="evidence_context",
                description=(
                    "指定した概念 ID の時間軸（記録時刻・出来事時刻）、出典・根拠区分、"
                    "明示関係、規則による推論関係（逆関係・対称・推移・経路付き）、本文リンクを返します。"
                    "不明な出来事時刻は不明と明記し、未作成概念（stub）は実体と区別します。"
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "concept_id": {"type": "string", "description": "対象となる概念 ID"},
                        "as_of": {"type": "string", "description": "記録時刻の上限フィルタ（YYYY / YYYY-MM / YYYY-MM-DD / ISO8601）"},
                        "event_as_of": {
                            "type": "string",
                            "description": "出来事時刻の上限フィルタ（YYYY / YYYY-MM / YYYY-MM-DD / ISO8601）",
                        },
                        "relation_filter": {"type": "string", "description": "絞り込む関係名（別名・親関係指定可）"},
                        "include_inferred": {"type": "boolean", "description": "規則による推論関係を含めるか（既定 true）"},
                        "include_stubs": {"type": "boolean", "description": "未作成の牽引先候補（stub）を表示するか（既定 false）"},
                        "max_depth": {"type": "integer", "description": "推移展開の最大深さ（1〜3、既定 2）"},
                        "max_relations": {"type": "integer", "description": "種別ごとの最大表示件数（1〜50、既定 20）"},
                    },
                    "required": ["concept_id"],
                },
                handler=lambda args: self.evidence_context(
                    str(args.get("concept_id") or ""),
                    as_of=str(args["as_of"]) if args.get("as_of") else None,
                    event_as_of=str(args["event_as_of"]) if args.get("event_as_of") else None,
                    relation_filter=str(args["relation_filter"]) if args.get("relation_filter") else None,
                    include_inferred=bool(args.get("include_inferred", True)),
                    include_stubs=bool(args.get("include_stubs", False)),
                    max_depth=args.get("max_depth", 2),
                    max_relations=args.get("max_relations", 20),
                ),
            )
        )
