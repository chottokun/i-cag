"""Offline unit tests for plugins/knowledge-shelf (stdlib only, no network/Discord/Docker)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest

PLUGIN_DIR = pathlib.Path(__file__).resolve().parent


def _load_package() -> types.ModuleType:
    """Load plugins/knowledge-shelf as package ``knowledge_shelf`` without mutating sys.path."""
    pkg_name = "knowledge_shelf"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PLUGIN_DIR)]  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg

    adapters_pkg = types.ModuleType(f"{pkg_name}.adapters")
    adapters_pkg.__path__ = [str(PLUGIN_DIR / "adapters")]  # type: ignore[attr-defined]
    sys.modules[f"{pkg_name}.adapters"] = adapters_pkg

    for mod_name, rel_path in [
        (f"{pkg_name}.adapters.okf", "adapters/okf.py"),
        (f"{pkg_name}.search", "search.py"),
        (f"{pkg_name}.select", "select.py"),
        (f"{pkg_name}.bake", "bake.py"),
        (f"{pkg_name}.shelf", "shelf.py"),
    ]:
        spec = importlib.util.spec_from_file_location(mod_name, str(PLUGIN_DIR / rel_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return pkg


_PKG = _load_package()
okf = sys.modules["knowledge_shelf.adapters.okf"]
search = sys.modules["knowledge_shelf.search"]
select = sys.modules["knowledge_shelf.select"]
bake = sys.modules["knowledge_shelf.bake"]
shelf = sys.modules["knowledge_shelf.shelf"]


class TestLoreRoutingDecisions(unittest.TestCase):
    """Verify the 6 known utterances match current Lore delegation behavior."""

    # Observed scores from the Lore delegation prototype (v4 hybrid BM25 + ruri-v3-30m-lite):
    #   1. Prefillキャッシュってどう使うの？   -> delegate (inference-serving)
    #   2. Continuous Batchingとは           -> delegate (inference-serving)
    #   3. エージェントの記憶の仕組みは        -> delegate (agents)
    #   4. ありがと                          -> direct
    #   5. 今日は何日？                       -> direct
    #   6. H100の価格は                       -> direct
    KNOWN_CASES = [
        ("Prefillキャッシュってどう使うの？", "inference-serving", 19.931, 0.8675, "delegate", "inference-serving"),
        ("Continuous Batchingとは", "inference-serving", 16.076, 0.9298, "delegate", "inference-serving"),
        ("エージェントの記憶の仕組みは", "agents", 20.987, 0.8998, "delegate", "agents"),
        ("ありがと", "inference-serving", 0.0, 0.8188, "direct", None),
        ("今日は何日？", "agents", 0.0, 0.7745, "direct", None),
        ("H100の価格は", "bert-applications", 2.69, 0.7567, "direct", None),
    ]

    def test_six_known_utterances_gate_decisions(self) -> None:
        for utt, best_topic, bm25_max, emb_max, expected_route, expected_topic in self.KNOWN_CASES:
            with self.subTest(utterance=utt):
                gate = search.evaluate_gate(bm25_max, emb_max)
                self.assertEqual(gate["route"], expected_route)
                selected = best_topic if gate["delegate"] else None
                self.assertEqual(selected, expected_topic)

    def test_six_known_utterances_via_score_strands(self) -> None:
        strands = [
            {"kb": "kb-ai", "topic": "inference-serving", "concept_ids": ["prefix-cache-thrashing", "continuous-batching"]},
            {"kb": "kb-ai", "topic": "agents", "concept_ids": ["agent-memory", "e2mem-agentic-memory"]},
            {"kb": "kb-ai", "topic": "bert-applications", "concept_ids": ["modernbert"]},
        ]
        # Map each utterance's best concept score into per_kb_scores
        score_fixtures = [
            ("Prefillキャッシュってどう使うの？", "prefix-cache-thrashing", 19.931, 0.8675, "delegate", "inference-serving"),
            ("Continuous Batchingとは", "continuous-batching", 16.076, 0.9298, "delegate", "inference-serving"),
            ("エージェントの記憶の仕組みは", "agent-memory", 20.987, 0.8998, "delegate", "agents"),
            ("ありがと", "prefix-cache-thrashing", 0.0, 0.8188, "direct", None),
            ("今日は何日？", "agent-memory", 0.0, 0.7745, "direct", None),
            ("H100の価格は", "modernbert", 2.69, 0.7567, "direct", None),
        ]
        for utt, cid, bm25_sc, emb_sc, expected_route, expected_topic in score_fixtures:
            with self.subTest(utterance=utt):
                per_kb = {
                    "kb-ai": (
                        {cid: bm25_sc} if bm25_sc > 0 else {},
                        {cid: ["mock"]} if bm25_sc > 0 else {},
                        {cid: emb_sc},
                        {cid: 0.03} if bm25_sc > 0 else {cid: 0.01},
                    )
                }
                res = search.score_strands(strands, per_kb, default_kb="kb-ai")
                self.assertEqual(res["route"], expected_route)
                self.assertEqual(res["selected_topic"], expected_topic)

    def test_embedding_high_override_gate(self) -> None:
        # Even with bm25_max == 0, emb_max >= 0.90 enables the gate if hybrid >= 0.35.
        gate = search.evaluate_gate(0.0, 0.95)
        self.assertTrue(gate["gate_emb_override"])
        self.assertFalse(gate["gate_lexical_ok"])
        self.assertEqual(gate["route"], "delegate")

        # emb_max == 0.90 gives emb_norm=0.8 -> hybrid=0.28 < 0.35 -> still direct.
        low_hybrid = search.evaluate_gate(0.0, 0.90)
        self.assertTrue(low_hybrid["gate_emb_override"])
        self.assertEqual(low_hybrid["route"], "direct")

    def test_end_to_end_bm25_routing_on_synthetic_kb(self) -> None:
        concepts = {
            "prefix-caching": {
                "id": "prefix-caching",
                "title": "Prefix Caching",
                "aliases": ["プレフィックスキャッシュ", "Prefillキャッシュ"],
                "tags": ["serving"],
                "description": "KVキャッシュを保持してPrefill計算を再利用する技術。",
            },
            "continuous-batching": {
                "id": "continuous-batching",
                "title": "Continuous Batching",
                "aliases": ["連続バッチング"],
                "tags": ["serving"],
                "description": "イテレーション単位でスケジューリングを切り替えるバッチ処理。",
            },
            "agent-memory": {
                "id": "agent-memory",
                "title": "Agent Memory",
                "aliases": ["エージェント記憶"],
                "tags": ["agents"],
                "description": "エージェントの記憶を外部ストレージとページング管理する仕組み。",
            },
            "modernbert": {
                "id": "modernbert",
                "title": "ModernBERT",
                "aliases": ["モダンバート"],
                "tags": ["bert"],
                "description": "H100上で高速に学習されたエンコーダモデル。",
            },
        }
        # Add unrelated background concepts so BM25 IDF behaves like a real multi-topic KB.
        for i in range(16):
            cid = f"background-topic-{i:02d}"
            concepts[cid] = {
                "id": cid,
                "title": f"Background Topic {i:02d}",
                "aliases": [],
                "tags": ["misc"],
                "description": f"Unrelated concept description number {i:02d} covering general systems.",
            }
        kb_idx = {"kb-ai": {"bm25_index": search.build_bm25_index(concepts)}}
        strands = [
            {"kb": "kb-ai", "topic": "inference-serving", "concept_ids": ["prefix-caching", "continuous-batching"]},
            {"kb": "kb-ai", "topic": "agents", "concept_ids": ["agent-memory"]},
            {"kb": "kb-ai", "topic": "bert-applications", "concept_ids": ["modernbert"]},
        ]
        # Pure BM25 (no embeddings) should route 3 domain queries and reject chit-chat/time/price.
        r1 = search.score_utterance("Prefillキャッシュってどう使うの？", kb_idx, strands, default_kb="kb-ai")
        r2 = search.score_utterance("Continuous Batchingとは", kb_idx, strands, default_kb="kb-ai")
        r3 = search.score_utterance("エージェントの記憶の仕組みは", kb_idx, strands, default_kb="kb-ai")
        r4 = search.score_utterance("ありがと", kb_idx, strands, default_kb="kb-ai")
        r5 = search.score_utterance("今日は何日？", kb_idx, strands, default_kb="kb-ai")
        r6 = search.score_utterance("H100の価格は", kb_idx, strands, default_kb="kb-ai")

        self.assertEqual((r1["route"], r1["selected_topic"]), ("delegate", "inference-serving"))
        self.assertEqual((r2["route"], r2["selected_topic"]), ("delegate", "inference-serving"))
        self.assertEqual((r3["route"], r3["selected_topic"]), ("delegate", "agents"))
        self.assertEqual(r4["route"], "direct")
        self.assertEqual(r5["route"], "direct")
        self.assertEqual(r6["route"], "direct")


class TestOkfAdapterFtoExclusion(unittest.TestCase):
    """Ensure FTO and Patent concepts are strictly excluded by default."""

    def _create_temp_kb(self, root: pathlib.Path) -> pathlib.Path:
        concepts_dir = root / "concepts"
        concepts_dir.mkdir(parents=True, exist_ok=True)

        files = {
            "index.md": "# Generated Index\n",
            "index-2.md": "# Generated Index 2\n",
            "lw-hea-alloy.md": (
                "---\n"
                "title: Lightweight HEA Alloy\n"
                "description: High-entropy alloy mechanical properties.\n"
                "tags: [alloy, mechanics]\n"
                "---\n\n"
                "## 主張\n"
                "比強度と延性を両立する軽量高エントロピー合金。\n\n"
                "## 関連概念\n"
                "- [Phase Stability](phase-stability.md)\n"
                "- [FTO Analysis](lw-hea-fto-map.md)\n"
                "- [Patent A](patent-jp-2026-0001.md)\n"
            ),
            "phase-stability.md": (
                "---\n"
                "title: Phase Stability\n"
                "description: B2 and BCC phase balance.\n"
                "tags: [phase]\n"
                "---\n\n"
                "## 主張\n"
                "化学規則化によりB2相が安定化する。\n"
            ),
            "lw-hea-fto-map.md": (
                "---\n"
                "title: FTO Clearance Map\n"
                "description: Freedom to operate landscape.\n"
                "tags: [fto, legal]\n"
                "---\n\n"
                "## 主張\n"
                "Should be excluded.\n"
            ),
            "patent-jp-2026-0001.md": (
                "---\n"
                "title: JP Patent 2026-0001\n"
                "type: patent\n"
                "description: Patent claim summary.\n"
                "tags: [patent]\n"
                "---\n\n"
                "## 主張\n"
                "Should be excluded.\n"
            ),
            "tagged-patent.md": (
                "---\n"
                "title: Some Patent Entry\n"
                "description: Tagged as patent.\n"
                "tags: [hea, patent]\n"
                "---\n\n"
                "## 主張\n"
                "Should be excluded.\n"
            ),
            "desc-fto.md": (
                "---\n"
                "title: Risk Assessment\n"
                "description: Internal FTO review memo.\n"
                "tags: [review]\n"
                "---\n\n"
                "## 主張\n"
                "Should be excluded.\n"
            ),
            "hea-patent-002.md": (
                "---\n"
                "title: Alloy Filing\n"
                "description: Filing summary.\n"
                "tags: [alloy]\n"
                "---\n\n"
                "## 主張\n"
                "Should be excluded.\n"
            ),
        }
        for name, content in files.items():
            (concepts_dir / name).write_text(content, encoding="utf-8")

        (root / "synonyms.json").write_text(
            json.dumps({"groups": [["lw-hea-alloy", "LW-HEA", "軽量HEA"]]}, ensure_ascii=False),
            encoding="utf-8",
        )
        return root

    def test_fto_and_patent_excluded_from_concepts_and_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kb_root = self._create_temp_kb(pathlib.Path(tmp))
            concepts, edges = okf.load_kb(kb_root, exclude_fto=True)
            self.assertEqual(sorted(concepts.keys()), ["lw-hea-alloy", "phase-stability"])
            # Ensure no edge points to or from any excluded concept
            edge_nodes = {e["src"] for e in edges} | {e["dst"] for e in edges}
            self.assertTrue(edge_nodes.issubset(set(concepts.keys())))
            self.assertEqual(concepts["lw-hea-alloy"]["aliases"], ["LW-HEA", "lw-hea-alloy", "軽量HEA"])

            summary = okf.filter_kb_summary(kb_root)
            self.assertEqual(summary["kept_count"], 2)
            self.assertEqual(summary["excluded_count"], 5)
            self.assertIn("lw-hea-fto-map", summary["excluded_ids"])
            self.assertIn("patent-jp-2026-0001", summary["excluded_ids"])
            self.assertIn("tagged-patent", summary["excluded_ids"])
            self.assertIn("desc-fto", summary["excluded_ids"])
            self.assertIn("hea-patent-002", summary["excluded_ids"])

    def test_fto_can_be_included_when_explicitly_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kb_root = self._create_temp_kb(pathlib.Path(tmp))
            concepts, _ = okf.load_kb(kb_root, exclude_fto=False)
            self.assertEqual(len(concepts), 7)


class TestExcerptSelectionBudget(unittest.TestCase):
    """Ensure deterministic subgraph selection strictly respects token budgets."""

    def test_selection_respects_budget_and_records_cuts(self) -> None:
        concepts = {
            f"concept-{i:02d}": {
                "id": f"concept-{i:02d}",
                "title": f"Concept {i:02d}",
                "description": f"Description for concept {i:02d}. " * 4,
                "claim": f"これは概念{i:02d}の詳細な説明文であり、十分な長さを持っています。",
                "tags": ["topic"],
                "aliases": [],
                "path": f"concepts/concept-{i:02d}.md",
            }
            for i in range(10)
        }
        edges = [
            {"src": f"concept-{i:02d}", "dst": f"concept-{i + 1:02d}", "type": "related"}
            for i in range(9)
        ]
        hop_map, sub_edges = select.expand_subgraph(["concept-00"], edges, {"related"}, max_hops=2)
        budget = 150
        excerpt, manifest = select.build_excerpt_and_manifest(
            topic="Budget Test",
            terms=["concept"],
            kb_root="/mock-kb",
            concepts=concepts,
            anchors_info=[("concept-00", 1.0, ["concept"])],
            term_idf={},
            hop_map=hop_map,
            all_subgraph_edges=sub_edges,
            allowed_types=["related"],
            max_hops=2,
            token_budget=budget,
            tokens_per_char=0.7,
            card_format="compact",
        )
        self.assertTrue(manifest["size"]["fits_budget"])
        self.assertLessEqual(manifest["size"]["token_estimate"], budget)
        self.assertLessEqual(len(excerpt) * 0.7, budget + 1e-9)
        self.assertGreaterEqual(manifest["counts"]["included"], 1)
        self.assertGreaterEqual(manifest["counts"]["cut_by_budget"], 1)
        # Anchor must come first
        self.assertEqual(manifest["included_concepts"][0]["id"], "concept-00")

    def test_full_format_respects_budget(self) -> None:
        concepts = {
            "a": {
                "id": "a",
                "title": "Alpha",
                "description": "Short alpha description.",
                "claim": "Alpha claim text. " * 15,
                "tags": [],
                "aliases": [],
                "path": "concepts/a.md",
            },
            "b": {
                "id": "b",
                "title": "Beta",
                "description": "Short beta description.",
                "claim": "Beta claim text. " * 15,
                "tags": [],
                "aliases": [],
                "path": "concepts/b.md",
            },
        }
        edges = [{"src": "a", "dst": "b", "type": "related"}]
        hop_map, sub_edges = select.expand_subgraph(["a"], edges, {"related"}, max_hops=1)
        excerpt, manifest = select.build_excerpt_and_manifest(
            topic="Full Test",
            terms=["alpha"],
            kb_root="/mock-kb",
            concepts=concepts,
            anchors_info=[("a", 5.0, ["alpha"])],
            term_idf={},
            hop_map=hop_map,
            all_subgraph_edges=sub_edges,
            allowed_types=["related"],
            max_hops=1,
            token_budget=200,
            tokens_per_char=0.7,
            claim_max_chars=180,
            card_format="full",
        )
        self.assertTrue(manifest["size"]["fits_budget"])
        self.assertLessEqual(manifest["size"]["token_estimate"], 200)
        self.assertIn("主張:", excerpt)


class TestBakeAndShelfHelpers(unittest.TestCase):
    """Offline tests for prompt assembly, manifest round-trip, and judge stripping."""

    def test_build_system_prompt_and_snapshot_name(self) -> None:
        prompt = bake.build_system_prompt(
            "You are a calm librarian.",
            "Cite concept ids.",
            "inference-serving",
            "# Inference Serving\n\n### Continuous Batching (continuous-batching)",
        )
        self.assertIn("You are a calm librarian.", prompt)
        self.assertIn("Cite concept ids.", prompt)
        self.assertIn("【所蔵資料（inference-serving）】", prompt)
        self.assertEqual(bake.snapshot_filename("inference-serving"), "shelf_inference-serving.bin")
        self.assertEqual(bake.snapshot_filename("a/b c"), "shelf_a_b_c.bin")

    def test_manifest_round_trip_and_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shelf_dir = pathlib.Path(tmp)
            manifest = shelf.build_manifest(
                [{"topic": "agents", "kb": "kb-ai", "bytes": 20971520, "concept_ids": ["agent-memory"]}],
                persona_sha256="abc123",
            )
            out_path = shelf.save_manifest(manifest, shelf_dir / "manifest.json")
            loaded = shelf.load_manifest(manifest_path=out_path)
            self.assertEqual(loaded["total_items"], 1)
            self.assertEqual(loaded["total_mib"], 20.0)
            idx = shelf.index_manifest_items([(shelf_dir, loaded)])
            self.assertIn("agents", idx)
            self.assertEqual(idx["agents"]["_shelf_dir"], str(shelf_dir.resolve()))

    def test_strip_judge_block_and_extract_concept_ids(self) -> None:
        raw = "Prefix Caching keeps KV cache (prefix-caching).\n<<<JUDGE>>>{\"save\": false}"
        cleaned = shelf.strip_judge_block(raw)
        self.assertEqual(cleaned, "Prefix Caching keeps KV cache (prefix-caching).")
        self.assertEqual(search.extract_concept_ids(cleaned), ["prefix-caching"])


if __name__ == "__main__":
    unittest.main()
