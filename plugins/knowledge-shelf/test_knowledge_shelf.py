"""Offline unit tests for plugins/knowledge-shelf (stdlib only, no network/Discord/Docker)."""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

PLUGIN_DIR = pathlib.Path(__file__).resolve().parent


def _load_package() -> types.ModuleType:
    """Load plugins/knowledge-shelf as package ``knowledge_shelf`` without mutating sys.path."""
    pkg_name = "knowledge_shelf"
    pkg = sys.modules.get(pkg_name)
    if pkg is None:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PLUGIN_DIR)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg

    adapters_name = f"{pkg_name}.adapters"
    if adapters_name not in sys.modules:
        adapters_pkg = types.ModuleType(adapters_name)
        adapters_pkg.__path__ = [str(PLUGIN_DIR / "adapters")]  # type: ignore[attr-defined]
        sys.modules[adapters_name] = adapters_pkg

    for mod_name, rel_path in [
        (f"{pkg_name}.adapters.okf", "adapters/okf.py"),
        (f"{pkg_name}.search", "search.py"),
        (f"{pkg_name}.select", "select.py"),
        (f"{pkg_name}.bake", "bake.py"),
        (f"{pkg_name}.shelf", "shelf.py"),
    ]:
        if mod_name in sys.modules:
            continue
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
                "---\ntitle: Some Patent Entry\ndescription: Tagged as patent.\ntags: [hea, patent]\n---\n\n## 主張\nShould be excluded.\n"
            ),
            "desc-fto.md": (
                "---\ntitle: Risk Assessment\ndescription: Internal FTO review memo.\ntags: [review]\n---\n\n## 主張\nShould be excluded.\n"
            ),
            "hea-patent-002.md": (
                "---\ntitle: Alloy Filing\ndescription: Filing summary.\ntags: [alloy]\n---\n\n## 主張\nShould be excluded.\n"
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
        edges = [{"src": f"concept-{i:02d}", "dst": f"concept-{i + 1:02d}", "type": "related"} for i in range(9)]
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
        self.assertEqual(bake.snapshot_filename("../evil/path"), "shelf_evil_path.bin")
        self.assertEqual(bake._validate_http_url("http://127.0.0.1:8086/props"), "http://127.0.0.1:8086/props")
        with self.assertRaises(ValueError):
            bake._validate_http_url("file:///etc/passwd")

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
        raw = 'Prefix Caching keeps KV cache (prefix-caching).\n<<<JUDGE>>>{"save": false}'
        cleaned = shelf.strip_judge_block(raw)
        self.assertEqual(cleaned, "Prefix Caching keeps KV cache (prefix-caching).")
        self.assertEqual(search.extract_concept_ids(cleaned), ["prefix-caching"])


class TestShelfStagingCacheAndGc(unittest.TestCase):
    """Offline tests for staging fallbacks, stat-cached hashing, path containment, slot reuse, and GC."""

    def setUp(self) -> None:
        shelf.clear_snapshot_caches()

    def tearDown(self) -> None:
        shelf.clear_snapshot_caches()

    def _make_item(
        self,
        shelf_dir: pathlib.Path,
        topic: str,
        snap_name: str,
        excerpt_name: str,
        payload: bytes,
        *,
        include_sha: bool = True,
    ) -> dict[str, object]:
        snap_path = shelf_dir / snap_name
        snap_path.write_bytes(payload)
        excerpt_path = shelf_dir / excerpt_name
        excerpt_path.write_text(f"# {topic}\nExcerpt body.", encoding="utf-8")
        item: dict[str, object] = {
            "topic": topic,
            "snapshot_file": snap_name,
            "excerpt_file": excerpt_name,
        }
        if include_sha:
            item["snapshot_sha256"] = hashlib.sha256(payload).hexdigest()
        return item

    def _mock_completion(self, *, cache_n: int = 100) -> dict[str, object]:
        return {
            "choices": [{"message": {"content": "Answer text.\n<<<JUDGE>>>{}"}, "finish_reason": "stop"}],
            "timings": {"cache_n": cache_n, "prompt_n": 10, "prompt_ms": 1.0, "predicted_n": 5, "predicted_ms": 2.0},
        }

    def test_direct_mode_same_dir_reuses_original_without_copy_or_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared = pathlib.Path(tmp)
            item = self._make_item(shared, "agents", "shelf_agents.bin", "agents.txt", b"SNAP_BYTES_1")
            actions: list[tuple[int, str, str | None]] = []

            def fake_slot_action(url: str, slot: int, action: str, filename: str | None = None, **kw: object):
                actions.append((slot, action, filename))
                return {}, 0.005

            with (
                mock.patch.object(shelf, "slot_action", side_effect=fake_slot_action),
                mock.patch.object(shelf, "_post_json", return_value=(self._mock_completion(), 0.02)),
                mock.patch.object(os, "link", side_effect=AssertionError("os.link must not run in direct mode")),
                mock.patch.object(shutil, "copyfile", side_effect=AssertionError("copyfile must not run in direct mode")),
            ):
                res = shelf.restore_and_query(
                    item,
                    "q?",
                    "persona",
                    "contract",
                    shelf_dir=shared,
                    snapshot_dir=shared,
                    slot=0,
                )

            self.assertEqual(res["stage_mode"], "direct")
            self.assertTrue(res["stage_reused"])
            self.assertFalse(res["restore_skipped"])
            self.assertTrue(res["slot_erased"])
            self.assertFalse(res["temp_snap_deleted"])
            self.assertTrue((shared / "shelf_agents.bin").exists())
            self.assertEqual(
                actions,
                [(0, "erase", None), (0, "restore", "shelf_agents.bin"), (0, "erase", None)],
            )

    def test_explicit_direct_mode_mismatched_dir_raises_without_touching_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shelf_dir = root / "shelf"
            snap_dir = root / "snapshots"
            shelf_dir.mkdir()
            snap_dir.mkdir()
            item = self._make_item(shelf_dir, "agents", "shelf_agents.bin", "agents.txt", b"SNAP")
            with mock.patch.object(shelf, "slot_action") as mock_slot:
                with self.assertRaises(ValueError):
                    shelf.restore_and_query(
                        item,
                        "q?",
                        "persona",
                        "contract",
                        shelf_dir=shelf_dir,
                        snapshot_dir=snap_dir,
                        staging_mode="direct",
                    )
                mock_slot.assert_not_called()

    def test_hardlink_staging_reuses_and_preserves_source_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shelf_dir = root / "shelf"
            snap_dir = root / "snapshots"
            shelf_dir.mkdir()
            snap_dir.mkdir()
            item = self._make_item(shelf_dir, "agents", "shelf_agents.bin", "agents.txt", b"HARDLINK_DATA")
            src = shelf_dir / "shelf_agents.bin"
            old_ns = 1_700_000_000_000_000_000
            os.utime(src, ns=(old_ns, old_ns))
            src_mtime_before = src.stat().st_mtime_ns
            real_link = os.link

            with (
                mock.patch.object(shelf, "slot_action", return_value=({}, 0.005)),
                mock.patch.object(shelf, "_post_json", return_value=(self._mock_completion(), 0.01)),
                mock.patch.object(os, "link", wraps=real_link) as spy_link,
            ):
                r1 = shelf.restore_and_query(item, "q1", "p", "c", shelf_dir=shelf_dir, snapshot_dir=snap_dir)
                r2 = shelf.restore_and_query(item, "q2", "p", "c", shelf_dir=shelf_dir, snapshot_dir=snap_dir)

            self.assertEqual(r1["stage_mode"], "hardlink")
            self.assertFalse(r1["stage_reused"])
            self.assertEqual(r2["stage_mode"], "hardlink")
            self.assertTrue(r2["stage_reused"])
            self.assertFalse(r1["temp_snap_deleted"])
            self.assertEqual(spy_link.call_count, 1)
            self.assertEqual(src.stat().st_mtime_ns, src_mtime_before)

    def test_hardlink_fallback_to_cached_copy_on_exdev_and_eperm(self) -> None:
        for err_code in (errno.EXDEV, errno.EPERM):
            with self.subTest(errno=err_code), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                shelf_dir = root / "shelf"
                snap_dir = root / "snapshots"
                shelf_dir.mkdir()
                snap_dir.mkdir()
                src = shelf_dir / "shelf_agents.bin"
                src.write_bytes(b"COPY_FALLBACK_DATA")
                real_copyfile = shutil.copyfile

                with (
                    mock.patch.object(os, "link", side_effect=OSError(err_code, os.strerror(err_code))),
                    mock.patch.object(shutil, "copyfile", wraps=real_copyfile) as spy_copy,
                ):
                    s1 = shelf.stage_snapshot(src, snap_dir, "agents")
                    s2 = shelf.stage_snapshot(src, snap_dir, "agents")

                self.assertEqual(s1.mode, "cached_copy")
                self.assertFalse(s1.reused)
                self.assertEqual(s2.mode, "cached_copy")
                self.assertTrue(s2.reused)
                self.assertEqual(spy_copy.call_count, 1)
                self.assertEqual(s2.path.read_bytes(), b"COPY_FALLBACK_DATA")

    def test_same_inode_replace_leaves_no_tmp_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shelf_dir = root / "shelf"
            snap_dir = root / "snapshots"
            shelf_dir.mkdir()
            snap_dir.mkdir()
            src = shelf_dir / "shelf_agents.bin"
            src.write_bytes(b"RACE_DATA")
            staged_name, _ = shelf.staged_snapshot_filename("agents", src)
            staged_dst = snap_dir / staged_name
            # Pre-create a different file with wrong size so os.link hits FileExistsError and takes the tmp+replace branch.
            staged_dst.write_bytes(b"BAD")
            res = shelf.stage_snapshot(src, snap_dir, "agents", staging_mode="persistent")
            self.assertEqual(res.mode, "hardlink")
            self.assertEqual(os.stat(staged_dst).st_ino, os.stat(src).st_ino)
            self.assertEqual(list(snap_dir.glob(".*.tmp")), [])

            # Even if os.link returns FileExistsError while pointing at same inode, no .tmp leaks.
            staged_dst.unlink()
            os.link(src, staged_dst)
            orig_stat = pathlib.Path.stat
            calls = {"n": 0}

            def stale_first_stat(self_path: pathlib.Path, *args: object, **kwargs: object) -> os.stat_result:
                if self_path == staged_dst and calls["n"] == 0:
                    calls["n"] += 1
                    raise FileNotFoundError(str(self_path))
                return orig_stat(self_path, *args, **kwargs)  # type: ignore[arg-type]

            with mock.patch.object(pathlib.Path, "stat", stale_first_stat):
                r2 = shelf.stage_snapshot(src, snap_dir, "agents", staging_mode="persistent")
            self.assertEqual(r2.mode, "hardlink")
            self.assertTrue(r2.reused)
            self.assertEqual(list(snap_dir.glob(".*.tmp")), [])

    def test_ephemeral_mode_unique_names_and_cleanup_on_success_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shelf_dir = root / "shelf"
            snap_dir = root / "snapshots"
            shelf_dir.mkdir()
            snap_dir.mkdir()
            item = self._make_item(shelf_dir, "agents", "shelf_agents.bin", "agents.txt", b"EPH_DATA")
            seen_names: list[str] = []

            def fake_slot(url: str, slot: int, action: str, filename: str | None = None, **kw: object):
                if action == "restore" and filename is not None:
                    seen_names.append(filename)
                return {}, 0.005

            with (
                mock.patch.object(shelf, "slot_action", side_effect=fake_slot),
                mock.patch.object(shelf, "_post_json", return_value=(self._mock_completion(), 0.01)),
            ):
                r1 = shelf.restore_and_query(item, "q1", "p", "c", shelf_dir=shelf_dir, snapshot_dir=snap_dir, staging_mode="ephemeral")
                r2 = shelf.restore_and_query(item, "q2", "p", "c", shelf_dir=shelf_dir, snapshot_dir=snap_dir, staging_mode="ephemeral")

            self.assertEqual(r1["stage_mode"], "ephemeral")
            self.assertTrue(r1["temp_snap_deleted"])
            self.assertTrue(r2["temp_snap_deleted"])
            self.assertNotEqual(seen_names[0], seen_names[1])
            self.assertEqual(list(snap_dir.iterdir()), [])

            # Error during completion still removes ephemeral snapshot file.
            with (
                mock.patch.object(shelf, "slot_action", side_effect=fake_slot),
                mock.patch.object(shelf, "_post_json", side_effect=RuntimeError("boom")),
            ):
                with self.assertRaises(RuntimeError):
                    shelf.restore_and_query(item, "q3", "p", "c", shelf_dir=shelf_dir, snapshot_dir=snap_dir, staging_mode="ephemeral")
            self.assertEqual(list(snap_dir.iterdir()), [])

            # Concurrent ephemeral staging calls never collide on filename.
            barrier = threading.Barrier(2)
            names: list[str] = []
            lock = threading.Lock()

            def worker() -> None:
                barrier.wait()
                st = shelf.stage_snapshot(shelf_dir / "shelf_agents.bin", snap_dir, "agents", staging_mode="ephemeral")
                with lock:
                    names.append(st.filename)
                st.path.unlink(missing_ok=True)

            t1 = threading.Thread(target=worker)
            t2 = threading.Thread(target=worker)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            self.assertEqual(len(set(names)), 2)

    def test_sha_less_rebake_changes_version_tag_and_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shelf_dir = root / "shelf"
            snap_dir = root / "snapshots"
            shelf_dir.mkdir()
            snap_dir.mkdir()
            src = shelf_dir / "shelf_agents.bin"
            src.write_bytes(b"V1_CONTENT")
            os.utime(src, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
            s1 = shelf.stage_snapshot(src, snap_dir, "agents", expected_sha256=None)

            src.write_bytes(b"V2_DIFFERENT_LENGTH_CONTENT")
            os.utime(src, ns=(1_700_000_001_000_000_000, 1_700_000_001_000_000_000))
            s2 = shelf.stage_snapshot(src, snap_dir, "agents", expected_sha256=None)

            self.assertNotEqual(s1.version_tag, s2.version_tag)
            self.assertNotEqual(s1.filename, s2.filename)
            self.assertTrue(s1.path.exists())
            self.assertTrue(s2.path.exists())

    def test_japanese_only_topics_do_not_collide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1 = root / "t1.bin"
            s2 = root / "t2.bin"
            s1.write_bytes(b"TOPIC_ONE")
            s2.write_bytes(b"TOPIC_TWO")
            n1, _ = shelf.staged_snapshot_filename("推論サービング", s1)
            n2, _ = shelf.staged_snapshot_filename("エージェント記憶", s2)
            self.assertNotEqual(n1, n2)

    def test_verify_snapshot_hash_stat_cache_and_lru_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = pathlib.Path(tmp) / "a.bin"
            data1 = b"HASH_V1"
            snap.write_bytes(data1)
            sha1 = hashlib.sha256(data1).hexdigest()
            real_sha = shelf.sha256_file

            with mock.patch.object(shelf, "sha256_file", wraps=real_sha) as spy_sha:
                self.assertTrue(shelf.verify_snapshot_hash(snap, sha1))
                self.assertTrue(shelf.verify_snapshot_hash(snap, sha1))
                self.assertEqual(spy_sha.call_count, 1)

                snap.write_bytes(b"HASH_V2_LONGER")
                os.utime(snap, ns=(1_700_000_005_000_000_000, 1_700_000_005_000_000_000))
                self.assertFalse(shelf.verify_snapshot_hash(snap, sha1))
                self.assertEqual(spy_sha.call_count, 2)

            # Bounded LRU eviction check.
            shelf.clear_snapshot_caches()
            with mock.patch.object(shelf, "HASH_CACHE_MAX_ENTRIES", 2):
                files = []
                for idx in range(3):
                    fp = pathlib.Path(tmp) / f"f{idx}.bin"
                    raw = f"data-{idx}".encode()
                    fp.write_bytes(raw)
                    files.append((fp, hashlib.sha256(raw).hexdigest()))
                with mock.patch.object(shelf, "sha256_file", wraps=real_sha) as spy_sha:
                    self.assertTrue(shelf.verify_snapshot_hash(*files[0]))
                    self.assertTrue(shelf.verify_snapshot_hash(*files[1]))
                    # Touch f0 so f1 becomes LRU and gets evicted by f2.
                    self.assertTrue(shelf.verify_snapshot_hash(*files[0]))
                    self.assertTrue(shelf.verify_snapshot_hash(*files[2]))
                    self.assertEqual(spy_sha.call_count, 3)
                    self.assertTrue(shelf.verify_snapshot_hash(*files[0]))
                    self.assertEqual(spy_sha.call_count, 3)
                    self.assertTrue(shelf.verify_snapshot_hash(*files[1]))
                    self.assertEqual(spy_sha.call_count, 4)

    def test_path_traversal_rejected_for_snapshot_and_excerpt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shelf_dir = root / "shelf"
            snap_dir = root / "snapshots"
            shelf_dir.mkdir()
            snap_dir.mkdir()
            outside_file = root / "outside.bin"
            outside_file.write_bytes(b"SECRET")
            valid_snap = shelf_dir / "ok.bin"
            valid_snap.write_bytes(b"OK")
            valid_exc = shelf_dir / "ok.txt"
            valid_exc.write_text("excerpt", encoding="utf-8")
            link_snap = shelf_dir / "link.bin"
            link_snap.symlink_to(outside_file)
            link_exc = shelf_dir / "link.txt"
            link_exc.symlink_to(outside_file)

            bad_items = [
                {"topic": "t", "snapshot_file": "../outside.bin", "excerpt_file": "ok.txt"},
                {"topic": "t", "snapshot_file": "/etc/passwd", "excerpt_file": "ok.txt"},
                {"topic": "t", "snapshot_file": "link.bin", "excerpt_file": "ok.txt"},
                {"topic": "t", "snapshot_file": "ok.bin", "excerpt_file": "../outside.bin"},
                {"topic": "t", "snapshot_file": "ok.bin", "excerpt_file": "/etc/passwd"},
                {"topic": "t", "snapshot_file": "ok.bin", "excerpt_file": "link.txt"},
            ]
            with mock.patch.object(shelf, "slot_action") as mock_slot:
                for bad in bad_items:
                    with self.subTest(item=bad):
                        with self.assertRaises(ValueError):
                            shelf.restore_and_query(bad, "q?", "p", "c", shelf_dir=shelf_dir, snapshot_dir=snap_dir)
                mock_slot.assert_not_called()

    def test_dedicated_slot_skips_restore_for_same_topic_and_reloads_on_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shelf_dir = root / "shelf"
            snap_dir = root / "snapshots"
            shelf_dir.mkdir()
            snap_dir.mkdir()
            item_a = self._make_item(shelf_dir, "topic-a", "shelf_a.bin", "a.txt", b"SNAP_A")
            item_b = self._make_item(shelf_dir, "topic-b", "shelf_b.bin", "b.txt", b"SNAP_B")
            actions: list[tuple[int, str, str | None]] = []

            def fake_slot(url: str, slot: int, action: str, filename: str | None = None, **kw: object):
                actions.append((slot, action, filename))
                return {}, 0.005

            with (
                mock.patch.object(shelf, "slot_action", side_effect=fake_slot),
                mock.patch.object(shelf, "_post_json", return_value=(self._mock_completion(cache_n=256), 0.01)),
            ):
                r1 = shelf.restore_and_query(
                    item_a,
                    "q1",
                    "p",
                    "c",
                    shelf_dir=shelf_dir,
                    snapshot_dir=snap_dir,
                    slot=2,
                    erase_after=False,
                    skip_restore_if_loaded=True,
                )
                r2 = shelf.restore_and_query(
                    item_a,
                    "q2",
                    "p",
                    "c",
                    shelf_dir=shelf_dir,
                    snapshot_dir=snap_dir,
                    slot=2,
                    erase_after=False,
                    skip_restore_if_loaded=True,
                )
                r3 = shelf.restore_and_query(
                    item_b,
                    "q3",
                    "p",
                    "c",
                    shelf_dir=shelf_dir,
                    snapshot_dir=snap_dir,
                    slot=2,
                    erase_after=False,
                    skip_restore_if_loaded=True,
                )

            self.assertFalse(r1["restore_skipped"])
            self.assertTrue(r2["restore_skipped"])
            self.assertEqual(r2["restore_ms"], 0.0)
            self.assertFalse(r3["restore_skipped"])
            self.assertFalse(r1["slot_erased"])
            self.assertEqual(len([a for a in actions if a[1] == "restore"]), 2)
            self.assertEqual(len([a for a in actions if a[1] == "erase"]), 2)

    def test_dedicated_slot_invalidates_on_direct_rebake_error_and_rejects_contradiction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared = pathlib.Path(tmp)
            item = self._make_item(shared, "agents", "shelf_agents.bin", "agents.txt", b"DIRECT_V1", include_sha=False)

            with self.assertRaises(ValueError):
                shelf.restore_and_query(
                    item,
                    "q",
                    "p",
                    "c",
                    shelf_dir=shared,
                    snapshot_dir=shared,
                    slot=2,
                    erase_after=True,
                    skip_restore_if_loaded=True,
                )

            actions: list[str] = []

            def fake_slot(url: str, slot: int, action: str, filename: str | None = None, **kw: object):
                actions.append(action)
                return {}, 0.005

            with (
                mock.patch.object(shelf, "slot_action", side_effect=fake_slot),
                mock.patch.object(shelf, "_post_json", return_value=(self._mock_completion(), 0.01)),
            ):
                shelf.restore_and_query(
                    item,
                    "q1",
                    "p",
                    "c",
                    shelf_dir=shared,
                    snapshot_dir=shared,
                    slot=2,
                    staging_mode="direct",
                    erase_after=False,
                    skip_restore_if_loaded=True,
                )
                # In-place re-bake keeps the same direct filename shelf_agents.bin.
                snap = shared / "shelf_agents.bin"
                snap.write_bytes(b"DIRECT_V2_REBAKED")
                os.utime(snap, ns=(1_700_000_010_000_000_000, 1_700_000_010_000_000_000))
                r2 = shelf.restore_and_query(
                    item,
                    "q2",
                    "p",
                    "c",
                    shelf_dir=shared,
                    snapshot_dir=shared,
                    slot=2,
                    staging_mode="direct",
                    erase_after=False,
                    skip_restore_if_loaded=True,
                )

            self.assertFalse(r2["restore_skipped"])
            self.assertEqual(actions, ["erase", "restore", "erase", "restore"])

            # Error during completion invalidates slot cache so the next call restores again.
            with (
                mock.patch.object(shelf, "slot_action", side_effect=fake_slot),
                mock.patch.object(shelf, "_post_json", side_effect=RuntimeError("llama down")),
            ):
                with self.assertRaises(RuntimeError):
                    shelf.restore_and_query(
                        item,
                        "q3",
                        "p",
                        "c",
                        shelf_dir=shared,
                        snapshot_dir=shared,
                        slot=2,
                        staging_mode="direct",
                        erase_after=False,
                        skip_restore_if_loaded=True,
                    )

            with (
                mock.patch.object(shelf, "slot_action", side_effect=fake_slot),
                mock.patch.object(shelf, "_post_json", return_value=(self._mock_completion(), 0.01)),
            ):
                r4 = shelf.restore_and_query(
                    item,
                    "q4",
                    "p",
                    "c",
                    shelf_dir=shared,
                    snapshot_dir=shared,
                    slot=2,
                    staging_mode="direct",
                    erase_after=False,
                    skip_restore_if_loaded=True,
                )
            self.assertFalse(r4["restore_skipped"])

    def test_prune_staged_snapshots_protects_non_staged_and_fresh_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = pathlib.Path(tmp)
            protected = [
                "user_alice_current.bin",
                "chctx_u_c_deadbeef_current.bin",
                "doc_manual_1234.bin",
                "base_prefix_dm_abc.bin",
                "dream_prefix_user_def.bin",
                "shelf_agents.bin",
                "lore_bot_agents_1.bin",
            ]
            for name in protected:
                (snap_dir / name).write_bytes(b"KEEP_ME")

            active_staged = snap_dir / "shelf_staged_agents_1111111111111111.bin"
            obsolete_staged = snap_dir / "shelf_staged_agents_0000000000000000.bin"
            active_staged.write_bytes(b"ACTIVE")
            obsolete_staged.write_bytes(b"OBSOLETE")

            old_tmp = snap_dir / ".shelf_staged_agents_000.1.2.abcd.tmp"
            fresh_tmp = snap_dir / ".shelf_staged_agents_111.1.2.ef01.tmp"
            old_tmp.write_bytes(b"OLD_TMP")
            fresh_tmp.write_bytes(b"FRESH_TMP")
            old_ts = time.time() - 7200
            os.utime(old_tmp, (old_ts, old_ts))

            summary = shelf.prune_staged_snapshots(snap_dir, [active_staged.name], orphan_tmp_max_age_s=3600.0)
            self.assertEqual(summary["removed"], [obsolete_staged.name])
            self.assertEqual(summary["removed_orphans"], [old_tmp.name])
            self.assertEqual(summary["kept"], [active_staged.name])
            self.assertTrue(active_staged.exists())
            self.assertFalse(obsolete_staged.exists())
            self.assertFalse(old_tmp.exists())
            self.assertTrue(fresh_tmp.exists())
            for name in protected:
                self.assertTrue((snap_dir / name).exists(), f"{name} must not be deleted")

    def test_prune_max_bytes_true_lru_skips_hardlinks_and_collect_multi_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            kb1 = root / "kb1"
            kb2 = root / "kb2"
            snap_dir = root / "snapshots"
            kb1.mkdir()
            kb2.mkdir()
            snap_dir.mkdir()

            src_hl = kb1 / "shelf_hl.bin"
            src_hl.write_bytes(b"H" * 100)
            src_hl_ns = 1_600_000_000_000_000_000
            os.utime(src_hl, ns=(src_hl_ns, src_hl_ns))

            src_old = kb1 / "shelf_old.bin"
            src_new = kb2 / "shelf_new.bin"
            src_old.write_bytes(b"A" * 50)
            src_new.write_bytes(b"B" * 50)

            staged_hl = shelf.stage_snapshot(src_hl, snap_dir, "hl", staging_mode="persistent")
            with mock.patch.object(os, "link", side_effect=OSError(errno.EXDEV, "cross-device")):
                staged_old = shelf.stage_snapshot(src_old, snap_dir, "old", staging_mode="persistent")
                staged_new = shelf.stage_snapshot(src_new, snap_dir, "new", staging_mode="persistent")

            # Make staged_old older than staged_new, then simulate a reuse hit on staged_old to bump its mtime.
            os.utime(staged_old.path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
            os.utime(staged_new.path, ns=(1_700_000_010_000_000_000, 1_700_000_010_000_000_000))
            reused_old = shelf.stage_snapshot(src_old, snap_dir, "old", staging_mode="persistent")
            self.assertTrue(reused_old.reused)
            self.assertEqual(reused_old.mode, "cached_copy")

            # collect_staged_snapshot_names across multi-manifest index_manifest_items.
            m1 = shelf.build_manifest(
                [{"topic": "hl", "snapshot_file": "shelf_hl.bin"}, {"topic": "old", "snapshot_file": "shelf_old.bin"}]
            )
            m2 = shelf.build_manifest([{"topic": "new", "snapshot_file": "shelf_new.bin"}])
            indexed = shelf.index_manifest_items([(kb1, m1), (kb2, m2)])
            keep_names = shelf.collect_staged_snapshot_names(indexed.values())
            self.assertEqual(keep_names, {staged_hl.filename, staged_old.filename, staged_new.filename})

            # max_bytes=60 should evict staged_new (oldest copy), keep staged_old (touched), and never evict staged_hl (hardlink).
            summary = shelf.prune_staged_snapshots(snap_dir, keep_names, max_bytes=60)
            self.assertEqual(summary["removed"], [staged_new.filename])
            self.assertEqual(summary["kept"], sorted([staged_hl.filename, staged_old.filename]))
            self.assertEqual(summary["kept_copy_bytes"], 50)
            self.assertTrue(staged_hl.path.exists())
            self.assertTrue(staged_old.path.exists())
            self.assertFalse(staged_new.path.exists())
            self.assertEqual(src_hl.stat().st_mtime_ns, src_hl_ns)


class TestScoreUtteranceWaitSwitch(unittest.TestCase):
    """Verify score_utterance attaches wait_switch metadata without changing route."""

    def _build_fixture(self):
        concepts = {
            "prefix-cache": {
                "id": "prefix-cache",
                "title": "Prefix Caching",
                "aliases": ["Prefillキャッシュ"],
                "tags": ["serving"],
                "description": "KV cache reuse across shared prompt prefixes.",
            }
        }
        kb_indices = {
            "kb-ai": {
                "bm25_index": search.build_bm25_index(concepts),
            }
        }
        strands = [
            {
                "kb": "kb-ai",
                "topic": "inference-serving",
                "concept_ids": ["prefix-cache"],
            }
        ]
        return kb_indices, strands

    def test_calc_query_triggers_wait_switch_route_unchanged(self) -> None:
        kb_indices, strands = self._build_fixture()
        dec = search.score_utterance("2 + 3 の合計は？", kb_indices, strands, default_kb="kb-ai")
        self.assertEqual(dec["route"], "direct")
        self.assertTrue(dec["bypass_reflex"])
        self.assertEqual(
            dec["wait_switch"]["should_wait"],
            True,
        )
        self.assertEqual(dec["wait_switch"]["mode"], "thinking")
        self.assertIn("deterministic_calc_or_negation", dec["wait_switch"]["reasons"])

    def test_plain_query_does_not_trigger_wait_switch_route_unchanged(self) -> None:
        kb_indices, strands = self._build_fixture()
        dec = search.score_utterance("Prefix Caching とは", kb_indices, strands, default_kb="kb-ai")
        self.assertEqual(dec["route"], "direct")
        self.assertFalse(dec["bypass_reflex"])
        self.assertEqual(
            dec["wait_switch"],
            {"should_wait": False, "mode": "reflex", "reasons": []},
        )


if __name__ == "__main__":
    unittest.main()
