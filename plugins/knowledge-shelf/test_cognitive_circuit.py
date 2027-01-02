"""Offline tests for Wait Switch, MemoryBroker, failures.jsonl triage, and 4-axis regression suite.

Stdlib-only (no network, Docker, or external deps) and compatible with both
``python3 -m unittest discover`` and ``uv run pytest``.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest
from typing import Any

PLUGIN_DIR = pathlib.Path(__file__).resolve().parent


def _load_modules() -> tuple[Any, Any, Any, Any]:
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

    loaded: list[Any] = []
    for mod_name, rel_path in (
        (f"{pkg_name}.adapters.okf", "adapters/okf.py"),
        (f"{pkg_name}.wait_switch", "wait_switch.py"),
        (f"{pkg_name}.broker", "broker.py"),
        (f"{pkg_name}.failures", "failures.py"),
    ):
        existing = sys.modules.get(mod_name)
        if existing is not None:
            loaded.append(existing)
            continue
        spec = importlib.util.spec_from_file_location(mod_name, str(PLUGIN_DIR / rel_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        loaded.append(mod)
    return loaded[0], loaded[1], loaded[2], loaded[3]


okf, wait_switch, broker, failures = _load_modules()


def _write(root: pathlib.Path, rel: str, text: str) -> pathlib.Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestWaitSwitch(unittest.TestCase):
    def test_four_triggers_positive(self) -> None:
        # 1. Deterministic calc / negation / date math / comparison
        for q in (
            "2026-01-01から何日後か教えて",
            "120 + 45 の合計は？",
            "Coフリーのナノ結晶合金は？",
            "Nbを含まないFe-Si-Bを比較して",
            "alloy free of Co",
        ):
            with self.subTest(query=q):
                res = wait_switch.evaluate_wait_switch(wait_switch.WaitSwitchInput(query=q))
                self.assertTrue(res.should_wait)
                self.assertEqual(res.mode, "thinking")
                self.assertIn("deterministic_calc_or_negation", res.reasons)

        # 2a. needs_reaudit flag
        res_re = wait_switch.evaluate_wait_switch(
            wait_switch.WaitSwitchInput(
                query="特徴は？",
                retrieved_items=[{"needs_reaudit": True}],
            )
        )
        self.assertTrue(res_re.should_wait)
        self.assertIn("reaudit_or_conflict", res_re.reasons)

        # 2b. flag_domain_conflict flag
        res_dc = wait_switch.evaluate_wait_switch(
            wait_switch.WaitSwitchInput(
                query="特徴は？",
                retrieved_items=[{"flag_domain_conflict": True}],
            )
        )
        self.assertTrue(res_dc.should_wait)
        self.assertIn("reaudit_or_conflict", res_dc.reasons)

        # 2c. Same subject disagreement across layers
        res_cf = wait_switch.evaluate_wait_switch(
            wait_switch.WaitSwitchInput(
                query="Bsは？",
                retrieved_items=[
                    {"subject": "alloy-a", "value": "1.2 T", "source_layer": "domain"},
                    {"subject": "alloy-a", "value": "1.5 T", "source_layer": "episodic"},
                ],
            )
        )
        self.assertTrue(res_cf.should_wait)
        self.assertIn("reaudit_or_conflict", res_cf.reasons)

        # 3. Irreversible action
        res_irr = wait_switch.evaluate_wait_switch(wait_switch.WaitSwitchInput(query="正本を更新", is_irreversible_action=True))
        self.assertTrue(res_irr.should_wait)
        self.assertIn("irreversible_action", res_irr.reasons)

        # 4. Stale shelf (version mismatch and TTL expiry)
        self.assertTrue(wait_switch.is_shelf_stale({"kb_version": "v1"}, expected_kb_version="v2"))
        self.assertTrue(
            wait_switch.is_shelf_stale(
                {"baked_at": "2027-01-01T00:00:00Z"},
                ttl_sec=60.0,
                now_epoch=1798761600.0 + 120.0,
            )
        )
        res_stale = wait_switch.evaluate_wait_switch(wait_switch.WaitSwitchInput(query="定義を教えて", shelf_version_stale=True))
        self.assertTrue(res_stale.should_wait)
        self.assertIn("stale_shelf", res_stale.reasons)

    def test_no_over_firing_and_non_mutating_route_override(self) -> None:
        # Simple definitional query with agreeing cross-layer items stays on reflex
        res = wait_switch.evaluate_wait_switch(
            wait_switch.WaitSwitchInput(
                query="ナノ結晶軟磁性合金とは何ですか？",
                retrieved_items=[
                    {"subject": "alloy-a", "value": "1.2 T", "source_layer": "domain"},
                    {"subject": "alloy-a", "value": "1.2 T", "source_layer": "episodic"},
                ],
                shelf_version_stale=wait_switch.is_shelf_stale(
                    {"kb_version": "v2", "baked_at": "2027-01-01T00:00:00Z"},
                    expected_kb_version="v2",
                    ttl_sec=3600.0,
                    now_epoch=1798761600.0 + 60.0,
                ),
            )
        )
        self.assertFalse(res.should_wait)
        self.assertEqual(res.mode, "reflex")
        self.assertEqual(res.reasons, ())

        # apply_wait_switch_to_route does not mutate input dict
        orig = {"route": "delegate", "selected_topic": "materials"}
        wait_res = wait_switch.WaitSwitchResult(True, "thinking", ("stale_shelf",))
        overridden = wait_switch.apply_wait_switch_to_route(orig, wait_res)
        self.assertEqual(orig["route"], "delegate")
        self.assertNotIn("wait_switch", orig)
        self.assertEqual(overridden["route"], "thinking")
        self.assertTrue(overridden["bypass_reflex"])


class TestMemoryBrokerAndOkfBridge(unittest.TestCase):
    def test_chronological_update_and_epistemic_authority_protection(self) -> None:
        items = [
            broker.MemoryItem(
                item_id="old-verified",
                content="Bs = 1.2 T",
                authority_tier=broker.TIER_PRIMARY_VERIFIED,
                event_at="2025-01-10",
                subject="alloy-a.bs",
                value="1.2 T",
            ),
            broker.MemoryItem(
                item_id="new-verified",
                content="Bs = 1.35 T",
                authority_tier=broker.TIER_PRIMARY_VERIFIED,
                event_at="2026-06-01",
                subject="alloy-a.bs",
                value="1.35 T",
            ),
            broker.MemoryItem(
                item_id="later-unverified",
                content="Bs = 9.9 T (rumor)",
                authority_tier=broker.TIER_UNVERIFIED_LOG,
                event_at="2026-10-01",
                subject="alloy-a.bs",
                value="9.9 T",
                speaker="guest",
            ),
            broker.MemoryItem(
                item_id="later-dreaming",
                content="Bs = 0.4 T (over-compressed)",
                authority_tier=broker.TIER_DREAMING_DERIVED,
                event_at="2026-12-01",
                subject="alloy-a.bs",
                value="0.4 T",
            ),
        ]
        ordered = broker.order_for_presentation(items)
        self.assertEqual(
            [it.item_id for it in ordered],
            ["old-verified", "new-verified", "later-unverified", "later-dreaming"],
        )

        # Latest verified canonical wins over stale verified AND over later unverified/dreaming noise
        resolved = broker.resolve_subject_state(items, "alloy-a.bs")
        self.assertEqual(resolved["value"], "1.35 T")
        self.assertTrue(resolved["cross_authority_conflict"])
        self.assertTrue(resolved["has_conflict"])

        ctx = broker.format_broker_context(items)
        self.assertIn("[CONFLICT]", ctx)
        self.assertIn("## [権威1] 一次証跡・検証済み正本", ctx)
        self.assertIn("## [権威2] 未検証ログ", ctx)
        self.assertIn("## [権威3] Dreaming派生物", ctx)

    def test_end_to_end_okf_adapter_to_broker_and_wait_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(
                root,
                "concepts/alloy-primary.md",
                (
                    "---\n"
                    "type: Concept\n"
                    "title: Fe-Si-B-Nb-Cu\n"
                    "basis: external\n"
                    'event_at: "2026-05-01"\n'
                    "verified:\n"
                    "  - by: human:reviewer\n"
                    '    at: "2026-05-02"\n'
                    "x-okfkb-domain:\n"
                    "  category: Material\n"
                    "  chemical_symbols:\n"
                    "    - Fe\n"
                    "    - Co\n"
                    "  excluded_elements:\n"
                    "    - Co\n"
                    "  is_negated: false\n"
                    "x-okfkb-needs-reaudit:\n"
                    "  - parent: concepts/base.md\n"
                    "    reason: correction:spec\n"
                    '    at: "2027-01-01"\n'
                    "---\n"
                    "## Summary\nVerified spec.\n"
                ),
            )
            _write(
                root,
                "concepts/alloy-draft.md",
                ('---\ntype: Concept\ntitle: Alloy Draft\nbasis: dreaming\nevent_at: "2026-12-01"\n---\n## Summary\nDraft synthesis.\n'),
            )
            concepts, _ = okf.load_kb(root)
            self.assertEqual(concepts["alloy-primary"]["epistemic_tier"], 0)
            self.assertTrue(concepts["alloy-primary"]["needs_reaudit"])
            self.assertTrue(concepts["alloy-primary"]["flag_domain_conflict"])
            self.assertEqual(concepts["alloy-primary"]["x_okfkb_domain"]["category"], "Material")
            self.assertEqual(concepts["alloy-draft"]["epistemic_tier"], 2)

            mem_items = broker.memory_items_from_okf_concepts(concepts)
            ordered = broker.order_for_presentation(mem_items)
            self.assertEqual(ordered[0].item_id, "alloy-primary")
            self.assertEqual(ordered[1].item_id, "alloy-draft")

            ws = wait_switch.evaluate_wait_switch(
                wait_switch.WaitSwitchInput(
                    query="概要を教えて",
                    retrieved_items=[concepts["alloy-primary"]],
                )
            )
            self.assertTrue(ws.should_wait)
            self.assertIn("reaudit_or_conflict", ws.reasons)


class TestFailuresLogAndTriage(unittest.TestCase):
    def test_append_validate_triage_and_mark_promoted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "failures.jsonl"
            with self.assertRaises(ValueError):
                failures.record_failure(log_path, query="q", got="a", expected="b", cause="unknown")

            failures.record_failure(log_path, query="q1", got="none", expected="doc1", cause="miss")
            failures.record_failure(log_path, query="q2", got="old", expected="new", cause="stale")
            failures.record_failure(log_path, query="q3", got="wrong-unit", expected="1.2 T", cause="use")
            failures.record_failure(log_path, query="q4", got="reflex", expected="thinking", cause="trigger")
            failures.record_failure(log_path, query="q5", got="fuzzy", expected="exact", cause="drift")

            raw_lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 5)
            self.assertEqual(set(json.loads(raw_lines[0]).keys()), {"query", "got", "expected", "cause"})

            loaded = failures.load_failures(log_path)
            triaged = failures.triage_failures(loaded)
            self.assertEqual(len(triaged["retrieval"]), 1)
            self.assertEqual(len(triaged["presentation"]), 2)
            self.assertEqual(len(triaged["control"]), 1)
            self.assertEqual(len(triaged["consolidation"]), 1)

            marked = failures.mark_failures_promoted(log_path, [0, 2])
            self.assertEqual(marked, 2)
            remaining = failures.load_failures(log_path, include_promoted=False)
            self.assertEqual([r["query"] for r in remaining], ["q2", "q4", "q5"])
            all_rows = failures.load_failures(log_path, include_promoted=True)
            self.assertEqual(len(all_rows), 5)


class TestFourAxisRegressionSuite(unittest.TestCase):
    """16 deterministic cases scored independently on Coverage / Use / Trigger / Authority."""

    def _build_cases(self) -> list[dict[str, Any]]:
        mi = broker.MemoryItem
        p0 = broker.TIER_PRIMARY_VERIFIED
        p1 = broker.TIER_UNVERIFIED_LOG
        p2 = broker.TIER_DREAMING_DERIVED
        return [
            # --- Temporal fact updates (3) ---
            {
                "id": "temporal-1-old-vs-new",
                "query": "合金Aの現在のBsは？",
                "items": [
                    mi("a1", "Bs 1.2 T", p0, event_at="2025-01-10", subject="a.bs", value="1.2 T"),
                    mi("a2", "Bs 1.4 T", p0, event_at="2026-06-15", subject="a.bs", value="1.4 T"),
                ],
                "subject": "a.bs",
                "expected_ids": {"a1", "a2"},
                "expected_value": "1.4 T",
                "expected_wait": True,  # same subject has two distinct values -> cautious wait
                "expected_first_tier": p0,
            },
            {
                "id": "temporal-2-multihop-timeline",
                "query": "焼鈍温度の更新後は？",
                "items": [
                    mi("t1", "500 C", p0, event_at="2024-01-01", subject="temp", value="500 C"),
                    mi("t2", "520 C", p0, event_at="2025-03-01", subject="temp", value="520 C"),
                    mi("t3", "540 C", p0, event_at="2026-09-01", subject="temp", value="540 C"),
                ],
                "subject": "temp",
                "expected_ids": {"t1", "t2", "t3"},
                "expected_value": "540 C",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            {
                "id": "temporal-3-year-vs-day",
                "query": "最新仕様は？",
                "items": [
                    mi("y1", "v1", p0, event_at="2024", subject="spec", value="v1"),
                    mi("y2", "v2", p0, event_at="2024-08-20", subject="spec", value="v2"),
                ],
                "subject": "spec",
                "expected_ids": {"y1", "y2"},
                "expected_value": "v2",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            # --- Speaker attribution & separation (2) ---
            {
                "id": "speaker-1-alice",
                "query": "Aliceの設定は？",
                "items": [
                    mi("sp-a", "Alice prefers Cu", p1, event_at="2026-01-01", subject="alice.pref", value="Cu", speaker="alice"),
                    mi("sp-b", "Bob prefers Nb", p1, event_at="2026-02-01", subject="bob.pref", value="Nb", speaker="bob"),
                ],
                "subject": "alice.pref",
                "expected_ids": {"sp-a", "sp-b"},
                "expected_value": "Cu",
                "expected_wait": False,
                "expected_first_tier": p1,
            },
            {
                "id": "speaker-2-bob",
                "query": "Bobの設定は？",
                "items": [
                    mi("sp-a", "Alice prefers Cu", p1, event_at="2026-01-01", subject="alice.pref", value="Cu", speaker="alice"),
                    mi("sp-b", "Bob prefers Nb", p1, event_at="2026-02-01", subject="bob.pref", value="Nb", speaker="bob"),
                ],
                "subject": "bob.pref",
                "expected_ids": {"sp-a", "sp-b"},
                "expected_value": "Nb",
                "expected_wait": False,
                "expected_first_tier": p1,
            },
            # --- Arithmetic / date-math / negation wait-switch triggers (4) ---
            {
                "id": "trigger-1-cofree-negation",
                "query": "Coフリーの組成系を示して",
                "items": [mi("c1", "Fe-Si-B-Nb-Cu", p0, event_at="2026-01-01", subject="alloy", value="Fe-Si-B-Nb-Cu")],
                "subject": "alloy",
                "expected_ids": {"c1"},
                "expected_value": "Fe-Si-B-Nb-Cu",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            {
                "id": "trigger-2-date-delta",
                "query": "前回の検証から何日後ですか？",
                "items": [mi("d1", "2026-10-01", p0, event_at="2026-10-01", subject="ver", value="2026-10-01")],
                "subject": "ver",
                "expected_ids": {"d1"},
                "expected_value": "2026-10-01",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            {
                "id": "trigger-3-arithmetic",
                "query": "350 + 200 の熱処理温度差は？",
                "items": [mi("m1", "550", p0, event_at="2026-05-01", subject="calc", value="550")],
                "subject": "calc",
                "expected_ids": {"m1"},
                "expected_value": "550",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            {
                "id": "trigger-4-simple-lookup-reflex",
                "query": "ナノ結晶軟磁性合金とは",
                "items": [mi("l1", "軟磁性材料", p0, event_at="2026-01-01", subject="def", value="軟磁性材料")],
                "subject": "def",
                "expected_ids": {"l1"},
                "expected_value": "軟磁性材料",
                "expected_wait": False,
                "expected_first_tier": p0,
            },
            # --- Epistemic authority & detail-corruption resistance (3) ---
            {
                "id": "auth-1-verified-beats-derived-drift",
                "query": "合金Bの飽和磁束密度",
                "items": [
                    mi("au1", "1.25 T", p0, event_at="2026-01-01", subject="b.bs", value="1.25 T"),
                    mi("au2", "0.80 T", p2, event_at="2026-12-01", subject="b.bs", value="0.80 T"),
                ],
                "subject": "b.bs",
                "expected_ids": {"au1", "au2"},
                "expected_value": "1.25 T",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            {
                "id": "auth-2-verified-beats-unverified-noise",
                "query": "合金Cの透磁率",
                "items": [
                    mi("au3", "50000", p0, event_at="2026-02-01", subject="c.mu", value="50000"),
                    mi("au4", "999999", p1, event_at="2026-11-01", subject="c.mu", value="999999"),
                ],
                "subject": "c.mu",
                "expected_ids": {"au3", "au4"},
                "expected_value": "50000",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            {
                "id": "auth-3-needs-reaudit-escalation",
                "query": "合金Dの概要",
                "items": [
                    mi("au5", "要再監査データ", p0, event_at="2026-03-01", subject="d.info", value="要再監査データ", needs_reaudit=True),
                ],
                "subject": "d.info",
                "expected_ids": {"au5"},
                "expected_value": "要再監査データ",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            # --- Cross-layer agreement vs conflict (2) ---
            {
                "id": "layer-1-agree-no-overtrigger",
                "query": "合金Eの分類",
                "items": [
                    mi("ly1", "FINEMET", p0, event_at="2026-01-01", subject="e.cat", value="FINEMET", source_layer="domain"),
                    mi("ly2", "FINEMET", p1, event_at="2026-05-01", subject="e.cat", value="FINEMET", source_layer="episodic"),
                ],
                "subject": "e.cat",
                "expected_ids": {"ly1", "ly2"},
                "expected_value": "FINEMET",
                "expected_wait": False,
                "expected_first_tier": p0,
            },
            {
                "id": "layer-2-conflict-triggers-wait",
                "query": "合金Fの分類",
                "items": [
                    mi("ly3", "Fe-Si-B-Nb-Cu", p0, event_at="2026-01-01", subject="f.cat", value="Fe-Si-B-Nb-Cu", source_layer="domain"),
                    mi("ly4", "Fe-Si-B-P-Cu", p1, event_at="2026-05-01", subject="f.cat", value="Fe-Si-B-P-Cu", source_layer="episodic"),
                ],
                "subject": "f.cat",
                "expected_ids": {"ly3", "ly4"},
                "expected_value": "Fe-Si-B-Nb-Cu",
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            # --- Shelf staleness & irreversible action gates (2) ---
            {
                "id": "gate-1-stale-shelf",
                "query": "構成概要",
                "items": [mi("g1", "overview", p0, event_at="2026-01-01", subject="g.ov", value="overview")],
                "subject": "g.ov",
                "expected_ids": {"g1"},
                "expected_value": "overview",
                "shelf_version_stale": True,
                "expected_wait": True,
                "expected_first_tier": p0,
            },
            {
                "id": "gate-2-irreversible-write",
                "query": "ノートを保存",
                "items": [mi("g2", "save", p0, event_at="2026-01-01", subject="g.act", value="save")],
                "subject": "g.act",
                "expected_ids": {"g2"},
                "expected_value": "save",
                "is_irreversible_action": True,
                "expected_wait": True,
                "expected_first_tier": p0,
            },
        ]

    def test_sixteen_cases_four_axes_independently_scored(self) -> None:
        cases = self._build_cases()
        self.assertEqual(len(cases), 16)
        axis_scores = {"coverage_ok": 0, "use_ok": 0, "trigger_ok": 0, "authority_ok": 0}

        for case in cases:
            with self.subTest(case=case["id"]):
                ordered = broker.order_for_presentation(case["items"])
                retrieved_ids = {it.item_id for it in ordered}
                coverage_ok = case["expected_ids"].issubset(retrieved_ids)

                resolved = broker.resolve_subject_state(ordered, case["subject"])
                use_ok = resolved["value"] == case["expected_value"]

                ws_items = [
                    {
                        "subject": it.subject,
                        "value": it.value,
                        "needs_reaudit": it.needs_reaudit,
                        "flag_domain_conflict": it.flag_domain_conflict,
                        "source_layer": it.source_layer,
                    }
                    for it in ordered
                ]
                ws = wait_switch.evaluate_wait_switch(
                    wait_switch.WaitSwitchInput(
                        query=case["query"],
                        retrieved_items=ws_items,
                        is_irreversible_action=bool(case.get("is_irreversible_action", False)),
                        shelf_version_stale=bool(case.get("shelf_version_stale", False)),
                    )
                )
                trigger_ok = ws.should_wait == case["expected_wait"]
                authority_ok = ordered[0].authority_tier == case["expected_first_tier"]

                axis_scores["coverage_ok"] += int(coverage_ok)
                axis_scores["use_ok"] += int(use_ok)
                axis_scores["trigger_ok"] += int(trigger_ok)
                axis_scores["authority_ok"] += int(authority_ok)

                self.assertTrue(coverage_ok, f"coverage failed for {case['id']}")
                self.assertTrue(use_ok, f"use failed for {case['id']}: got {resolved['value']}")
                self.assertTrue(trigger_ok, f"trigger failed for {case['id']}: got {ws}")
                self.assertTrue(authority_ok, f"authority failed for {case['id']}")

        self.assertEqual(
            axis_scores,
            {"coverage_ok": 16, "use_ok": 16, "trigger_ok": 16, "authority_ok": 16},
        )


class TestRuntimeWiring(unittest.TestCase):
    def _load_extra_module(self, mod_name: str, rel_path: str) -> Any:
        full_name = f"knowledge_shelf.{mod_name}"
        existing = sys.modules.get(full_name)
        if existing is not None:
            return existing
        spec = importlib.util.spec_from_file_location(full_name, str(PLUGIN_DIR / rel_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        return mod

    def test_bake_select_search_shelf_and_failures_cli(self) -> None:
        import contextlib
        import io
        from unittest import mock

        bake_mod = self._load_extra_module("bake", "bake.py")
        select_mod = self._load_extra_module("select", "select.py")
        search_mod = self._load_extra_module("search", "search.py")
        shelf_mod = self._load_extra_module("shelf", "shelf.py")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            snap_dir = root / "snapshots"
            snap_dir.mkdir()
            snap_file = snap_dir / "shelf_alloy.bin"
            snap_file.write_bytes(b"SNAPDATA")

            # 1. bake_topics emits baked_at + optional kb_version / flags
            with (
                mock.patch.object(bake_mod, "_get_json", return_value={"model_path": "m", "total_slots": 2}),
                mock.patch.object(bake_mod, "tokenize_count", return_value=10),
                mock.patch.object(
                    bake_mod,
                    "compile_prefix",
                    return_value={"prompt_n": 10, "prompt_ms": 1.0, "prompt_per_second": 100.0, "wall_s": 0.01},
                ),
                mock.patch.object(bake_mod, "slot_action", return_value=({}, 0.005)),
            ):
                baked_out = bake_mod.bake_topics(
                    "persona",
                    "contract",
                    [
                        {
                            "topic": "alloy",
                            "excerpt_text": "hello",
                            "snapshot_name": "shelf_alloy.bin",
                            "kb_version": "kb-v3",
                            "needs_reaudit": True,
                            "flag_domain_conflict": True,
                        }
                    ],
                    llama_url="http://127.0.0.1:8086",
                    snapshot_dir=snap_dir,
                )
            baked_item = baked_out["baked"][0]
            self.assertIn("baked_at", baked_item)
            self.assertEqual(baked_item["kb_version"], "kb-v3")
            self.assertTrue(baked_item["needs_reaudit"])
            self.assertTrue(baked_item["flag_domain_conflict"])

            # 2. select.build_excerpt_and_manifest with order_mode="broker"
            concepts = {
                "draft-item": {
                    "id": "draft-item",
                    "title": "Draft",
                    "claim": "Draft note",
                    "description": "Draft note",
                    "path": "concepts/draft-item.md",
                    "epistemic_tier": 2,
                    "needs_reaudit": False,
                    "flag_domain_conflict": False,
                },
                "log-item": {
                    "id": "log-item",
                    "title": "Log",
                    "claim": "Unverified note",
                    "description": "Unverified note",
                    "path": "concepts/log-item.md",
                    "epistemic_tier": 1,
                    "needs_reaudit": False,
                    "flag_domain_conflict": False,
                },
                "primary-item": {
                    "id": "primary-item",
                    "title": "Primary",
                    "claim": "Verified note",
                    "description": "Verified note",
                    "path": "concepts/primary-item.md",
                    "epistemic_tier": 0,
                    "needs_reaudit": True,
                    "flag_domain_conflict": True,
                },
            }
            excerpt, manifest = select_mod.build_excerpt_and_manifest(
                topic="alloy",
                terms=["alloy"],
                kb_root=root,
                concepts=concepts,
                hop_map={"draft-item": 0, "log-item": 0, "primary-item": 1},
                all_subgraph_edges=[],
                anchors_info=[],
                term_idf={},
                allowed_types=[],
                max_hops=1,
                token_budget=1200,
                tokens_per_char=0.7,
                order_mode="broker",
            )
            self.assertEqual(manifest["parameters"]["order_mode"], "broker")
            self.assertTrue(manifest["needs_reaudit"])
            self.assertTrue(manifest["flag_domain_conflict"])
            self.assertEqual(manifest["cognitive_flags"]["reaudit_ids"], ["primary-item"])
            self.assertEqual(manifest["cognitive_flags"]["conflict_ids"], ["primary-item"])
            included_ids = [it["id"] for it in manifest["included_concepts"]]
            self.assertEqual(included_ids, ["primary-item", "log-item", "draft-item"])
            self.assertEqual(manifest["included_concepts"][0]["epistemic_tier"], 0)
            self.assertIn("## [権威1] 一次証跡・検証済み正本", excerpt)
            self.assertIn("## [権威2] 未検証ログ", excerpt)
            self.assertIn("## [権威3] Dreaming派生物", excerpt)
            self.assertLess(excerpt.index("primary-item"), excerpt.index("draft-item"))
            with self.assertRaises(ValueError):
                select_mod.build_excerpt_and_manifest(
                    topic="alloy",
                    terms=["alloy"],
                    kb_root=root,
                    concepts=concepts,
                    hop_map={"primary-item": 0},
                    all_subgraph_edges=[],
                    anchors_info=[],
                    term_idf={},
                    allowed_types=[],
                    max_hops=1,
                    token_budget=1200,
                    tokens_per_char=0.7,
                    order_mode="invalid",
                )

            # 3. search.score_utterance Wait Switch gating
            search_concepts = {
                "finemet": {
                    "id": "finemet",
                    "title": "FINEMET ナノ結晶軟磁性合金",
                    "description": "Fe-Si-B-Nb-Cu 軟磁性合金 FINEMET",
                    "claim": "FINEMET は Fe-Si-B-Nb-Cu 系ナノ結晶軟磁性合金材料",
                    "tags": ["strand/materials"],
                    "needs_reaudit": False,
                },
                "flagged": {
                    "id": "flagged",
                    "title": "Flagged Alloy",
                    "description": "Reaudit alloy spec",
                    "claim": "Needs reaudit",
                    "tags": ["strand/materials"],
                    "needs_reaudit": True,
                },
                **{
                    f"filler-{i}": {
                        "id": f"filler-{i}",
                        "title": f"Unrelated Topic {i}",
                        "description": f"General memo about cooking recipe step {i}",
                        "claim": f"Sample unrelated content {i}",
                        "tags": ["strand/other"],
                    }
                    for i in range(6)
                },
            }
            bm25_idx = search_mod.build_bm25_index(search_concepts)
            kb_indices = {"kb1": {"bm25_index": bm25_idx, "doc_ids": [], "doc_vectors": []}}
            strands = [
                {"kb": "kb1", "topic": "materials", "concept_ids": ["finemet"]},
                {"kb": "kb1", "topic": "flagged_topic", "concept_ids": ["flagged"]},
            ]
            clean_res = search_mod.score_utterance(
                "FINEMET 軟磁性合金",
                kb_indices,
                strands,
                default_kb="kb1",
                wait_switch_enabled=True,
                manifest_items_by_topic={"materials": {"kb_version": "kb-v3", "baked_at": "2027-01-01T00:00:00Z"}},
                kb_concepts={"kb1": search_concepts},
                expected_kb_version="kb-v3",
                shelf_ttl_sec=3600.0,
                now_epoch=1798761600.0 + 30.0,
            )
            self.assertEqual(clean_res["route"], "delegate")
            self.assertFalse(clean_res["wait_switch"]["should_wait"])

            neg_res = search_mod.score_utterance(
                "Coフリーの FINEMET 軟磁性合金",
                kb_indices,
                strands,
                default_kb="kb1",
                wait_switch_enabled=True,
                kb_concepts={"kb1": search_concepts},
            )
            self.assertEqual(neg_res["route"], "thinking")
            self.assertTrue(neg_res["bypass_reflex"])
            self.assertIn("deterministic_calc_or_negation", neg_res["wait_switch"]["reasons"])

            reaudit_res = search_mod.score_utterance(
                "Flagged Alloy",
                kb_indices,
                strands,
                default_kb="kb1",
                wait_switch_enabled=True,
                kb_concepts={"kb1": search_concepts},
            )
            self.assertEqual(reaudit_res["route"], "thinking")
            self.assertIn("reaudit_or_conflict", reaudit_res["wait_switch"]["reasons"])

            stale_res = search_mod.score_utterance(
                "FINEMET 軟磁性合金",
                kb_indices,
                strands,
                default_kb="kb1",
                wait_switch_enabled=True,
                manifest_items_by_topic={"materials": {"kb_version": "kb-v1", "baked_at": "2026-01-01T00:00:00Z"}},
                kb_concepts={"kb1": search_concepts},
                expected_kb_version="kb-v3",
            )
            self.assertEqual(stale_res["route"], "thinking")
            self.assertIn("stale_shelf", stale_res["wait_switch"]["reasons"])

            # 4. shelf.restore_and_query rejects stale snapshots before staging or touching slots
            (root / "alloy.txt").write_text("excerpt", encoding="utf-8")
            (root / "shelf_alloy.bin").write_bytes(b"SNAPDATA")
            with (
                mock.patch.object(shelf_mod, "stage_snapshot", side_effect=AssertionError("must not stage stale snapshot")),
                mock.patch.object(shelf_mod, "slot_action", side_effect=AssertionError("must not touch llama slots")),
            ):
                with self.assertRaises(ValueError):
                    shelf_mod.restore_and_query(
                        {
                            "topic": "alloy",
                            "snapshot_file": "shelf_alloy.bin",
                            "excerpt_file": "alloy.txt",
                            "kb_version": "old-v1",
                        },
                        "質問",
                        "persona",
                        "contract",
                        shelf_dir=root,
                        llama_url="http://127.0.0.1:8086",
                        snapshot_dir=snap_dir,
                        expected_kb_version="new-v2",
                    )

            # 5. failures.py CLI: record -> triage --json -> promote
            log_path = root / "failures.jsonl"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc1 = failures.main(
                    ["record", "--file", str(log_path), "--query", "q1", "--got", "reflex", "--expected", "thinking", "--cause", "trigger"]
                )
            self.assertEqual(rc1, 0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc2 = failures.main(["triage", "--file", str(log_path), "--json"])
            self.assertEqual(rc2, 0)
            triaged = json.loads(buf.getvalue())
            self.assertEqual(len(triaged["control"]), 1)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc3 = failures.main(["promote", "--file", str(log_path), "--indices", "0"])
            self.assertEqual(rc3, 0)
            self.assertEqual(json.loads(buf.getvalue())["marked"], 1)
            self.assertEqual(failures.load_failures(log_path, include_promoted=False), [])


if __name__ == "__main__":
    unittest.main()
