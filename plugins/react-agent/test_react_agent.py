"""Offline unit tests for plugins/react-agent (stdlib only, no network or real model)."""

from __future__ import annotations

import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

PLUGIN_DIR = pathlib.Path(__file__).resolve().parent


def _load_package() -> types.ModuleType:
    """Load plugins/react-agent as package ``react_agent`` without mutating sys.path."""
    pkg_name = "react_agent"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PLUGIN_DIR)]  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg

    for mod_name, filename in (
        (f"{pkg_name}._kb_loader", "_kb_loader.py"),
        (f"{pkg_name}.events", "events.py"),
        (f"{pkg_name}.tools", "tools.py"),
        (f"{pkg_name}.graph_map", "graph_map.py"),
        (f"{pkg_name}.llm", "llm.py"),
        (f"{pkg_name}.agent", "agent.py"),
        (f"{pkg_name}.cli", "cli.py"),
    ):
        spec = importlib.util.spec_from_file_location(mod_name, str(PLUGIN_DIR / filename))
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load {mod_name}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return pkg


_PKG = _load_package()
events = sys.modules["react_agent.events"]
tools = sys.modules["react_agent.tools"]
graph_map = sys.modules["react_agent.graph_map"]
llm = sys.modules["react_agent.llm"]
agent = sys.modules["react_agent.agent"]
cli = sys.modules["react_agent.cli"]


class ScriptedLLM:
    """Deterministic mock LLMClient returning pre-scripted responses and recording calls."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None = None,
    ) -> Any:
        self.calls.append(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "response_format": response_format,
            }
        )
        content = (
            self._responses.pop(0) if self._responses else '{"thought":"done","action":"final","action_input":{},"final_answer":"fallback"}'
        )
        return llm.LLMResponse(
            content=content,
            elapsed_ms=12.5,
            prompt_n=120,
            predicted_n=40,
            raw={"mock": True},
        )


def _create_synthetic_kb(root: pathlib.Path) -> pathlib.Path:
    concepts_dir = root / "concepts"
    concepts_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "kv-cache.md": """---
title: KVキャッシュ
description: Transformer推論でAttentionのKey/Valueを再利用して高速化する機構
tags: [inference, cache]
---

## 主張
KVキャッシュをスロット単位で保存・復元すると長いプレフィックスの再計算を避けられます。

## 詳細
会話履歴が増えるほどprefill削減効果が大きくなります。また[swa-full](swa-full.md)設定と組み合わせます。

## 関連概念
- [prefix-cache](prefix-cache.md)
- [patent-xyz](patent-xyz.md)
""",
        "prefix-cache.md": """---
title: Prefix Cache
description: 共通のシステムプロンプトや知識ブロックのKVを事前計算して使い回す手法
tags: [inference, cag]
---

## 主張
Prefix Cacheにより、固定指示文と知識抜粋を数msで復元できます。

## 関連概念
- [dreaming](dreaming.md)
- [foo-fto-check](foo-fto-check.md)
""",
        "swa-full.md": """---
title: SWA Full Mode
description: Sliding Window Attention利用モデルで全層のKV状態を保持するllama.cppオプション
tags: [llama-cpp, inference]
---

## 主張
`--swa-full` を指定しないと一部スナップショット復元で不整合が起きることがあります。
""",
        "dreaming.md": """---
title: Hybrid Dreaming
description: アイドル時や夜間バッチでappend_bufferを整理しhot_memoryへ統合する仕組み
tags: [memory, dreaming]
---

## 主張
会話中は追記バッファに溜め、アイドル時に統合することで応答遅延を抑えます。
""",
        "patent-xyz.md": """---
title: Patent XYZ
description: FTO excluded patent entry
type: patent
tags: [patent]
---

## 主張
This secret patent entry must never be returned when exclude_fto=True.
""",
        "foo-fto-check.md": """---
title: Foo FTO Check
description: Freedom-to-operate analysis entry
tags: [fto]
---

## 主張
This FTO note must never be returned when exclude_fto=True.
""",
    }
    for name, body in files.items():
        (concepts_dir / name).write_text(body, encoding="utf-8")

    (root / "synonyms.json").write_text(
        json.dumps({"groups": [["kv-cache", "KV Cache", "キーバリューキャッシュ"]]}, ensure_ascii=False),
        encoding="utf-8",
    )
    return root


class TestReactAgentCore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.kb_root = _create_synthetic_kb(pathlib.Path(self._tmp.name))
        self.toolkit = tools.OkfKbToolkit(self.kb_root, exclude_fto=True)
        self.registry = tools.ToolRegistry()
        self.toolkit.register_tools(self.registry)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_multi_step_happy_path_and_event_order(self) -> None:
        mock_llm = ScriptedLLM(
            [
                json.dumps(
                    {
                        "thought": "まずKVキャッシュに関する概念を検索する",
                        "action": "search_kb",
                        "action_input": {"query": "KVキャッシュ", "top_k": 3},
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "thought": "kv-cache の本文と関連リンクを確認する",
                        "action": "get_concept",
                        "action_input": {"concept_id": "kv-cache", "mode": "full"},
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "thought": "関連概念を1hop展開して周辺情報を確認する",
                        "action": "expand_links",
                        "action_input": {"concept_id": "kv-cache", "hops": 1},
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "thought": "必要な根拠が揃ったので回答を作成する",
                        "action": "final",
                        "action_input": {},
                        "final_answer": "KVキャッシュは再利用機構です (kv-cache)。Prefix Cache (prefix-cache) や SWA Full Mode (swa-full) と連携します。",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        emitted: list[Any] = []
        react = agent.ReactAgent(
            mock_llm,
            self.registry,
            agent.AgentConfig(max_steps=5),
            kb_concept_count=self.toolkit.concept_count,
        )
        result = react.run("KVキャッシュと関連機能を教えて", on_event=emitted.append)

        kinds = [e.kind for e in emitted]
        self.assertEqual(
            kinds,
            [
                "run_start",
                "step_start",
                "thought_action",
                "observation",
                "step_start",
                "thought_action",
                "observation",
                "step_start",
                "thought_action",
                "observation",
                "step_start",
                "guard",
                "thought_action",
                "final_answer",
            ],
        )
        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.total_steps, 4)
        self.assertIn("kv-cache", result.visited_concepts)
        self.assertIn("prefix-cache", result.visited_concepts)
        self.assertIn("swa-full", result.visited_concepts)
        self.assertIn("kv-cache", result.citations)
        self.assertIn("prefix-cache", result.citations)
        self.assertIn("swa-full", result.citations)
        self.assertNotIn("patent-xyz", result.visited_concepts)
        self.assertNotIn("foo-fto-check", result.visited_concepts)

    def test_single_step_completion(self) -> None:
        mock_llm = ScriptedLLM(
            [
                json.dumps(
                    {
                        "thought": "すぐに回答可能",
                        "action": "final",
                        "action_input": {},
                        "final_answer": "簡潔な回答です。",
                    },
                    ensure_ascii=False,
                )
            ]
        )
        react = agent.ReactAgent(mock_llm, self.registry, agent.AgentConfig(max_steps=4))
        result = react.run("テスト質問")
        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.total_steps, 1)
        self.assertEqual(result.answer, "簡潔な回答です。")

    def test_duplicate_action_guard_prevents_reexecution(self) -> None:
        call_count = 0

        def _counting_handler(args: dict[str, Any]) -> Any:
            nonlocal call_count
            call_count += 1
            return self.toolkit.search_kb(str(args.get("query", "")), 2)

        reg = tools.ToolRegistry()
        reg.register(
            tools.ToolSpec(
                name="search_kb",
                description="test search",
                parameters_schema={"type": "object"},
                handler=_counting_handler,
            )
        )
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "1st", "action": "search_kb", "action_input": {"query": "dreaming"}}),
                json.dumps({"thought": "dup", "action": "search_kb", "action_input": {"query": "dreaming"}}),
                json.dumps({"thought": "finish", "action": "final", "action_input": {}, "final_answer": "Hybrid Dreaming (dreaming)"}),
            ]
        )
        react = agent.ReactAgent(mock_llm, reg, agent.AgentConfig(max_steps=4))
        result = react.run("Dreamingとは？")
        self.assertEqual(call_count, 1)
        guards = [e for e in result.events if e.kind == "guard"]
        self.assertEqual(len(guards), 1)
        self.assertEqual(guards[0].data["reason"], "duplicate_action")
        self.assertEqual(result.stop_reason, "completed")

    def test_unknown_tool_guard_recovers(self) -> None:
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "wrong tool", "action": "web_search", "action_input": {"q": "kv"}}),
                json.dumps({"thought": "done", "action": "final", "action_input": {}, "final_answer": "復旧しました。"}),
            ]
        )
        react = agent.ReactAgent(mock_llm, self.registry, agent.AgentConfig(max_steps=3))
        result = react.run("質問")
        guards = [e for e in result.events if e.kind == "guard"]
        self.assertEqual(len(guards), 1)
        self.assertEqual(guards[0].data["reason"], "unknown_tool")
        self.assertEqual(result.stop_reason, "completed")

    def test_parse_resilience_fenced_extracted_and_retry(self) -> None:
        parsed_fenced, mode_fenced = agent.parse_react_step(
            '```json\n{"thought": "ok", "action": "search_kb", "action_input": {"query": "kv"}}\n```'
        )
        self.assertIsNotNone(parsed_fenced)
        self.assertEqual(mode_fenced, "json_direct")

        parsed_prose, mode_prose = agent.parse_react_step(
            '承知しました。\n{"thought": "ok", "action": "final", "action_input": {}, "final_answer": "hi"}\n以上です。'
        )
        self.assertIsNotNone(parsed_prose)
        self.assertEqual(mode_prose, "json_extracted")

        mock_llm = ScriptedLLM(
            [
                "not json at all!!!",
                json.dumps({"thought": "fixed", "action": "final", "action_input": {}, "final_answer": "リトライで成功"}),
            ]
        )
        react = agent.ReactAgent(mock_llm, self.registry, agent.AgentConfig(max_steps=3, max_parse_retries=1))
        result = react.run("パーステスト")
        guards = [e for e in result.events if e.kind == "guard" and e.data["reason"] == "parse_retry"]
        self.assertEqual(len(guards), 1)
        ta = next(e for e in result.events if e.kind == "thought_action")
        self.assertEqual(ta.data["parse_mode"], "retry")
        self.assertEqual(result.answer, "リトライで成功")

    def test_max_steps_triggers_synthesis_fallback(self) -> None:
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "step1", "action": "search_kb", "action_input": {"query": "KVキャッシュ"}}),
                json.dumps({"thought": "step2", "action": "get_concept", "action_input": {"concept_id": "kv-cache"}}),
                "強制統合でまとめた回答です (kv-cache)。",
            ]
        )
        react = agent.ReactAgent(mock_llm, self.registry, agent.AgentConfig(max_steps=2))
        result = react.run("詳しく教えて")
        self.assertEqual(result.stop_reason, "max_steps_reached")
        self.assertEqual(result.total_steps, 2)
        self.assertEqual(result.answer, "強制統合でまとめた回答です (kv-cache)。")
        self.assertEqual(len(mock_llm.calls), 3)
        self.assertIsNone(mock_llm.calls[-1]["response_format"])

    def test_observation_truncation_and_budget_trimming(self) -> None:
        big_text = "あ" * 1000
        reg = tools.ToolRegistry()
        reg.register(
            tools.ToolSpec(
                name="big_tool",
                description="returns large output",
                parameters_schema={"type": "object"},
                handler=lambda _args: tools.ToolResult(content=big_text, summary="大きい出力", meta={}),
            )
        )
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "1", "action": "big_tool", "action_input": {"n": 1}}),
                json.dumps({"thought": "2", "action": "big_tool", "action_input": {"n": 2}}),
                json.dumps({"thought": "3", "action": "final", "action_input": {}, "final_answer": "完了"}),
            ]
        )
        cfg = agent.AgentConfig(max_steps=4, max_observation_chars=200, max_scratchpad_chars=300)
        react = agent.ReactAgent(mock_llm, reg, cfg)
        result = react.run("予算テスト")

        obs_events = [e for e in result.events if e.kind == "observation"]
        self.assertTrue(all(e.data["truncated"] for e in obs_events))
        self.assertTrue(any(e.kind == "guard" and e.data["reason"] == "budget_trimmed" for e in result.events))

    def test_fto_and_patent_strictly_excluded(self) -> None:
        self.assertEqual(self.toolkit.concept_count, 4)
        self.assertNotIn("patent-xyz", self.toolkit.concepts)
        self.assertNotIn("foo-fto-check", self.toolkit.concepts)

        s_res = self.toolkit.search_kb("patent XYZ FTO freedom")
        self.assertNotIn("patent-xyz", s_res.meta["concept_ids"])
        self.assertNotIn("foo-fto-check", s_res.meta["concept_ids"])

        g_res = self.toolkit.get_concept("patent-xyz")
        self.assertFalse(g_res.meta["found"])

        e_res = self.toolkit.expand_links("kv-cache", hops=2)
        self.assertNotIn("patent-xyz", e_res.meta["discovered_ids"])
        self.assertNotIn("foo-fto-check", e_res.meta["discovered_ids"])

        # Confirm compact mode and malformed integer coercion
        c_res = self.toolkit.get_concept("kv-cache", mode="compact")
        self.assertTrue(c_res.meta["found"])
        self.assertEqual(c_res.meta["mode"], "compact")
        s_bad_k = self.registry.execute("search_kb", {"query": "KV", "top_k": "invalid"})
        self.assertGreaterEqual(s_bad_k.meta["hit_count"], 1)

    def test_renderers_and_jsonl_trace(self) -> None:
        user_buf = io.StringIO()
        dbg_buf = io.StringIO()
        user_renderer = events.ConsoleEventRenderer(debug=False, stream=user_buf)
        dbg_renderer = events.ConsoleEventRenderer(debug=True, stream=dbg_buf)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_path = pathlib.Path(tmpdir) / "trace.jsonl"
            mock_llm = ScriptedLLM(
                [
                    json.dumps({"thought": "検索します", "action": "search_kb", "action_input": {"query": "Prefix Cache"}}),
                    json.dumps(
                        {"thought": "完了", "action": "final", "action_input": {}, "final_answer": "Prefix Cache (prefix-cache) です。"}
                    ),
                ]
            )
            react = agent.ReactAgent(mock_llm, self.registry, agent.AgentConfig(max_steps=3), kb_concept_count=self.toolkit.concept_count)
            with events.JsonlTraceWriter(trace_path) as writer:

                def _emit(ev: Any) -> None:
                    user_renderer(ev)
                    dbg_renderer(ev)
                    writer(ev)

                react.run("Prefix Cacheとは？", on_event=_emit)

            user_out = user_buf.getvalue()
            dbg_out = dbg_buf.getvalue()
            self.assertIn("🔎 調査開始", user_out)
            self.assertIn("[Step 1/3] 思考: 検索します", user_out)
            self.assertIn("◀ 結果:", user_out)
            self.assertIn("📝 回答:", user_out)
            self.assertNotIn("[debug]", user_out)
            self.assertIn("[debug] elapsed=", dbg_out)
            self.assertIn("prompt_n=120", dbg_out)

            lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(lines[0]["kind"], "run_start")
            self.assertEqual(lines[-1]["kind"], "final_answer")

    def test_llama_http_client_payload_and_url_validation(self) -> None:
        with self.assertRaises(ValueError):
            llm.LlamaHttpClient("file:///etc/passwd")

        captured: dict[str, Any] = {}

        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"thought":"ok","action":"final","action_input":{},"final_answer":"x"}',
                                    "reasoning_content": "internal thought trace",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "timings": {"prompt_n": 77, "predicted_n": 22},
                    }
                ).encode("utf-8")

        def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeResp:
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp()

        client_slot1 = llm.LlamaHttpClient("http://127.0.0.1:8086", slot=1, enable_thinking=True, timeout_sec=240.0)
        self.assertTrue(client_slot1.cache_prompt)
        client_slot0 = llm.LlamaHttpClient("http://127.0.0.1:8086", slot=0)
        self.assertFalse(client_slot0.cache_prompt)

        rf = llm.build_react_step_response_format(["search_kb"])
        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            resp = client_slot1.complete(
                [{"role": "user", "content": "hi"}],
                max_tokens=256,
                temperature=0.0,
                response_format=rf,
            )

        self.assertEqual(captured["url"], "http://127.0.0.1:8086/v1/chat/completions")
        self.assertEqual(captured["timeout"], 240.0)
        self.assertEqual(captured["payload"]["id_slot"], 1)
        self.assertTrue(captured["payload"]["cache_prompt"])
        self.assertFalse(captured["payload"]["stream"])
        self.assertEqual(captured["payload"]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(captured["payload"]["response_format"], rf)
        self.assertEqual(resp.prompt_n, 77)
        self.assertEqual(resp.predicted_n, 22)
        self.assertEqual(resp.reasoning_content, "internal thought trace")
        self.assertEqual(resp.finish_reason, "stop")

    def test_prefix_stable_append_only_messages_and_synthesis_reuse(self) -> None:
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "s1", "action": "search_kb", "action_input": {"query": "KVキャッシュ"}}),
                json.dumps({"thought": "s2", "action": "get_concept", "action_input": {"concept_id": "kv-cache"}}),
                "統合回答 (kv-cache)",
            ]
        )
        react = agent.ReactAgent(mock_llm, self.registry, agent.AgentConfig(max_steps=2))
        result = react.run("KVキャッシュとは？")
        self.assertEqual(result.stop_reason, "max_steps_reached")
        self.assertEqual(len(mock_llm.calls), 3)
        # Prefix (system + initial user prompt) stays identical across steps 1, 2, and synthesis
        p0 = mock_llm.calls[0]["messages"]
        p1 = mock_llm.calls[1]["messages"]
        p2 = mock_llm.calls[2]["messages"]
        self.assertEqual(p0[:2], p1[:2])
        self.assertEqual(p1[:4], p2[:4])
        self.assertGreater(len(p1), len(p0))
        self.assertGreater(len(p2), len(p1))

    def test_thinking_mode_bumps_max_tokens_and_handles_reasoning_content(self) -> None:
        class _ThinkingLLM:
            enable_thinking = True

            def __init__(self, responses: list[Any]) -> None:
                self._responses = list(responses)
                self.calls: list[dict[str, Any]] = []

            def complete(self, messages: list[dict[str, Any]], *, max_tokens: int, temperature: float, response_format: Any = None) -> Any:
                self.calls.append({"messages": messages, "max_tokens": max_tokens, "response_format": response_format})
                return self._responses.pop(0)

        # Case 1: content empty, JSON present inside reasoning_content -> reasoning_fallback
        t_llm = _ThinkingLLM(
            [
                llm.LLMResponse(
                    content="",
                    elapsed_ms=20.0,
                    prompt_n=100,
                    predicted_n=80,
                    reasoning_content='思考結果: {"thought": "思考から救出", "action": "final", "action_input": {}, "final_answer": "救出成功"}',
                    finish_reason="stop",
                )
            ]
        )
        react = agent.ReactAgent(t_llm, self.registry, agent.AgentConfig(max_steps=2))
        res = react.run("thinkingテスト")
        self.assertEqual(res.answer, "救出成功")
        self.assertGreaterEqual(t_llm.calls[0]["max_tokens"], 2048)
        ta = next(e for e in res.events if e.kind == "thought_action")
        self.assertEqual(ta.data["parse_mode"], "reasoning_fallback")
        self.assertIn("思考結果:", ta.data["reasoning_content"])

        # Case 2: finish_reason=length with empty content -> thinking_truncated guard emitted
        t_llm2 = _ThinkingLLM(
            [
                llm.LLMResponse(
                    content="",
                    elapsed_ms=20.0,
                    prompt_n=100,
                    predicted_n=2048,
                    reasoning_content="延々と考えてトークンを使い切った...",
                    finish_reason="length",
                ),
                llm.LLMResponse(
                    content=json.dumps({"thought": "短縮", "action": "final", "action_input": {}, "final_answer": "リトライで完了"}),
                    elapsed_ms=10.0,
                    prompt_n=120,
                    predicted_n=30,
                    finish_reason="stop",
                ),
            ]
        )
        react2 = agent.ReactAgent(t_llm2, self.registry, agent.AgentConfig(max_steps=2, max_parse_retries=1))
        res2 = react2.run("thinking上限テスト")
        guard_reasons = [e.data["reason"] for e in res2.events if e.kind == "guard"]
        self.assertIn("thinking_truncated", guard_reasons)
        self.assertIn("parse_retry", guard_reasons)
        self.assertEqual(res2.answer, "リトライで完了")

    def test_cli_main_with_mock_llm_and_request_timeout(self) -> None:
        buf = io.StringIO()
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "ok", "action": "final", "action_input": {}, "final_answer": "CLI回答"}),
            ]
        )
        with (
            mock.patch.object(llm, "LlamaHttpClient", return_value=mock_llm) as ctor,
            mock.patch("sys.stdout", buf),
        ):
            rc = cli.main(
                [
                    "--kb-root",
                    str(self.kb_root),
                    "--question",
                    "CLIテスト",
                    "--max-steps",
                    "2",
                    "--request-timeout",
                    "240",
                    "--no-cache-prompt",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("CLI回答", buf.getvalue())
        self.assertEqual(ctor.call_args.kwargs["timeout_sec"], 240.0)
        self.assertIs(ctor.call_args.kwargs["cache_prompt"], False)

    def test_synthesis_prompt_uses_survey_map_format(self) -> None:
        for prompt in (agent.DEFAULT_AGENT_SYSTEM_INSTRUCTIONS, agent.SYNTHESIS_SYSTEM_INSTRUCTIONS):
            self.assertIn("## 中心概念", prompt)
            self.assertIn("## 周辺・関連概念", prompt)
            self.assertIn("## 関係・構造マップ", prompt)
            self.assertIn("## 参照概念", prompt)
        self.assertIn('get_concept(mode="compact")', agent.DEFAULT_AGENT_SYSTEM_INSTRUCTIONS)

    def test_get_concept_compact_default_with_title_links_and_full_explicit(self) -> None:
        default_res = self.toolkit.get_concept("kv-cache")
        self.assertTrue(default_res.meta["found"])
        self.assertEqual(default_res.meta["mode"], "compact")
        self.assertIn("### 関連リンク", default_res.content)
        self.assertIn("- related: Prefix Cache (prefix-cache)", default_res.content)
        self.assertIn("- inline: SWA Full Mode (swa-full)", default_res.content)
        self.assertNotIn("## 詳細", default_res.content)
        self.assertNotIn("patent-xyz", default_res.content)

        full_res = self.toolkit.get_concept("kv-cache", mode="full")
        self.assertTrue(full_res.meta["found"])
        self.assertEqual(full_res.meta["mode"], "full")
        self.assertIn("## 詳細", full_res.content)
        self.assertIn("### 関連リンク", full_res.content)
        self.assertIn("- related: Prefix Cache (prefix-cache)", full_res.content)
        self.assertIn("- inline: SWA Full Mode (swa-full)", full_res.content)
        self.assertNotIn("patent-xyz", full_res.content)

    def test_get_concept_and_follow_links_cap_relation_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            kb_dir = pathlib.Path(tmpdir) / "concepts"
            kb_dir.mkdir(parents=True, exist_ok=True)
            links_md = "\n".join(f"- [node-{i:02d}](node-{i:02d}.md)" for i in range(18))
            (kb_dir / "hub.md").write_text(
                f"---\ntitle: Hub Concept\ndescription: Central hub\n---\n\n## 主張\nCenter node.\n\n## 関連概念\n{links_md}\n",
                encoding="utf-8",
            )
            for i in range(18):
                (kb_dir / f"node-{i:02d}.md").write_text(
                    f"---\ntitle: Node {i:02d}\ndescription: Related node {i:02d}\n---\n\n## 主張\nSummary {i:02d}.\n",
                    encoding="utf-8",
                )
            tk = tools.OkfKbToolkit(tmpdir, exclude_fto=True, max_links=5)
            c_res = tk.get_concept("hub")
            self.assertEqual(c_res.meta["mode"], "compact")
            self.assertEqual(c_res.meta["links_total"], 18)
            self.assertEqual(c_res.meta["links_shown"], 5)
            self.assertEqual(c_res.meta["links_omitted"], 13)
            self.assertIn("Node 00 (node-00)", c_res.content)
            self.assertIn("省略", c_res.content)

            f_res = tk.follow_links("hub", hops=1, limit=4)
            self.assertEqual(f_res.meta["total_edges"], 18)
            self.assertEqual(f_res.meta["omitted_edges"], 14)
            self.assertEqual(len(f_res.meta["edges"]), 4)
            self.assertIn("省略", f_res.content)

    def test_step_output_cap_guidance_on_truncated_observation(self) -> None:
        reg = tools.ToolRegistry()
        reg.register(
            tools.ToolSpec(
                name="big_tool",
                description="returns large output",
                parameters_schema={"type": "object"},
                handler=lambda _args: tools.ToolResult(content="x" * 500, summary="大きい出力", meta={}),
            )
        )
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "1", "action": "big_tool", "action_input": {}}),
                json.dumps({"thought": "2", "action": "final", "action_input": {}, "final_answer": "ok"}),
            ]
        )
        react = agent.ReactAgent(mock_llm, reg, agent.AgentConfig(max_steps=3, max_observation_chars=120))
        res = react.run("cap test")
        obs = next(e for e in res.events if e.kind == "observation")
        self.assertTrue(obs.data["truncated"])
        self.assertIn("上限超過のため省略", obs.data["content"])
        self.assertIn("edge_types", obs.data["content"])

    def test_context_compression_of_old_steps_keeps_recent(self) -> None:
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "s1", "action": "search_kb", "action_input": {"query": "KVキャッシュ"}}),
                json.dumps({"thought": "s2", "action": "get_concept", "action_input": {"concept_id": "kv-cache"}}),
                json.dumps({"thought": "s3", "action": "follow_links", "action_input": {"concept_id": "kv-cache"}}),
                json.dumps({"thought": "s4", "action": "final", "action_input": {}, "final_answer": "完了"}),
            ]
        )
        cfg = agent.AgentConfig(max_steps=5, keep_recent_observations=2, compress_old_steps=True, max_scratchpad_chars=6000)
        react = agent.ReactAgent(mock_llm, self.registry, cfg)
        res = react.run("compression test")
        self.assertEqual(res.stop_reason, "completed")
        # Step 4 has 3 prior observations -> step 1 should be compressed into a summary
        guards = [e for e in res.events if e.kind == "guard" and e.data["reason"] == "budget_trimmed"]
        self.assertGreaterEqual(len(guards), 1)
        step4_user_msg = mock_llm.calls[3]["messages"][1]["content"]
        self.assertIn("過去ステップのため要約", step4_user_msg)
        self.assertIn("[Step 3]", step4_user_msg)

    def test_parse_react_step_repair_and_truncation_recovery(self) -> None:
        # Trailing comma + raw newline in string
        parsed_tc, mode_tc = agent.parse_react_step('{"thought": "line1\nline2", "action": "search_kb", "action_input": {"query": "kv",},}')
        self.assertIsNotNone(parsed_tc)
        assert parsed_tc is not None
        self.assertEqual(mode_tc, "json_repaired")
        self.assertEqual(parsed_tc["action"], "search_kb")

        # Unclosed code fence + truncated JSON object
        parsed_trunc, mode_trunc = agent.parse_react_step(
            '```json\n{"thought": "調べる", "action": "follow_links", "action_input": {"concept_id": "kv-cache"'
        )
        self.assertIsNotNone(parsed_trunc)
        assert parsed_trunc is not None
        self.assertEqual(mode_trunc, "json_repaired")
        self.assertEqual(parsed_trunc["action"], "follow_links")
        self.assertEqual(parsed_trunc["action_input"]["concept_id"], "kv-cache")

        # Truncated mid-string in final_answer
        parsed_mid, mode_mid = agent.parse_react_step(
            '{"thought": "まとめる", "action": "final", "action_input": {}, "final_answer": "途中まで'
        )
        self.assertIsNotNone(parsed_mid)
        assert parsed_mid is not None
        self.assertEqual(mode_mid, "json_repaired")
        self.assertEqual(parsed_mid["action"], "final")

    def test_truncated_final_falls_back_to_synthesis(self) -> None:
        class _TruncatedFinalLLM:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            def complete(self, messages: list[dict[str, Any]], *, max_tokens: int, temperature: float, response_format: Any = None) -> Any:
                self.calls.append({"messages": messages, "response_format": response_format})
                if len(self.calls) == 1:
                    return llm.LLMResponse(
                        content='{"thought": "done", "action": "final", "action_input": {}, "final_answer": "途中',
                        elapsed_ms=10.0,
                        finish_reason="length",
                    )
                return llm.LLMResponse(
                    content="## 中心概念\n- KVキャッシュ (kv-cache)",
                    elapsed_ms=10.0,
                    finish_reason="stop",
                )

        t_llm = _TruncatedFinalLLM()
        react = agent.ReactAgent(t_llm, self.registry, agent.AgentConfig(max_steps=3))
        res = react.run("truncate final test")
        self.assertEqual(res.stop_reason, "truncated_final")
        self.assertIn("## 中心概念", res.answer)
        guards = [e for e in res.events if e.kind == "guard" and e.data["reason"] == "final_truncated"]
        self.assertEqual(len(guards), 1)

    def test_follow_links_tool_edge_filtering_and_fto_exclusion(self) -> None:
        self.assertIn("follow_links", self.registry.tool_names())
        res = self.registry.execute("follow_links", {"concept_id": "kv-cache", "hops": 2})
        self.assertTrue(res.meta["found"])
        self.assertIn("prefix-cache", res.meta["discovered_ids"])
        self.assertIn("swa-full", res.meta["discovered_ids"])
        self.assertIn("dreaming", res.meta["discovered_ids"])
        self.assertNotIn("patent-xyz", res.meta["discovered_ids"])
        self.assertNotIn("foo-fto-check", res.meta["discovered_ids"])
        self.assertIn("-[related]->", res.content)
        self.assertIn("-[inline]->", res.content)

        # Edge type filter
        inline_only = self.toolkit.follow_links("kv-cache", edge_types=["inline"], hops=1)
        self.assertEqual(inline_only.meta["discovered_ids"], ["swa-full"])
        self.assertEqual(inline_only.meta["edge_types"], ["inline"])

        # Reverse edge (related_in)
        rev_res = self.toolkit.follow_links("prefix-cache", edge_types=["related_in"], hops=1)
        self.assertEqual(rev_res.meta["discovered_ids"], ["kv-cache"])

        # FTO target directly rejected
        fto_res = self.toolkit.follow_links("patent-xyz")
        self.assertFalse(fto_res.meta["found"])
        self.assertEqual(fto_res.meta["edges"], [])

        # Invalid edge types handled cleanly
        bad_res = self.toolkit.follow_links("kv-cache", edge_types=["nonexistent"])
        self.assertTrue(bad_res.meta["found"])
        self.assertEqual(bad_res.meta["edges"], [])

    def test_min_steps_rejects_early_final_then_completes(self) -> None:
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "early", "action": "final", "action_input": {}, "final_answer": "早すぎる回答"}),
                json.dumps({"thought": "search", "action": "search_kb", "action_input": {"query": "KVキャッシュ"}}),
                json.dumps(
                    {
                        "thought": "done",
                        "action": "final",
                        "action_input": {},
                        "final_answer": "十分な調査後の回答 (kv-cache)。",
                    }
                ),
            ]
        )
        react = agent.ReactAgent(mock_llm, self.registry, agent.AgentConfig(max_steps=4, min_steps=3))
        result = react.run("KVキャッシュとは？")
        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.total_steps, 3)
        self.assertEqual(result.answer, "十分な調査後の回答 (kv-cache)。")
        guards = [e for e in result.events if e.kind == "guard" and e.data["reason"] == "completion_rejected"]
        self.assertEqual(len(guards), 1)
        self.assertEqual(guards[0].data["required"], "min_steps")

    def test_require_relation_check_enforced_until_edge_or_full_concept(self) -> None:
        mock_llm = ScriptedLLM(
            [
                json.dumps({"thought": "search", "action": "search_kb", "action_input": {"query": "KVキャッシュ"}}),
                json.dumps({"thought": "try final", "action": "final", "action_input": {}, "final_answer": "定義のみ"}),
                json.dumps({"thought": "follow", "action": "follow_links", "action_input": {"concept_id": "kv-cache", "hops": 1}}),
                json.dumps(
                    {
                        "thought": "done",
                        "action": "final",
                        "action_input": {},
                        "final_answer": "kv-cache は prefix-cache と連携します (kv-cache, prefix-cache)。",
                    }
                ),
            ]
        )
        react = agent.ReactAgent(mock_llm, self.registry, agent.AgentConfig(max_steps=5, require_relation_check=True))
        result = react.run("KVキャッシュとPrefix Cacheの関係は？")
        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.total_steps, 4)
        guards = [e for e in result.events if e.kind == "guard" and e.data["reason"] == "completion_rejected"]
        self.assertEqual(len(guards), 1)
        self.assertEqual(guards[0].data["required"], "relation_check")

    def test_cli_accepts_min_steps_and_require_relation_check_flags(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["--kb-root", str(self.kb_root), "-q", "関係は？", "--min-steps", "3", "--require-relation-check"])
        self.assertEqual(args.min_steps, 3)
        self.assertTrue(args.require_relation_check)


class TestGraphMap(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.kb_root = _create_synthetic_kb(pathlib.Path(self._tmp.name))
        self.toolkit = tools.OkfKbToolkit(self.kb_root, exclude_fto=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_build_graph_map_1hop_and_2hop_and_fto_excluded(self) -> None:
        cfg_1 = graph_map.GraphMapConfig(seed_top_k=1, hops=1, max_nodes=20, max_edges=30)
        res_1 = graph_map.build_graph_map(self.toolkit, "KVキャッシュ", cfg_1)
        self.assertEqual(res_1.seed_ids, ["kv-cache"])
        self.assertEqual([n.concept_id for n in res_1.center_nodes], ["kv-cache"])
        periph_1 = {n.concept_id for n in res_1.periphery_nodes}
        self.assertIn("prefix-cache", periph_1)
        self.assertNotIn("patent-xyz", periph_1)
        self.assertNotIn("patent-xyz", res_1.citations)
        self.assertIn("## 中心概念", res_1.markdown)
        self.assertIn("## 周辺・関連概念", res_1.markdown)
        self.assertIn("## 関係・構造マップ", res_1.markdown)
        self.assertIn("## 参照概念", res_1.markdown)

        cfg_2 = graph_map.GraphMapConfig(seed_top_k=1, hops=2, max_nodes=20, max_edges=30)
        res_2 = graph_map.build_graph_map(self.toolkit, "KVキャッシュ", cfg_2)
        periph_2 = {n.concept_id for n in res_2.periphery_nodes}
        self.assertIn("dreaming", periph_2)
        self.assertNotIn("patent-xyz", periph_2)
        self.assertNotIn("patent-xyz", res_2.citations)
        self.assertGreaterEqual(len(res_2.edges), len(res_1.edges))

    def test_build_graph_map_is_deterministic(self) -> None:
        cfg = graph_map.GraphMapConfig(seed_top_k=2, hops=2, max_nodes=20, max_edges=30)
        a = graph_map.build_graph_map(self.toolkit, "KVキャッシュ Prefix Cache", cfg)
        b = graph_map.build_graph_map(self.toolkit, "KVキャッシュ Prefix Cache", cfg)
        self.assertEqual(a.seed_ids, b.seed_ids)
        self.assertEqual(a.citations, b.citations)
        self.assertEqual(a.edges, b.edges)
        self.assertEqual(a.markdown, b.markdown)

    def test_build_graph_map_caps_nodes_and_edges(self) -> None:
        cfg = graph_map.GraphMapConfig(seed_top_k=1, hops=2, max_nodes=2, max_edges=1)
        res = graph_map.build_graph_map(self.toolkit, "KVキャッシュ", cfg)
        self.assertLessEqual(len(res.citations), 2)
        self.assertLessEqual(len(res.edges), 1)
        self.assertTrue(res.truncated_nodes)
        self.assertTrue(res.truncated_edges)
        self.assertIn("省略", res.markdown)

    def test_build_graph_map_empty_and_no_match(self) -> None:
        empty = graph_map.build_graph_map(self.toolkit, "   ")
        self.assertEqual(empty.seed_ids, [])
        self.assertEqual(empty.citations, [])
        self.assertIn("## 中心概念", empty.markdown)

        nomatch = graph_map.build_graph_map(self.toolkit, "zzzzunknownterm999")
        self.assertEqual(nomatch.seed_ids, [])
        self.assertEqual(nomatch.citations, [])

    def test_build_graph_map_to_dict_serializable(self) -> None:
        res = graph_map.build_graph_map(self.toolkit, "KVキャッシュ")
        payload = res.to_dict()
        encoded = json.dumps(payload, ensure_ascii=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["seed_ids"], res.seed_ids)
        self.assertEqual(decoded["citations"], res.citations)
        self.assertIsNone(decoded["narration"])

    def test_cli_map_mode_no_llm_and_trace_out(self) -> None:
        trace_path = pathlib.Path(self._tmp.name) / "map_trace.jsonl"
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = cli.main(
                [
                    "--kb-root",
                    str(self.kb_root),
                    "--question",
                    "KVキャッシュとPrefix Cacheの関係",
                    "--map",
                    "--map-seeds",
                    "2",
                    "--map-hops",
                    "2",
                    "--trace-out",
                    str(trace_path),
                ]
            )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("## 中心概念", out)
        self.assertIn("## 周辺・関連概念", out)
        self.assertIn("## 関係・構造マップ", out)
        self.assertIn("## 参照概念", out)
        self.assertIn("deterministic graph_map", out)
        self.assertNotIn("patent-xyz", out)

        lines = trace_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertGreaterEqual(len(record["citations"]), 1)

    def test_proposal_a_edge_dedup_description_summary_and_compact_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            concepts = root / "concepts"
            concepts.mkdir(parents=True)
            (concepts / "alpha.md").write_text(
                "---\ntitle: Alpha System（長い副題）\n"
                "description: Alphaの説明文を優先して表示する。\n"
                "tags: [strand/core, alpha]\n---\n\n"
                "## 主張\n（要旨と本文 §1 に基づく。）Alphaの主張本文。\n\n## 関連概念\n- [beta](beta.md)\n- [bridge-1](bridge-1.md)\n- [a-only](a-only.md)\n",
                encoding="utf-8",
            )
            (concepts / "beta.md").write_text(
                "---\ntitle: Beta System（別の副題）\n"
                "description: Betaの説明文。\n"
                "tags: [strand/core, beta]\n---\n\n"
                "## 主張\nBetaの主張。\n\n## 関連概念\n- [alpha](alpha.md)\n- [bridge-1](bridge-1.md)\n- [b-only](b-only.md)\n",
                encoding="utf-8",
            )
            (concepts / "bridge-1.md").write_text(
                "---\ntitle: Bridge Hub\ndescription: 共通橋渡し概念。\ntags: [strand/other]\n---\n\n## 主張\n橋渡し。\n",
                encoding="utf-8",
            )
            (concepts / "a-only.md").write_text(
                "---\ntitle: Alpha Unique\ndescription: Alpha固有。\ntags: [strand/core]\n---\n\n## 主張\n固有A。\n",
                encoding="utf-8",
            )
            (concepts / "b-only.md").write_text(
                "---\ntitle: Beta Unique\ndescription: Beta固有。\ntags: [strand/core]\n---\n\n## 主張\n固有B。\n",
                encoding="utf-8",
            )
            tk = tools.OkfKbToolkit(root, exclude_fto=True)
            cfg = graph_map.GraphMapConfig(seed_top_k=2, hops=1, max_nodes=20, max_edges=20)
            res = graph_map.build_graph_map(tk, "Alpha Beta", cfg)

            # Description preferred over claim note prefix
            alpha_node = next(n for n in res.center_nodes if n.concept_id == "alpha")
            self.assertIn("Alphaの説明文", alpha_node.summary)
            self.assertNotIn("要旨と本文", alpha_node.summary)

            # Bidirectional related/related_in collapsed to single ↔ edge
            direct = [e for e in res.merged_edges if e.category == "seed_to_seed"]
            self.assertEqual(len(direct), 1)
            self.assertEqual(direct[0].symbol, "↔")

            # Bridge prioritized before seed-unique
            self.assertIn("bridge-1", res.bridge_ids)
            cats = [e.category for e in res.merged_edges]
            self.assertLess(cats.index("bridge"), cats.index("seed_unique"))

            # Compact card <= 1900 chars, full md + Mermaid attachment, thread chunks <= 1900
            self.assertLessEqual(len(res.compact_card), 1900)
            self.assertIn("Alpha System", res.compact_card)
            self.assertIn("Alphaの説明文を優先して表示する。", res.compact_card)
            self.assertNotIn("共通橋渡し概念。", res.compact_card)
            self.assertIn("```mermaid", res.attachment_markdown)
            self.assertTrue(res.attachment_filename.endswith(".md"))
            self.assertIn("other", dict(res.strand_counts))
            for chunk in res.thread_chunks:
                self.assertLessEqual(len(chunk), 1900)

    def test_compact_card_full_center_desc_periphery_names_only_and_section_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            concepts = root / "concepts"
            concepts.mkdir(parents=True)
            long_desc_a = "Alphaの詳細な説明文です。" + ("推論最適化とキャッシュ再利用の仕組みを長く解説します。" * 18)
            long_desc_b = "Betaの詳細な説明文です。" + ("ページングとブロック管理の設計を長く解説します。" * 18)
            (concepts / "alpha.md").write_text(
                f"---\ntitle: Alpha System\ndescription: {long_desc_a}\ntags: [strand/core]\n---\n\n"
                "## 主張\n主張A。\n\n## 関連概念\n- [beta](beta.md)\n- [bridge-1](bridge-1.md)\n",
                encoding="utf-8",
            )
            (concepts / "beta.md").write_text(
                f"---\ntitle: Beta System\ndescription: {long_desc_b}\ntags: [strand/core]\n---\n\n"
                "## 主張\n主張B。\n\n## 関連概念\n- [alpha](alpha.md)\n- [bridge-1](bridge-1.md)\n",
                encoding="utf-8",
            )
            (concepts / "bridge-1.md").write_text(
                "---\ntitle: Bridge Hub\ndescription: この橋渡し説明文はコンパクトカードに出してはいけない。\ntags: [strand/other]\n---\n\n## 主張\n橋渡し。\n",
                encoding="utf-8",
            )
            tk = tools.OkfKbToolkit(root, exclude_fto=True)
            res = graph_map.build_graph_map(tk, "Alpha Beta", graph_map.GraphMapConfig(seed_top_k=2, hops=1))

            # Full descriptions preserved without truncation
            self.assertIn(long_desc_a, res.compact_card)
            self.assertIn(long_desc_b, res.compact_card)
            # Periphery/bridge shows name only, no description
            self.assertIn("Bridge Hub", res.compact_card)
            self.assertNotIn("この橋渡し説明文はコンパクトカードに出してはいけない。", res.compact_card)
            # Splits cleanly into <= 2 messages of <= 1900 chars at section boundary
            msgs = graph_map.split_card_messages(res.compact_card, max_chars=1900, max_messages=2)
            self.assertGreaterEqual(len(msgs), 1)
            self.assertLessEqual(len(msgs), 2)
            for msg in msgs:
                self.assertLessEqual(len(msg), 1900)
            if len(msgs) == 2:
                self.assertIn("**🌐 周辺概念（", msgs[1])

    def test_compact_card_v3_top10_periphery_and_relations_rest_counts_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            concepts = root / "concepts"
            concepts.mkdir(parents=True)
            links = "\n".join(f"- [node-{i:02d}](node-{i:02d}.md)" for i in range(15))
            (concepts / "center.md").write_text(
                "---\ntitle: Center Hub\ndescription: Center full description must stay intact.\ntags: [strand/core]\n---\n\n"
                f"## 主張\n主張。\n\n## 関連概念\n{links}\n",
                encoding="utf-8",
            )
            for i in range(15):
                (concepts / f"node-{i:02d}.md").write_text(
                    f"---\ntitle: Periph {i:02d}\ndescription: Secret detail {i:02d} must not appear.\ntags: [strand/other]\n---\n\n"
                    "## 主張\n主張。\n",
                    encoding="utf-8",
                )
            tk = tools.OkfKbToolkit(root, exclude_fto=True)
            res = graph_map.build_graph_map(tk, "Center Hub", graph_map.GraphMapConfig(seed_top_k=1, hops=1, max_nodes=40, max_edges=40))

            card = res.compact_card
            # Center keeps full description
            self.assertIn("Center full description must stay intact.", card)
            # Top 10 periphery names compact, rest count only
            self.assertIn("**🌐 周辺概念（上位 10 / 15 件）**", card)
            self.assertIn("Periph 00", card)
            self.assertIn("Periph 09", card)
            self.assertNotIn("Periph 10", card)
            self.assertNotIn("Secret detail 00", card)
            self.assertIn("（ほか 5 概念）", card)
            # !deep compact card has NO relation map, NO attachment line, NO timing footer
            self.assertNotIn("**🔗 関係", card)
            self.assertNotIn("\n- Center Hub ", card)
            self.assertNotIn("📎", card)
            self.assertNotIn("⏱", card)
            # Has fields and refs Top 10, nothing after refs
            self.assertIn("**🏷️ 分野（", card)
            self.assertIn("**📚 参照概念（上位 10 / 16 件）**", card)
            self.assertIn("（ほか 6 件）", card)
            self.assertTrue(card.splitlines()[-1].startswith("**📚 参照概念"))
            # Single compact message well under 1900 chars
            self.assertLessEqual(len(card), 1900)

            # Separate !map relation card has Top 10 relations only
            rel_card = res.relation_card
            self.assertIn("**🔗 関係マップ:", rel_card)
            self.assertIn("**🔗 関係（上位 10 / 15 ペア）**", rel_card)
            self.assertIn("（ほか 5 ペア）", rel_card)
            self.assertEqual(rel_card.count("\n- Center Hub "), 10)
            self.assertNotIn("Center full description must stay intact.", rel_card)
            self.assertNotIn("**🌐 周辺概念", rel_card)
            self.assertLessEqual(len(rel_card), 1900)

    def test_parse_kb_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = pathlib.Path(tmp) / "kb-a"
            b = pathlib.Path(tmp) / "kb-b"
            parsed = graph_map.parse_kb_roots(f" {a} , {b} : {a} , ")
            self.assertEqual(parsed, [a.resolve(), b.resolve()])

    def test_multi_kb_shared_idf_and_low_similarity_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            kb_ai = root / "kb-ai"
            kb_hea = root / "kb-hea"
            (kb_ai / "concepts").mkdir(parents=True)
            (kb_hea / "concepts").mkdir(parents=True)

            # In kb-ai, "エントロピー" is rare (1 doc), which inflates per-KB IDF.
            (kb_ai / "concepts" / "blt.md").write_text(
                "---\ntitle: Byte Latent Transformer\ndescription: 軽量なバイト列モデルでエントロピーに基づくパッチ分割を行う。\n"
                "tags: [strand/arch]\n---\n\n## 主張\n主張。\n",
                encoding="utf-8",
            )
            (kb_ai / "concepts" / "kv-cache.md").write_text(
                "---\ntitle: KVキャッシュ\ndescription: AttentionのKeyとValueを再利用して推論を高速化する。\n"
                "tags: [strand/inference]\n---\n\n## 主張\n主張。\n",
                encoding="utf-8",
            )
            (kb_ai / "concepts" / "paged-attn.md").write_text(
                "---\ntitle: PagedAttention\ndescription: KVキャッシュをページ単位で管理する。\n"
                "tags: [strand/inference]\n---\n\n## 主張\n主張。\n\n## 関連概念\n- [kv-cache](kv-cache.md)\n",
                encoding="utf-8",
            )

            # In kb-hea, "エントロピー" appears in every doc, which collapses per-KB IDF.
            for idx in range(5):
                (kb_hea / "concepts" / f"hea-{idx}.md").write_text(
                    f"---\ntitle: 軽量ハイエントロピー合金 {idx}\n"
                    "description: 多元素固溶体のエントロピー安定化と比強度を設計する合金材料。\n"
                    "tags: [strand/alloy]\n---\n\n## 主張\n主張。\n"
                    + (f"\n## 関連概念\n- [hea-{idx - 1}](hea-{idx - 1}.md)\n" if idx > 0 else ""),
                    encoding="utf-8",
                )
            # FTO patent concept must be excluded by OkfKbToolkit(..., exclude_fto=True).
            (kb_hea / "concepts" / "fto-patent.md").write_text(
                "---\ntitle: 特許 FTO 合金\ndescription: 特許クレーム対象のエントロピー合金。\n"
                "tags: [fto, patent]\n---\n\n## 主張\n特許。\n",
                encoding="utf-8",
            )

            tk_ai = tools.OkfKbToolkit(kb_ai, exclude_fto=True)
            tk_hea = tools.OkfKbToolkit(kb_hea, exclude_fto=True)
            cfg = graph_map.GraphMapConfig(seed_top_k=2, hops=1, min_seed_score=1.0, min_seed_coverage=0.5)

            # HEA query must pick kb-hea despite "エントロピー" being ubiquitous inside kb-hea.
            res_hea = graph_map.build_multi_kb_graph_map({"kb-ai": tk_ai, "kb-hea": tk_hea}, "軽量ハイエントロピー合金", cfg)
            self.assertFalse(res_hea.below_threshold)
            self.assertEqual(res_hea.kb_name, "kb-hea")
            self.assertIn("kb=kb-hea", res_hea.compact_card)
            self.assertNotIn("📎", res_hea.compact_card)
            self.assertNotIn("⏱", res_hea.compact_card)
            self.assertNotIn("fto-patent", res_hea.citations)

            # AI query must pick kb-ai.
            res_ai = graph_map.build_multi_kb_graph_map({"kb-ai": tk_ai, "kb-hea": tk_hea}, "KVキャッシュの仕組み", cfg)
            self.assertFalse(res_ai.below_threshold)
            self.assertEqual(res_ai.kb_name, "kb-ai")
            self.assertIn("kv-cache", res_ai.seed_ids)

            # Noise query with partial incidental token match fails coverage gate.
            res_noise = graph_map.build_multi_kb_graph_map(
                {"kb-ai": tk_ai, "kb-hea": tk_hea},
                "美味しいカレーの軽量レシピ",
                graph_map.GraphMapConfig(seed_top_k=2, hops=1, min_seed_score=1.0, min_seed_coverage=0.5),
            )
            self.assertTrue(res_noise.below_threshold)
            self.assertEqual(res_noise.seed_ids, [])
            self.assertEqual(res_noise.citations, [])
            self.assertIn("見つかりませんでした", res_noise.compact_card)

            # High score gate blocks low-score matches.
            res_high_gate = graph_map.build_multi_kb_graph_map(
                {"kb-ai": tk_ai, "kb-hea": tk_hea},
                "KVキャッシュ",
                graph_map.GraphMapConfig(seed_top_k=2, hops=1, min_seed_score=999.0, min_seed_coverage=0.0),
            )
            self.assertTrue(res_high_gate.below_threshold)
            self.assertEqual(res_high_gate.citations, [])

    def test_cli_map_multi_kb_and_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            kb_ai = root / "kb-ai"
            kb_hea = root / "kb-hea"
            _create_synthetic_kb(kb_ai)
            (kb_hea / "concepts").mkdir(parents=True)
            (kb_hea / "concepts" / "lwhea-alloy.md").write_text(
                "---\ntitle: LW-HEA合金\ndescription: 軽量ハイエントロピー合金の比強度設計。\n---\n\n## 主張\n主張。\n",
                encoding="utf-8",
            )
            out = io.StringIO()
            with mock.patch("sys.stdout", out):
                code = cli.main(
                    [
                        "--map",
                        "--kb-root",
                        f"{kb_ai},{kb_hea}",
                        "--map-min-score",
                        "0.5",
                        "--map-min-coverage",
                        "0.3",
                        "LW-HEA合金",
                    ]
                )
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("lwhea-alloy", text)
            self.assertIn("kb=kb-hea", text)

    def test_concepts_card_names_only_no_descriptions_no_relations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            concepts = root / "concepts"
            concepts.mkdir(parents=True)
            (concepts / "hub.md").write_text(
                "---\ntitle: Center Hub（副題）\n"
                "description: This description must not appear in concepts card.\n"
                "tags: [strand/core]\n---\n\n## 主張\n主張。\n\n## 関連概念\n- [leaf-a](leaf-a.md)\n- [leaf-b](leaf-b.md)\n",
                encoding="utf-8",
            )
            (concepts / "leaf-a.md").write_text(
                "---\ntitle: Leaf Alpha\ndescription: Alpha secret desc.\n---\n\n## 主張\nA。\n",
                encoding="utf-8",
            )
            (concepts / "leaf-b.md").write_text(
                "---\ntitle: Leaf Beta\ndescription: Beta secret desc.\n---\n\n## 主張\nB。\n",
                encoding="utf-8",
            )
            tk = tools.OkfKbToolkit(root, exclude_fto=True)
            res = graph_map.build_graph_map(tk, "Center Hub", graph_map.GraphMapConfig(seed_top_k=1, hops=1))
            card = res.concepts_card
            self.assertIn("**📚 関連概念:", card)
            self.assertIn("Center Hub", card)
            self.assertIn("Leaf Alpha", card)
            self.assertIn("Leaf Beta", card)
            self.assertNotIn("This description must not appear", card)
            self.assertNotIn("Alpha secret desc", card)
            self.assertNotIn("→", card)
            self.assertNotIn("↔", card)
            self.assertNotIn("**🔗 関係", card)

    def test_relation_and_concepts_card_preserve_footer_when_truncated(self) -> None:
        center = [graph_map.GraphMapNode(concept_id="c0", title="Center", summary="", hop=0)]
        periph = [
            graph_map.GraphMapNode(concept_id=f"n{i}", title=f"VeryLongConceptName_{i}_" + ("X" * 90), summary="", hop=1) for i in range(30)
        ]
        c_card = graph_map.format_concepts_card(
            question="Long test",
            center_nodes=center,
            periphery_nodes=periph,
            total_nodes_found=31,
            elapsed_ms=12.3,
            max_chars=400,
            kb_name="kb-test",
        )
        self.assertLessEqual(len(c_card), 400)
        self.assertIn("⏱ `concepts_list`", c_card)

        edges = [
            graph_map.MergedEdge(
                src="c0",
                dst=f"n{i}",
                symbol="→",
                edge_types=("related",),
                hop=1,
                category="seed_unique",
            )
            for i in range(10)
        ]
        r_card = graph_map.format_relation_map_card(
            question="Long test",
            center_nodes=center,
            periphery_nodes=periph,
            merged_edges=edges,
            total_nodes_found=31,
            total_edges_found=10,
            unique_edges_found=10,
            elapsed_ms=12.3,
            max_chars=400,
            kb_name="kb-test",
        )
        self.assertLessEqual(len(r_card), 400)
        self.assertIn("⏱ `relation_map`", r_card)

    def test_deep_top10_fields_refs_nothing_after_and_deepall_and_mapall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            concepts = root / "concepts"
            concepts.mkdir(parents=True)
            links = "\n".join(f"- [node-{i:02d}](node-{i:02d}.md)" for i in range(15))
            (concepts / "center.md").write_text(
                "---\ntitle: Center Hub\ndescription: Center full desc.\ntags: [strand/s-core]\n---\n\n"
                f"## 主張\n主張。\n\n## 関連概念\n{links}\n",
                encoding="utf-8",
            )
            for i in range(15):
                (concepts / f"node-{i:02d}.md").write_text(
                    f"---\ntitle: Periph {i:02d}\ndescription: Desc {i:02d}.\ntags: [strand/s-{i:02d}]\n---\n\n## 主張\n主張。\n",
                    encoding="utf-8",
                )
            tk = tools.OkfKbToolkit(root, exclude_fto=True)

            # !deep default: center, periphery Top10, fields Top10, refs Top10, nothing after
            res = graph_map.build_graph_map(tk, "Center Hub", graph_map.GraphMapConfig(seed_top_k=1, hops=1, max_nodes=40, max_edges=40))
            card = res.compact_card
            self.assertIn("**🎯 中心概念（1 件）**", card)
            self.assertIn("**🌐 周辺概念（上位 10 / 15 件）**", card)
            self.assertIn("（ほか 5 概念）", card)
            self.assertIn("**🏷️ 分野（上位 10 / 16 件", card)
            self.assertIn("（ほか 6 分野）", card)
            self.assertIn("**📚 参照概念（上位 10 / 16 件）**", card)
            self.assertIn("（ほか 6 件）", card)
            self.assertNotIn("📎", card)
            self.assertNotIn("⏱", card)
            self.assertTrue(card.splitlines()[-1].startswith("**📚 参照概念"))

            # !deepall: all periphery, all fields, all refs, nothing after
            res_all = graph_map.build_graph_map(
                tk,
                "Center Hub",
                graph_map.GraphMapConfig(
                    seed_top_k=1,
                    hops=1,
                    max_nodes=200,
                    max_edges=40,
                    compact_max_periphery=200,
                    compact_max_fields=200,
                    compact_max_refs=200,
                    compact_show_all=True,
                ),
            )
            card_all = res_all.compact_card
            self.assertIn("**🌐 周辺概念（全 15 / 15 件）**", card_all)
            self.assertIn("Periph 14", card_all)
            self.assertNotIn("（ほか", card_all)
            self.assertIn("node-14", card_all)
            self.assertNotIn("📎", card_all)
            self.assertNotIn("⏱", card_all)

            # !mapall: all 15 unique pairs
            res_map_all = graph_map.build_graph_map(
                tk,
                "Center Hub",
                graph_map.GraphMapConfig(seed_top_k=1, hops=1, max_nodes=40, max_edges=2000, compact_max_relations=None),
            )
            self.assertIn("**🔗 関係（全 15 / 15 ペア）**", res_map_all.relation_card)
            self.assertNotIn("（ほか", res_map_all.relation_card)
            self.assertEqual(res_map_all.relation_card.count("\n- Center Hub "), 15)


class TestEvidenceContext(unittest.TestCase):
    """Tests for evidence_context.py, tools integration, graph_map integration, and loader safety."""

    def _ev_mod(self) -> Any:
        return tools._load_evidence_context_module()

    def _write_concept(self, root: pathlib.Path, cid: str, content: str) -> pathlib.Path:
        concepts_dir = root / "concepts"
        concepts_dir.mkdir(parents=True, exist_ok=True)
        path = concepts_dir / f"{cid}.md"
        path.write_text(content, encoding="utf-8")
        return path

    def _snapshot_hashes(self, root: pathlib.Path) -> dict[str, str]:
        import hashlib

        out: dict[str, str] = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        return out

    def test_1_frontmatter_temporal_and_sources(self) -> None:
        ev = self._ev_mod()
        # 4 precisions + missing
        self.assertEqual(ev.parse_temporal("2005").precision, "year")
        self.assertEqual(ev.parse_temporal("2025-06").precision, "month")
        self.assertEqual(ev.parse_temporal("2025-06-15").precision, "day")
        self.assertEqual(ev.parse_temporal("2025-03-10T09:00:00+09:00").precision, "datetime")
        self.assertIsNone(ev.parse_temporal(None))
        self.assertIsNone(ev.parse_temporal("null"))
        self.assertIsNone(ev.parse_temporal("2025-02-30"))  # invalid date

        # generated scalar + map; verified scalar + array + x-okfkb-verified-at
        fm_scalar = ev.parse_evidence_frontmatter('---\ngenerated: "2025-03-10T09:00:00+09:00"\nverified: "2026-01-15"\n---\n')
        self.assertEqual(fm_scalar["generated"]["at"], "2025-03-10T09:00:00+09:00")
        self.assertEqual(fm_scalar["verified"], [{"at": "2026-01-15", "by": ""}])

        fm_xver = ev.parse_evidence_frontmatter(
            '---\nbasis: external\nx-okfkb-verified-at: "2026-02-01"\n'
            "sources:\n  - id: arxiv-2310.08560\n    resource: https://arxiv.org/abs/2310.08560\n"
            '    x-okfkb-issued: "2023-10-12"\n    x-okfkb-retrieved: "2026-11-13"\n---\n'
        )
        self.assertEqual(fm_xver["x-okfkb-verified-at"], "2026-02-01")
        # sources[].x-okfkb-issued must NOT be copied to event_at
        self.assertIsNone(fm_xver.get("event_at"))

        # Relation event_at override + inherit
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_concept(
                root,
                "alpha",
                """---
title: Alpha
description: Alpha desc
basis: synthesis
event_at: "2024"
generated:
  by: tester/1
  at: "2026-01-01"
verified:
  - by: reviewer/1
    at: "2026-02-01"
  - by: reviewer/2
    at: "2026-03-01"
sources:
  - id: src-1
    resource: https://example.org/p1
    x-okfkb-issued: "2023-05-01"
relations:
  - rel: refined_from
    target: concepts/beta.md
  - rel: documented_in
    target: concepts/gamma.md
    event_at: "2025-05-01"
---
## 主張
Alpha claim
""",
            )
            self._write_concept(root, "beta", "---\ntitle: Beta\ndescription: Beta desc\n---\n## 主張\nBeta claim\n")
            self._write_concept(root, "gamma", "---\ntitle: Gamma\ndescription: Gamma desc\n---\n## 主張\nGamma claim\n")

            tk = tools.OkfKbToolkit(root)
            idx = tk.get_evidence_index()
            prov = idx.get_provenance("alpha")
            self.assertEqual(prov.basis, "synthesis")
            self.assertEqual(prov.generated_by, "tester/1")
            self.assertEqual(prov.verified_at.raw, "2026-03-01")
            self.assertEqual(prov.recorded_at.raw, "2026-03-01")
            self.assertEqual(prov.event_at.raw, "2024")
            self.assertEqual(prov.sources[0].issued, "2023-05-01")

            res = idx.query("alpha")
            by_dst = {r.dst: r for r in res.explicit_relations}
            self.assertEqual(by_dst["beta"].event_at.raw, "2024")  # inherited
            self.assertEqual(by_dst["gamma"].event_at.raw, "2025-05-01")  # overridden

    def test_2_temporal_compare_and_as_of_filtering(self) -> None:
        ev = self._ev_mod()
        target = ev.parse_temporal("2025-06-15")
        self.assertEqual(ev.compare_temporal_as_of(ev.parse_temporal("2024"), target), "before_or_equal")
        self.assertEqual(ev.compare_temporal_as_of(ev.parse_temporal("2025"), target), "overlap")
        self.assertEqual(ev.compare_temporal_as_of(ev.parse_temporal("2026"), target), "after")
        self.assertEqual(ev.compare_temporal_as_of(None, target), "unknown")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "okfkb-relations.yaml").write_text(
                "version: 1\nrelations:\n  depends_on:\n    transitive: true\n",
                encoding="utf-8",
            )
            self._write_concept(
                root,
                "a",
                """---
title: A
description: A desc
generated: "2025-01-10"
event_at: "2024"
relations:
  - rel: depends_on
    target: b
---
## 主張
A
""",
            )
            self._write_concept(
                root,
                "b",
                """---
title: B
description: B desc
generated: "2025-06-01"
event_at: "2026"
relations:
  - rel: depends_on
    target: c
---
## 主張
B
""",
            )
            self._write_concept(
                root,
                "c",
                """---
title: C
description: C desc
generated: "2025-01-10"
event_at: "2024"
---
## 主張
C
""",
            )
            tk = tools.OkfKbToolkit(root)
            idx = tk.get_evidence_index()

            # Without filter: transitive a -> b -> c exists
            res_all = idx.query("a", max_depth=2)
            self.assertTrue(any(r.dst == "c" and r.inferred_type == "transitive" for r in res_all.inferred_relations))

            # event_as_of blocks middle hop (b has event_at 2026 > 2025-06-15)
            res_ev = idx.query("a", event_as_of="2025-06-15", max_depth=2)
            self.assertFalse(any(r.dst == "c" for r in res_ev.inferred_relations))

            # as_of before recorded excludes a's outgoing edges
            res_rec = idx.query("a", as_of="2024-12-31", max_depth=2)
            self.assertEqual(res_rec.explicit_relations, ())
            self.assertEqual(res_rec.recorded_time_match, "after")

    def test_3_relations_dedup_inverse_symmetric_transitive_cycle_rollup_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "okfkb-relations.yaml").write_text(
                """version: 1
relations:
  introduces:
    inverse: documented_in
  documented_in:
    inverse: introduces
  contrasts_with:
    symmetric: true
    aliases: [contrasts]
  depends_on:
    transitive: true
  strictly_depends_on:
    parent: depends_on
    transitive: false
""",
                encoding="utf-8",
            )
            self._write_concept(
                root,
                "a",
                """---
title: A
description: A desc
relations:
  - rel: introduces
    target: b
  - rel: depends_on
    target: b
  - rel: strictly_depends_on
    target: d
---
## 主張
A
""",
            )
            self._write_concept(
                root,
                "b",
                """---
title: B
description: B desc
relations:
  - rel: documented_in
    target: a
  - rel: contrasts
    target: a
  - rel: depends_on
    target: c
---
## 主張
B
""",
            )
            self._write_concept(
                root,
                "c",
                """---
title: C
description: C desc
relations:
  - rel: depends_on
    target: a
---
## 主張
C
""",
            )
            self._write_concept(root, "d", "---\ntitle: D\ndescription: D desc\n---\n## 主張\nD\n")

            tk = tools.OkfKbToolkit(root)
            idx = tk.get_evidence_index()
            before_hashes = self._snapshot_hashes(root)

            res_a = idx.query("a", max_depth=3)
            # explicit_both dedup: a introduces b <-> b documented_in a
            exp_ab = [r for r in res_a.explicit_relations if r.rel == "introduces" and r.dst == "b"]
            self.assertEqual(len(exp_ab), 1)
            self.assertEqual(exp_ab[0].origin, "explicit_both")
            self.assertEqual(set(exp_ab[0].evidence_refs), {"concepts/a.md", "concepts/b.md"})

            # symmetric inferred (via alias 'contrasts' canonicalized to 'contrasts_with')
            sym = [r for r in res_a.inferred_relations if r.rel == "contrasts_with" and r.dst == "b"]
            self.assertEqual(len(sym), 1)
            self.assertEqual(sym[0].inferred_type, "symmetric")
            self.assertEqual(sym[0].evidence_refs, ("concepts/b.md",))

            # transitive depth 2 with path, cycle (a->b->c->a) terminates
            trans = [r for r in res_a.inferred_relations if r.rel == "depends_on" and r.dst == "c"]
            self.assertEqual(len(trans), 1)
            self.assertEqual(trans[0].inferred_type, "transitive")
            self.assertEqual(len(trans[0].path), 2)

            # inverse inferred from c's perspective (or d)
            res_c = idx.query("c")
            self.assertEqual(res_c.found, True)

            # parent_rollup via relation_filter
            res_rollup = idx.query("a", relation_filter="depends_on")
            rollup_d = [r for r in res_rollup.inferred_relations if r.dst == "d" and r.inferred_type == "parent_rollup"]
            self.assertEqual(len(rollup_d), 1)
            self.assertEqual(rollup_d[0].source_relation, "strictly_depends_on")

            # Verify no KB mutation
            self.assertEqual(before_hashes, self._snapshot_hashes(root))

    def test_4_rules_absent_cycle_and_conflicts(self) -> None:
        ev = self._ev_mod()
        # Absent rules file -> flat
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            report = ev.load_relation_rules(root)
            self.assertFalse(report.loaded)
            self.assertEqual(report.rules, {})
            self.assertEqual(report.warnings, ())

        # Cycle, inverse asymmetry, symmetric+inverse conflict
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "okfkb-relations.yaml").write_text(
                """version: 1
relations:
  cyc_a:
    parent: cyc_b
  cyc_b:
    parent: cyc_a
  inv_x:
    inverse: inv_y
  inv_y:
    inverse: inv_z
  inv_z:
    description: mismatch
  sym_bad:
    symmetric: true
    inverse: other_rel
""",
                encoding="utf-8",
            )
            report = ev.load_relation_rules(root)
            self.assertTrue(report.loaded)
            self.assertTrue(report.rules["cyc_a"].disabled_for_inference)
            self.assertTrue(report.rules["cyc_b"].disabled_for_inference)
            self.assertTrue(report.rules["inv_x"].disabled_for_inference)
            self.assertTrue(report.rules["inv_y"].disabled_for_inference)
            self.assertTrue(report.rules["sym_bad"].disabled_for_inference)
            self.assertGreaterEqual(len(report.warnings), 3)

            # Explicit relations still work even when rule inference is disabled
            self._write_concept(
                root,
                "n1",
                "---\ntitle: N1\ndescription: N1 desc\nrelations:\n  - rel: cyc_a\n    target: n2\n---\n## 主張\nN1\n",
            )
            self._write_concept(root, "n2", "---\ntitle: N2\ndescription: N2 desc\n---\n## 主張\nN2\n")
            tk = tools.OkfKbToolkit(root)
            res = tk.get_evidence_index().query("n1")
            self.assertEqual(len(res.explicit_relations), 1)
            self.assertEqual(res.inferred_relations, ())
            self.assertTrue(res.rule_warnings)

    def test_5_stubs_and_external_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_concept(
                root,
                "origin",
                """---
title: Origin
description: Origin desc
relations:
  - rel: introduces
    target: concepts/future-concept.md
  - rel: cites
    target: https://example.org/paper
---
## 主張
Origin
""",
            )
            tk = tools.OkfKbToolkit(root)
            res_default = tk.evidence_context("origin", include_stubs=False)
            self.assertEqual(res_default.meta["discovered_ids"], [])
            self.assertEqual(res_default.meta["stub_count"], 1)
            self.assertNotIn("future-concept", res_default.content)
            self.assertNotIn("example.org", res_default.content)

            res_stubs = tk.evidence_context("origin", include_stubs=True)
            self.assertEqual(res_stubs.meta["discovered_ids"], [])  # stubs NEVER in discovered_ids
            self.assertIn("【未作成stub】", res_stubs.content)
            self.assertIn("future-concept", res_stubs.content)
            self.assertNotIn("example.org", res_stubs.content)

    def test_6_fto_relations_dropped_completely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_concept(
                root,
                "safe-node",
                """---
title: Safe Node
description: Safe desc
relations:
  - rel: relates_to
    target: concepts/patent-secret.md
  - rel: relates_to
    target: concepts/other-safe.md
---
## 主張
Safe
""",
            )
            self._write_concept(
                root,
                "patent-secret",
                "---\ntitle: Secret Patent\ndescription: FTO confidential\ntags: [patent, fto]\n---\n## 主張\nSecret\n",
            )
            self._write_concept(
                root,
                "other-safe",
                "---\ntitle: Other Safe\ndescription: Other desc\n---\n## 主張\nOther\n",
            )
            tk = tools.OkfKbToolkit(root, exclude_fto=True)
            res = tk.evidence_context("safe-node", include_stubs=True)
            self.assertNotIn("patent-secret", res.content)
            self.assertNotIn("Secret Patent", res.content)
            self.assertEqual(res.meta["stub_count"], 0)
            self.assertEqual(res.meta["discovered_ids"], ["other-safe"])

    def test_7_toolkit_registration_and_get_concept_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_concept(
                root,
                "mem",
                """---
title: Memory
description: Memory desc
basis: external
verified:
  - by: v1
    at: "2026-11-13"
sources:
  - id: arxiv-1234.5678
    resource: https://arxiv.org/abs/1234.5678
---
## 主張
Memory claim
""",
            )
            tk = tools.OkfKbToolkit(root)
            reg = tools.ToolRegistry()
            tk.register_tools(reg)
            self.assertIn("evidence_context", reg.tool_names())

            gc = tk.get_concept("mem", mode="compact")
            self.assertIn("### 根拠・時刻メタ", gc.content)
            self.assertIn("arxiv-1234.5678", gc.content)
            # Old meta keys intact
            for key in ("concept_id", "found", "mode", "links", "links_total", "links_shown", "links_omitted"):
                self.assertIn(key, gc.meta)
            self.assertIn("provenance", gc.meta)
            self.assertEqual(gc.meta["provenance"]["basis"], "external")

    def test_8_graph_map_integration_and_real_kb_shaped_degrade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Real-KB shaped: no event_at, no relations, no okfkb-relations.yaml
            self._write_concept(
                root,
                "node-a",
                """---
title: Node A
description: Node A desc about memory paging
basis: external
sources:
  - id: s1
    resource: https://example.org/1
    x-okfkb-issued: "2023-10-12"
verified:
  - by: shana/1
    at: "2026-11-13"
---
## 主張
Node A claim
## 関連概念
- [node-b](node-b.md)
""",
            )
            self._write_concept(
                root,
                "node-b",
                "---\ntitle: Node B\ndescription: Node B desc\n---\n## 主張\nNode B claim\n",
            )
            tk = tools.OkfKbToolkit(root)
            res = graph_map.build_graph_map(tk, "memory paging")
            # compact_card unchanged shape (no evidence section)
            self.assertNotIn("根拠・時間軸", res.compact_card)
            self.assertNotIn("根拠メタ", res.compact_card)
            # relation_card, detail_chunks, attachment contain evidence info
            self.assertIn("根拠メタ", res.relation_card)
            self.assertIn("2026-11-13", res.relation_card)
            self.assertIn("不明", res.relation_card)
            joined_chunks = "\n".join(res.thread_chunks)
            self.assertIn("根拠・時間軸・関係詳細", joined_chunks)
            self.assertIn("不明", joined_chunks)
            self.assertIn("## 根拠・時間軸・関係詳細", res.attachment_markdown)
            self.assertIn("s1", res.attachment_markdown)

    def test_9_resident_loader_compatibility(self) -> None:
        # Simulate resident loader: load tools + graph_map WITHOUT evidence_context in module list.
        tmp_pkg = "react_agent_sim_resident"
        for k in [k for k in sys.modules if k == tmp_pkg or k.startswith(tmp_pkg + ".")]:
            del sys.modules[k]
        pkg = types.ModuleType(tmp_pkg)
        pkg.__path__ = [str(PLUGIN_DIR)]  # type: ignore[attr-defined]
        sys.modules[tmp_pkg] = pkg
        try:
            for mod_name, filename in (
                (f"{tmp_pkg}._kb_loader", "_kb_loader.py"),
                (f"{tmp_pkg}.events", "events.py"),
                (f"{tmp_pkg}.tools", "tools.py"),
                (f"{tmp_pkg}.graph_map", "graph_map.py"),
            ):
                spec = importlib.util.spec_from_file_location(mod_name, str(PLUGIN_DIR / filename))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)

            sim_tools = sys.modules[f"{tmp_pkg}.tools"]
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                self._write_concept(root, "sim-c", "---\ntitle: Sim\ndescription: Sim desc\n---\n## 主張\nSim\n")
                tk = sim_tools.OkfKbToolkit(root)
                res = tk.evidence_context("sim-c")
                self.assertTrue(res.meta["found"])
                self.assertIn(f"{tmp_pkg}.evidence_context", sys.modules)
        finally:
            for k in [k for k in sys.modules if k == tmp_pkg or k.startswith(tmp_pkg + ".")]:
                del sys.modules[k]

    def test_10_real_kb_readonly_smoke(self) -> None:
        kb_dir = pathlib.Path.home() / "okf-kb" / "kb-ai-research"
        if not kb_dir.is_dir():
            self.skipTest(f"Real KB not found: {kb_dir}")
        tk = tools.OkfKbToolkit(kb_dir, exclude_fto=True)
        ev_res = tk.evidence_context("agent-memory")
        self.assertTrue(ev_res.meta["found"])
        self.assertIn("external", ev_res.content)
        self.assertIn("2026-11-13", ev_res.content)
        self.assertIn("不明", ev_res.content)

        gm = graph_map.build_graph_map(tk, "エージェント記憶機構と計画機構")
        self.assertTrue(gm.center_nodes)
        self.assertNotIn("根拠・時間軸", gm.compact_card)
        for chunk in gm.thread_chunks:
            self.assertLessEqual(len(chunk), graph_map.THREAD_CHUNK_MAX_CHARS)

    def test_11_reaudit_and_domain_conflict_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_concept(
                root,
                "flagged",
                """---
title: Flagged Concept
description: Needs reaudit and has conflict
x-okfkb-needs-reaudit:
  - parent: concepts/base.md
    reason: correction:spec
    at: "2027-01-01"
flag_domain_conflict: true
---
## 主張
Flagged claim
""",
            )
            self._write_concept(
                root,
                "clean",
                """---
title: Clean Concept
description: Clean
---
## 主張
Clean claim
""",
            )
            tk = tools.OkfKbToolkit(root)
            idx = tk.get_evidence_index()
            flagged = idx.get_provenance("flagged")
            clean = idx.get_provenance("clean")
            self.assertTrue(flagged.needs_reaudit)
            self.assertTrue(flagged.flag_domain_conflict)
            self.assertFalse(clean.needs_reaudit)
            self.assertFalse(clean.flag_domain_conflict)


class TestCognitiveCircuitWiring(unittest.TestCase):
    def _write_concept(self, root: pathlib.Path, cid: str, text: str) -> None:
        path = root / "concepts" / f"{cid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_evidence_search_broker_graph_map_and_agent_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_concept(
                root,
                "alloy-primary",
                """---
title: Alloy Primary Spec
description: Fe-Si-B-Nb-Cu verified soft magnetic alloy spec
basis: external
event_at: "2026-05-01"
verified:
  - by: reviewer
    at: "2026-05-02"
x-okfkb-needs-reaudit:
  - parent: concepts/base.md
    reason: correction:spec
    at: "2027-01-01"
flag_domain_conflict: true
---
## 主張
Verified Bs = 1.2 T.
## 関連概念
- [alloy-draft](alloy-draft.md)
""",
            )
            self._write_concept(
                root,
                "alloy-draft",
                """---
title: Alloy Draft Synthesis
description: Fe-Si-B-Nb-Cu dreaming note
basis: dreaming
event_at: "2026-12-01"
---
## 主張
Draft Bs = 0.8 T.
""",
            )
            self._write_concept(
                root,
                "clean-node",
                """---
title: Clean Node
description: Ordinary clean reference concept
---
## 主張
Clean summary.
""",
            )
            tk = tools.OkfKbToolkit(root)
            ev_idx = tk.get_evidence_index()
            ev_mod = sys.modules["react_agent.evidence_context"]

            # evidence_context formatters surface flags only when set
            ev_flagged = ev_idx.query("alloy-primary")
            self.assertIn("NEEDS_REAUDIT", ev_mod.format_evidence_context_text(ev_flagged, tk.concepts))
            self.assertIn("DOMAIN_CONFLICT", ev_mod.format_evidence_context_text(ev_flagged, tk.concepts))
            self.assertIn("NEEDS_REAUDIT", ev_mod.format_concept_provenance_block(ev_flagged))
            self.assertIn("DOMAIN_CONFLICT", ev_mod.format_graph_evidence_block([ev_flagged], tk.concepts))

            ev_clean = ev_idx.query("clean-node")
            self.assertNotIn("NEEDS_REAUDIT", ev_mod.format_evidence_context_text(ev_clean, tk.concepts))
            self.assertNotIn("DOMAIN_CONFLICT", ev_mod.format_concept_provenance_block(ev_clean))

            # search_kb surfaces badges & meta; evidence_context meta exposes booleans
            sr = tk.search_kb("Fe-Si-B-Nb-Cu")
            self.assertIn("[NEEDS_REAUDIT]", sr.content)
            self.assertIn("[DOMAIN_CONFLICT]", sr.content)
            self.assertIn("alloy-primary", sr.meta["needs_reaudit_ids"])
            self.assertIn("alloy-primary", sr.meta["conflict_ids"])

            ec = tk.evidence_context("alloy-primary")
            self.assertTrue(ec.meta["provenance"]["needs_reaudit"])
            self.assertTrue(ec.meta["provenance"]["flag_domain_conflict"])

            # build_broker_context orders primary verified before dreaming derived
            bundle = tk.build_broker_context(["alloy-draft", "alloy-primary"])
            self.assertEqual(bundle["ordered_ids"], ["alloy-primary", "alloy-draft"])
            self.assertEqual(bundle["needs_reaudit_ids"], ["alloy-primary"])
            self.assertEqual(bundle["domain_conflict_ids"], ["alloy-primary"])
            self.assertIn("## [権威1] 一次証跡・検証済み正本", bundle["formatted"])

            # graph_map surfaces broker_context, evidence_summary, and compact_card warning footer
            gm_flagged = graph_map.build_graph_map(tk, "Fe-Si-B-Nb-Cu")
            self.assertIn("alloy-primary", gm_flagged.evidence_summary["needs_reaudit_ids"])
            self.assertIn("alloy-primary", gm_flagged.evidence_summary["domain_conflict_ids"])
            self.assertEqual(gm_flagged.evidence_summary["authority_ordered_ids"][0], "alloy-primary")
            self.assertIn("NEEDS_REAUDIT=1", gm_flagged.compact_card)
            self.assertIn("DOMAIN_CONFLICT=1", gm_flagged.compact_card)
            self.assertIn("## 権威順・時系列コンテキスト (MemoryBroker)", gm_flagged.attachment_markdown)
            self.assertIn("broker_context", gm_flagged.to_dict())

            # Clean KB gets zero warning footer line on compact_card
            gm_clean = graph_map.build_graph_map(tk, "Ordinary clean reference")
            self.assertNotIn("NEEDS_REAUDIT", gm_clean.compact_card)
            self.assertNotIn("DOMAIN_CONFLICT", gm_clean.compact_card)
            self.assertNotIn("⚠️ 要確認", gm_clean.compact_card)

            # ReactAgent injects MemoryBroker context into synthesis and forwards cognitive fields
            reg = tools.ToolRegistry()
            tk.register_tools(reg)
            fake_llm = ScriptedLLM(
                [
                    json.dumps(
                        {
                            "thought": "Search flagged alloy first",
                            "action": "search_kb",
                            "action_input": {"query": "Fe-Si-B-Nb-Cu", "top_k": 2},
                        },
                        ensure_ascii=False,
                    ),
                    "Synthesis answer referencing (alloy-primary) and (alloy-draft).",
                ]
            )
            ra = agent.ReactAgent(
                fake_llm,
                reg,
                agent.AgentConfig(max_steps=1),
                kb_concept_count=tk.concept_count,
                concepts=tk.concepts,
            )
            result = ra.run("Coフリーの Fe-Si-B-Nb-Cu は？")
            synth_prompt = fake_llm.calls[-1]["messages"][-1]["content"]
            self.assertIn("権威順・時系列順の根拠（MemoryBroker）", synth_prompt)
            self.assertIn("alloy-primary", synth_prompt)
            self.assertTrue(result.wait_switch["should_wait"])
            self.assertIn("deterministic_calc_or_negation", result.wait_switch["reasons"])
            self.assertIn("reaudit_or_conflict", result.wait_switch["reasons"])
            self.assertEqual(result.needs_reaudit_ids, ["alloy-primary"])
            self.assertEqual(result.domain_conflict_ids, ["alloy-primary"])
            self.assertIn("## [権威1] 一次証跡・検証済み正本", result.broker_context)
            final_ev = [ev for ev in result.events if ev.kind == "final_answer"][-1]
            self.assertEqual(final_ev.data["needs_reaudit_ids"], ["alloy-primary"])
            self.assertEqual(final_ev.data["domain_conflict_ids"], ["alloy-primary"])


if __name__ == "__main__":
    unittest.main()
