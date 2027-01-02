#!/usr/bin/env python3
"""Standalone CLI for running the opt-in multi-step ReACT agent with live step display."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import types
from pathlib import Path


def _bootstrap_package() -> None:
    """Allow direct execution (`python3 plugins/react-agent/cli.py`) without sys.path mutation."""
    if __package__:
        return
    pkg_dir = Path(__file__).resolve().parent
    pkg_name = "react_agent"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg
    for mod_name, filename in (
        (f"{pkg_name}._kb_loader", "_kb_loader.py"),
        (f"{pkg_name}.events", "events.py"),
        (f"{pkg_name}.tools", "tools.py"),
        (f"{pkg_name}.graph_map", "graph_map.py"),
        (f"{pkg_name}.llm", "llm.py"),
        (f"{pkg_name}.agent", "agent.py"),
    ):
        if mod_name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(mod_name, str(pkg_dir / filename))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load {mod_name} from {pkg_dir / filename}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)


def _import_components() -> tuple[type, type, type, type, type, type, type]:
    if __package__:
        from .agent import AgentConfig, ReactAgent
        from .events import ConsoleEventRenderer, JsonlTraceWriter
        from .llm import LlamaHttpClient
        from .tools import OkfKbToolkit, ToolRegistry
    else:
        _bootstrap_package()
        agent_mod = sys.modules["react_agent.agent"]
        events_mod = sys.modules["react_agent.events"]
        llm_mod = sys.modules["react_agent.llm"]
        tools_mod = sys.modules["react_agent.tools"]
        AgentConfig = agent_mod.AgentConfig
        ReactAgent = agent_mod.ReactAgent
        ConsoleEventRenderer = events_mod.ConsoleEventRenderer
        JsonlTraceWriter = events_mod.JsonlTraceWriter
        LlamaHttpClient = llm_mod.LlamaHttpClient
        OkfKbToolkit = tools_mod.OkfKbToolkit
        ToolRegistry = tools_mod.ToolRegistry
    return AgentConfig, ReactAgent, ConsoleEventRenderer, JsonlTraceWriter, LlamaHttpClient, OkfKbToolkit, ToolRegistry


def _import_graph_map() -> tuple[type, type, object, object, object, float, float]:
    if __package__:
        from .graph_map import (
            DEFAULT_MIN_SEED_COVERAGE,
            DEFAULT_MIN_SEED_SCORE,
            GraphMapConfig,
            build_graph_map,
            build_multi_kb_graph_map,
            parse_kb_roots,
        )
        from .tools import OkfKbToolkit
    else:
        _bootstrap_package()
        gm_mod = sys.modules["react_agent.graph_map"]
        tools_mod = sys.modules["react_agent.tools"]
        GraphMapConfig = gm_mod.GraphMapConfig
        build_graph_map = gm_mod.build_graph_map
        build_multi_kb_graph_map = gm_mod.build_multi_kb_graph_map
        parse_kb_roots = gm_mod.parse_kb_roots
        DEFAULT_MIN_SEED_SCORE = gm_mod.DEFAULT_MIN_SEED_SCORE
        DEFAULT_MIN_SEED_COVERAGE = gm_mod.DEFAULT_MIN_SEED_COVERAGE
        OkfKbToolkit = tools_mod.OkfKbToolkit
    return (
        OkfKbToolkit,
        GraphMapConfig,
        build_graph_map,
        build_multi_kb_graph_map,
        parse_kb_roots,
        DEFAULT_MIN_SEED_SCORE,
        DEFAULT_MIN_SEED_COVERAGE,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run opt-in multi-step ReACT agent over an OKF-KB with step-by-step display.",
    )
    parser.add_argument("question_pos", nargs="?", help="Question to investigate")
    parser.add_argument("--question", "-q", help="Question to investigate (alternative to positional)")
    parser.add_argument("--kb-root", default=os.environ.get("REACT_KB_ROOT", ""), help="Path to OKF-KB root directory")
    parser.add_argument("--max-steps", type=int, default=4, help="Maximum ReACT reasoning steps (default: 4)")
    parser.add_argument("--min-steps", type=int, default=0, help="Minimum steps before accepting action='final' (default: 0)")
    parser.add_argument(
        "--require-relation-check",
        action="store_true",
        help="Require at least one follow_links / expand_links / get_concept(full) call before accepting action='final'",
    )
    parser.add_argument(
        "--llama-url",
        default=os.environ.get("REACT_LLAMA_URL", "http://127.0.0.1:8086"),
        help="llama-server base URL (default: REACT_LLAMA_URL or http://127.0.0.1:8086)",
    )
    parser.add_argument(
        "--slot",
        type=int,
        default=int(os.environ.get("REACT_LLAMA_SLOT", "1")),
        help="llama-server slot index (default: 1 to protect chat_slot=0)",
    )
    parser.add_argument("--thinking", action="store_true", help="Enable model thinking mode (enable_thinking=true)")
    parser.add_argument("--debug", action="store_true", help="Print per-step timing, tokens, raw JSON, and observations")
    parser.add_argument("--trace-out", default="", help="Optional path to append JSONL StepEvent trace")
    parser.add_argument("--persona-file", default="", help="Optional persona prompt text file")
    parser.add_argument("--include-fto", action="store_true", help="Include FTO/patent concepts (excluded by default)")
    parser.add_argument(
        "--map",
        action="store_true",
        help="Run deterministic graph map mode (BM25 seed + 1-2 hop expansion, no LLM required)",
    )
    parser.add_argument("--map-seeds", type=int, default=3, help="Number of seed concepts for --map (default: 3)")
    parser.add_argument("--map-hops", type=int, default=2, help="Expansion hops (1-2) for --map (default: 2)")
    parser.add_argument("--map-max-nodes", type=int, default=40, help="Maximum total nodes in --map output (default: 40)")
    parser.add_argument("--map-max-edges", type=int, default=60, help="Maximum edges in --map output (default: 60)")
    parser.add_argument(
        "--map-min-score",
        type=float,
        default=None,
        help="Minimum top BM25 score for --map low-similarity gate (default: 6.0 for multi-KB, 0.0 for single-KB)",
    )
    parser.add_argument(
        "--map-min-coverage",
        type=float,
        default=None,
        help="Minimum query-token coverage (0-1) for --map low-similarity gate (default: 0.30 for multi-KB, 0.0 for single-KB)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=float(os.environ.get("REACT_REQUEST_TIMEOUT_SEC", "300")),
        help="Per-request HTTP timeout seconds (default: REACT_REQUEST_TIMEOUT_SEC or 300)",
    )
    parser.add_argument("--timeout", type=float, default=600.0, help="Total run timeout seconds (default: 600)")
    parser.add_argument("--step-max-tokens", type=int, default=None, help="Override max_tokens per reasoning step")
    parser.add_argument("--no-cache-prompt", action="store_true", help="Disable llama-server prompt KV caching on the agent slot")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    question = (args.question or args.question_pos or "").strip()
    if not question:
        parser.error("question is required (positional or --question)")
    if not args.kb_root:
        parser.error("--kb-root (or REACT_KB_ROOT) is required")

    if args.map:
        import json

        (
            OkfKbToolkit,
            GraphMapConfig,
            build_graph_map,
            build_multi_kb_graph_map,
            parse_kb_roots,
            default_min_score,
            default_min_coverage,
        ) = _import_graph_map()
        kb_roots = parse_kb_roots(args.kb_root)
        is_multi = len(kb_roots) > 1
        min_score = args.map_min_score if args.map_min_score is not None else (default_min_score if is_multi else 0.0)
        min_cov = args.map_min_coverage if args.map_min_coverage is not None else (default_min_coverage if is_multi else 0.0)
        gm_cfg = GraphMapConfig(
            seed_top_k=args.map_seeds,
            hops=args.map_hops,
            max_nodes=args.map_max_nodes,
            max_edges=args.map_max_edges,
            min_seed_score=min_score,
            min_seed_coverage=min_cov,
        )
        if is_multi:
            toolkits = [OkfKbToolkit(root, exclude_fto=not args.include_fto) for root in kb_roots]
            result = build_multi_kb_graph_map(toolkits, question, gm_cfg)
        else:
            toolkit = OkfKbToolkit(kb_roots[0], exclude_fto=not args.include_fto)
            result = build_graph_map(toolkit, question, gm_cfg)
        print(result.markdown)
        kb_label = f"kb={result.kb_name} / " if result.kb_name else ""
        print(
            f"\n⏱ 完了 (deterministic graph_map / {kb_label}"
            f"nodes={len(result.citations)}/{result.total_nodes_found} / "
            f"edges={len(result.edges)}/{result.total_edges_found} / "
            f"{result.elapsed_ms:.2f}ms)"
        )
        if args.trace_out:
            trace_path = Path(args.trace_out).expanduser()
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
        return 0

    AgentConfig, ReactAgent, ConsoleEventRenderer, JsonlTraceWriter, LlamaHttpClient, OkfKbToolkit, ToolRegistry = _import_components()

    persona_text = ""
    if args.persona_file:
        persona_text = Path(args.persona_file).expanduser().read_text(encoding="utf-8").strip()

    toolkit = OkfKbToolkit(args.kb_root, exclude_fto=not args.include_fto)
    registry = ToolRegistry()
    toolkit.register_tools(registry)

    llm = LlamaHttpClient(
        base_url=args.llama_url,
        slot=args.slot,
        enable_thinking=args.thinking,
        timeout_sec=args.request_timeout,
        cache_prompt=(False if args.no_cache_prompt else None),
    )
    cfg_kwargs: dict[str, object] = {
        "max_steps": args.max_steps,
        "min_steps": args.min_steps,
        "require_relation_check": args.require_relation_check,
        "total_timeout_sec": args.timeout,
        "persona_text": persona_text,
    }
    if args.step_max_tokens is not None:
        cfg_kwargs["step_max_tokens"] = args.step_max_tokens
        cfg_kwargs["thinking_step_max_tokens"] = args.step_max_tokens
    agent = ReactAgent(
        llm,
        registry,
        AgentConfig(**cfg_kwargs),
        kb_concept_count=toolkit.concept_count,
        concepts=toolkit.concepts,
    )
    renderer = ConsoleEventRenderer(debug=args.debug)

    if args.trace_out:
        with JsonlTraceWriter(args.trace_out) as writer:

            def _emit(event: object) -> None:
                renderer(event)
                writer(event)

            agent.run(question, on_event=_emit)
    else:
        agent.run(question, on_event=renderer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
