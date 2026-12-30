"""Opt-in multi-step ReACT agent plugin for i-cag with step-by-step live display."""

from .agent import AgentConfig, AgentRunResult, ReactAgent, parse_react_step
from .events import (
    ConsoleEventRenderer,
    JsonlTraceWriter,
    StepEvent,
    format_event_debug,
    format_event_user,
)
from .graph_map import (
    COMPACT_CARD_MAX_CHARS,
    GraphMapConfig,
    GraphMapEdge,
    GraphMapNode,
    GraphMapResult,
    MergedEdge,
    build_graph_map,
    build_mermaid_diagram,
    deduplicate_and_prioritize_edges,
    format_compact_card,
    format_detail_chunks,
    format_full_markdown_with_mermaid,
    format_graph_map_markdown,
    split_card_messages,
)
from .llm import LlamaHttpClient, LLMClient, LLMResponse, build_react_step_response_format
from .tools import OkfKbToolkit, ToolRegistry, ToolResult, ToolSpec

__all__ = [
    "COMPACT_CARD_MAX_CHARS",
    "AgentConfig",
    "AgentRunResult",
    "ConsoleEventRenderer",
    "GraphMapConfig",
    "GraphMapEdge",
    "GraphMapNode",
    "GraphMapResult",
    "JsonlTraceWriter",
    "LLMClient",
    "LLMResponse",
    "LlamaHttpClient",
    "MergedEdge",
    "OkfKbToolkit",
    "ReactAgent",
    "StepEvent",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "build_graph_map",
    "build_mermaid_diagram",
    "build_react_step_response_format",
    "deduplicate_and_prioritize_edges",
    "format_compact_card",
    "format_detail_chunks",
    "format_event_debug",
    "format_event_user",
    "format_full_markdown_with_mermaid",
    "format_graph_map_markdown",
    "parse_react_step",
    "split_card_messages",
]
