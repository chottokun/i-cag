"""Opt-in multi-step ReACT agent plugin for i-cag with step-by-step live display."""

from .agent import AgentConfig, AgentRunResult, ReactAgent, parse_react_step
from .events import (
    ConsoleEventRenderer,
    JsonlTraceWriter,
    StepEvent,
    format_event_debug,
    format_event_user,
)
from .llm import LlamaHttpClient, LLMClient, LLMResponse, build_react_step_response_format
from .tools import OkfKbToolkit, ToolRegistry, ToolResult, ToolSpec

__all__ = [
    "AgentConfig",
    "AgentRunResult",
    "ConsoleEventRenderer",
    "JsonlTraceWriter",
    "LLMClient",
    "LLMResponse",
    "LlamaHttpClient",
    "OkfKbToolkit",
    "ReactAgent",
    "StepEvent",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "build_react_step_response_format",
    "format_event_debug",
    "format_event_user",
    "parse_react_step",
]
