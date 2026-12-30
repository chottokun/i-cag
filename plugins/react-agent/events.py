"""Structured step events, user/debug formatters, and live renderers for ReACT runs."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

EventKind = Literal[
    "run_start",
    "step_start",
    "thought_action",
    "observation",
    "guard",
    "final_answer",
]


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class StepEvent:
    """Single lifecycle or reasoning event emitted during a ReACT run."""

    kind: EventKind
    step: int
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "step": self.step,
            "timestamp": self.timestamp,
            "data": self.data,
        }


def _format_args(action_input: Any) -> str:
    if not isinstance(action_input, dict) or not action_input:
        return ""
    parts: list[str] = []
    for k, v in action_input.items():
        parts.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
    return ", ".join(parts)


def _preview_single_line(text: str, max_chars: int = 300) -> str:
    escaped = text.replace("\r", "\\r").replace("\n", "\\n")
    if len(escaped) > max_chars:
        return escaped[:max_chars] + "…"
    return escaped


def format_event_user(event: StepEvent) -> str:
    """Format a StepEvent into a concise, readable Japanese display line/block."""
    d = event.data
    if event.kind == "run_start":
        max_steps = d.get("max_steps", 0)
        kb_count = d.get("kb_concept_count", 0)
        return f"🔎 調査開始（最大 {max_steps} ステップ / 対象 KB: {kb_count} 概念）"

    if event.kind == "step_start":
        return ""

    if event.kind == "thought_action":
        max_steps = d.get("max_steps", 0)
        thought = str(d.get("thought") or "").strip() or "（思考なし）"
        action = str(d.get("action") or "")
        args_str = _format_args(d.get("action_input"))
        header = f"\n[Step {event.step}/{max_steps}] 思考: {thought}"
        if action == "final":
            return f"{header}\n  ▶ 完了: 最終回答を生成"
        return f"{header}\n  ▶ 実行: {action}({args_str})"

    if event.kind == "observation":
        summary = str(d.get("summary") or "").strip()
        return f"  ◀ 結果: {summary}"

    if event.kind == "guard":
        reason = str(d.get("reason") or "guard")
        detail = str(d.get("detail") or "").strip()
        return f"  ⚠ ガード({reason}): {detail}"

    if event.kind == "final_answer":
        answer = str(d.get("answer") or "").strip()
        citations = d.get("citations") or []
        cite_str = ", ".join(str(c) for c in citations) if citations else "なし"
        total_steps = d.get("total_steps", event.step)
        total_ms = float(d.get("total_ms", 0.0))
        stop_reason = str(d.get("stop_reason") or "completed")
        return (
            f"\n📝 回答:\n{answer}\n\n📚 参照概念: {cite_str}\n⏱ 完了 ({total_steps} steps / {total_ms / 1000.0:.2f}s / stop={stop_reason})"
        )

    return f"[{event.kind}] {json.dumps(d, ensure_ascii=False)}"


def format_event_debug(event: StepEvent) -> str:
    """Format a StepEvent with user-facing text plus indented debug diagnostics."""
    base = format_event_user(event)
    d = event.data
    extra: list[str] = []

    if event.kind == "run_start":
        tools = d.get("tool_names") or []
        extra.append(f"    [debug] tools={tools} question={_preview_single_line(str(d.get('question', '')), 200)}")

    elif event.kind == "thought_action":
        elapsed_ms = float(d.get("elapsed_ms", 0.0))
        prompt_n = d.get("prompt_n", 0)
        predicted_n = d.get("predicted_n", 0)
        parse_mode = d.get("parse_mode", "unknown")
        finish_reason = str(d.get("finish_reason") or "")
        finish_part = f" finish={finish_reason}" if finish_reason else ""
        extra.append(
            f"    [debug] elapsed={elapsed_ms:.1f}ms prompt_n={prompt_n} predicted_n={predicted_n} parse={parse_mode}{finish_part}"
        )
        reasoning = str(d.get("reasoning_content") or "")
        if reasoning:
            extra.append(f"    [debug] reasoning={_preview_single_line(reasoning, 300)}")
        raw_out = str(d.get("raw_output") or "")
        if raw_out:
            extra.append(f"    [debug] raw={_preview_single_line(raw_out, 300)}")

    elif event.kind == "observation":
        elapsed_ms = float(d.get("elapsed_ms", 0.0))
        content = str(d.get("content") or "")
        chars = d.get("chars", len(content))
        truncated = bool(d.get("truncated", False))
        meta = d.get("meta") or {}
        extra.append(
            f"    [debug] elapsed={elapsed_ms:.1f}ms chars={chars} truncated={truncated} meta={json.dumps(meta, ensure_ascii=False)}"
        )
        if content:
            indented = "\n".join(f"      | {line}" for line in content.splitlines())
            extra.append(indented)

    elif event.kind == "guard":
        extra.append(f"    [debug] {json.dumps(d, ensure_ascii=False)}")

    elif event.kind == "final_answer":
        visited = d.get("visited_concepts") or []
        total_ms = float(d.get("total_ms", 0.0))
        extra.append(f"    [debug] visited={visited} total_ms={total_ms:.1f}")

    if not extra:
        return base
    if not base:
        return "\n".join(extra)
    return base + "\n" + "\n".join(extra)


class ConsoleEventRenderer:
    """Callable renderer that prints each StepEvent immediately with flush=True."""

    def __init__(self, *, debug: bool = False, stream: TextIO | None = None) -> None:
        self.debug = debug
        self.stream = stream if stream is not None else sys.stdout

    def __call__(self, event: StepEvent) -> None:
        text = format_event_debug(event) if self.debug else format_event_user(event)
        if not text:
            return
        self.stream.write(text + "\n")
        self.stream.flush()


class JsonlTraceWriter:
    """Context-managed callable that appends each StepEvent as a JSONL record."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).expanduser()
        self._fp: TextIO | None = None

    def __enter__(self) -> JsonlTraceWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __call__(self, event: StepEvent) -> None:
        if self._fp is None:
            raise RuntimeError("JsonlTraceWriter is not open; use it as a context manager.")
        self._fp.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        self._fp.flush()
