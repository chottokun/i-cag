"""Core multi-step ReACT agent with immediate per-step event emission and safety guards."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from ._kb_loader import load_cognitive_circuit_modules, load_knowledge_shelf_modules
from .events import StepEvent
from .llm import LLMClient, LLMResponse, build_react_step_response_format
from .tools import ToolRegistry, ToolResult

DEFAULT_AGENT_SYSTEM_INSTRUCTIONS = """あなたは知識ベース（OKF-KB）を広く見渡して関連概念を地図のように整理するサーベイ型リサーチエージェントです。
必ず利用可能なツールで根拠を集めてから回答してください。知識ベースに記載のないことは推測や補完をせず、確認できなかった旨を正直に伝えてください。

毎ステップ、必ず次の JSON オブジェクト1つだけを出力してください（前後に説明文やコードフェンスを付けないこと）:
{
  "thought": "次にその行動を選ぶ理由（簡潔な日本語1〜2文）",
  "action": "ツール名 または final",
  "action_input": { ... },
  "final_answer": "action が final のときだけ構造化サーベイ回答（中心概念・周辺概念・関係マップ・参照概念）"
}

ルール:
- すでに実行した同じツール・同じ引数の呼び出しは繰り返さないこと。
- 既定では `get_concept(mode="compact")` と `follow_links` / `expand_links` を優先し、関連概念を広く・軽量に収集すること。本文詳細が本当に必要な場合のみ `get_concept(mode="full")` を明示すること。
- 時間軸・出典・明示関係／推論関係の区別を確認したい場合は `evidence_context` を使うこと。
- 出力上限や省略表示が出た場合は、同じ全文を再取得せず、`edge_types` / `limit` / `top_k` を絞って不足箇所だけ補うこと。
- 回答は日本語で以下のサーベイ（見取り図）形式にまとめ、参照した concept ID を括弧付き（例: `(kv-cache)`）で明記すること:
  ## 中心概念
  質問の核となる概念と役割（簡潔に整理）
  ## 周辺・関連概念
  リンクや検索で見つかった関連概念を幅広く列挙し、位置づけを1行で説明
  ## 関係・構造マップ
  概念同士の関係・連携・役割分担（例: `A -[related]-> B: ...`）
  ## 参照概念
  引用した concept ID の一覧
"""

SYNTHESIS_SYSTEM_INSTRUCTIONS = """あなたは調査結果を構造化された見取り図（サーベイマップ）としてまとめるアシスタントです。
これまでに収集した観測結果のみを根拠として、ユーザーの質問に対する関連情報を広く・整理して日本語で出力してください。
必須セクション構成:
## 中心概念
- 質問の核となる概念と、観測結果に基づく役割・要点を簡潔に示す（`(concept-id)` 付き）。
## 周辺・関連概念
- リンク展開や検索で確認できた周辺・関連概念を幅広く並べ、それぞれの位置づけを1行で示す（`(concept-id)` 付き）。
## 関係・構造マップ
- 観測結果で確認できた概念同士のつながり・連携・対比・役割分担を箇条書きで整理する（例: `a -[related]-> b: ...`）。
## 参照概念
- 回答内で言及した concept ID をすべて列挙する。

制約:
- 観測結果に記載のない内容や未確認の因果は推測せず「所蔵資料では確認できませんでした」と明記してください。
- 冗長な長文の解説よりも、関連情報を見渡しやすいマップ構成を優先してください。"""

PARSE_RETRY_PROMPT = (
    "直前の出力は有効な JSON ではありませんでした。"
    '必ず {"thought": "...", "action": "...", "action_input": {...}, "final_answer": "..."} '
    "の JSON オブジェクト1つだけを出力してください。"
)


@dataclass
class AgentConfig:
    """Tuning and safety limits for ReactAgent."""

    max_steps: int = 4
    min_steps: int = 0
    require_relation_check: bool = False
    max_observation_chars: int = 1400
    max_scratchpad_chars: int = 4000
    keep_recent_observations: int = 2
    compress_old_steps: bool = True
    step_max_tokens: int = 512
    final_max_tokens: int = 1024
    thinking_step_max_tokens: int = 2048
    thinking_final_max_tokens: int = 2048
    temperature: float = 0.0
    max_parse_retries: int = 1
    total_timeout_sec: float = 600.0
    persona_text: str = ""


@dataclass
class AgentRunResult:
    """Aggregated outcome returned by ReactAgent.run()."""

    question: str
    answer: str
    citations: list[str]
    visited_concepts: list[str]
    stop_reason: str
    total_steps: int
    total_ms: float
    events: list[StepEvent] = field(default_factory=list)
    wait_switch: dict[str, Any] = field(default_factory=dict)
    broker_context: str = ""
    broker_conflicts: list[dict[str, Any]] = field(default_factory=list)
    needs_reaudit_ids: list[str] = field(default_factory=list)
    domain_conflict_ids: list[str] = field(default_factory=list)


def _strip_code_fence(text: str) -> str:
    """Strip leading/trailing markdown code fences, including unclosed truncated fences."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _escape_raw_control_chars_in_strings(text: str) -> str:
    """Escape unescaped newline/carriage-return/tab characters inside JSON string literals."""
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if in_str:
            if ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_str = True
    return "".join(out)


def _repair_json_text(text: str) -> str:
    """Apply lightweight deterministic repairs (smart quotes, control chars, trailing commas)."""
    repaired = text.replace("\u201c", '"').replace("\u201d", '"')
    repaired = _escape_raw_control_chars_in_strings(repaired)
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    return repaired


def _balance_truncated_json(text: str) -> str | None:
    """Close an unclosed string literal and open braces/brackets for truncated JSON objects."""
    start = text.find("{")
    if start == -1:
        return None
    fragment = _repair_json_text(text[start:])
    in_str = False
    escaped = False
    stack: list[str] = []
    for ch in fragment:
        if escaped:
            escaped = False
            continue
        if in_str:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()
    if not in_str and not stack:
        return None
    closing = ('"' if in_str else "") + "".join(reversed(stack))
    return fragment + closing


def _salvage_truncated_fields(text: str) -> dict[str, Any] | None:
    """Last-resort regex salvage when a JSON step response is truncated mid-field."""
    action_match = re.search(r'"action"\s*:\s*"([^"]+)"', text)
    if not action_match:
        return None
    action = action_match.group(1).strip()
    if not action:
        return None
    thought_match = re.search(r'"thought"\s*:\s*"((?:\\.|[^"\\])*)"?', text)
    thought = thought_match.group(1) if thought_match else ""
    final_match = re.search(r'"final_answer"\s*:\s*"((?:\\.|[^"\\])*)"?', text)
    final_answer = final_match.group(1) if final_match else ""
    action_input: dict[str, Any] = {}
    input_idx = text.find('"action_input"')
    if input_idx != -1:
        brace_idx = text.find("{", input_idx)
        if brace_idx != -1:
            candidate_in = _balance_truncated_json(text[brace_idx:]) or text[brace_idx:]
            try:
                parsed_in, _ = json.JSONDecoder().raw_decode(_repair_json_text(candidate_in))
                if isinstance(parsed_in, dict):
                    action_input = parsed_in
            except json.JSONDecodeError:
                pass
    result: dict[str, Any] = {"thought": thought, "action": action, "action_input": action_input}
    if final_answer:
        result["final_answer"] = final_answer
    return result


def parse_react_step(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse one ReACT step JSON object with fence-stripping, raw_decode, repair, and truncation recovery.

    Returns ``(parsed_dict_or_none, parse_mode)`` where ``parse_mode`` is one of
    ``"json_direct"``, ``"json_extracted"``, ``"json_repaired"``, or ``"parse_failed"``.
    """
    stripped = (raw_text or "").strip()
    if not stripped:
        return None, "parse_failed"

    candidate = _strip_code_fence(stripped)
    try:
        direct = json.loads(candidate)
        if isinstance(direct, dict) and "action" in direct:
            return direct, "json_direct"
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = candidate.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(candidate, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict) and "action" in obj:
            return obj, "json_extracted"
        pos = end

    # Lightweight deterministic repair (trailing commas, raw control chars, smart quotes)
    repaired = _repair_json_text(candidate)
    try:
        rep_obj = json.loads(repaired)
        if isinstance(rep_obj, dict) and "action" in rep_obj:
            return rep_obj, "json_repaired"
    except json.JSONDecodeError:
        pass

    pos = 0
    while True:
        idx = repaired.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(repaired, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict) and "action" in obj:
            return obj, "json_repaired"
        pos = end

    # Truncation recovery: close unclosed quote/braces/brackets or salvage fields
    balanced = _balance_truncated_json(candidate)
    if balanced is not None:
        try:
            bal_obj = json.loads(balanced)
            if isinstance(bal_obj, dict) and "action" in bal_obj:
                return bal_obj, "json_repaired"
        except json.JSONDecodeError:
            pass

    if '"action"' in candidate:
        salvaged = _salvage_truncated_fields(candidate)
        if salvaged is not None:
            return salvaged, "json_repaired"

    return None, "parse_failed"


def _canonical_call_key(action: str, action_input: dict[str, Any]) -> tuple[str, str]:
    return (action, json.dumps(action_input, sort_keys=True, ensure_ascii=False))


def _record_visited(visited: list[str], meta: dict[str, Any]) -> None:
    single = meta.get("concept_id")
    if isinstance(single, str) and single and meta.get("found") is True and single not in visited:
        visited.append(single)
    for list_key in ("concept_ids", "discovered_ids"):
        raw_ids = meta.get(list_key)
        if isinstance(raw_ids, list):
            for cid in raw_ids:
                if isinstance(cid, str) and cid and cid not in visited:
                    visited.append(cid)


def _format_scratchpad_entries(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "（まだ調査は行っていません）"
    blocks: list[str] = []
    for e in entries:
        step_no = e["step"]
        thought = e.get("thought", "")
        action = e.get("action", "")
        args_json = json.dumps(e.get("action_input", {}), ensure_ascii=False)
        obs = e.get("observation", "")
        blocks.append(f"[Step {step_no}]\n思考: {thought}\n行動: {action}({args_json})\n観測:\n{obs}")
    return "\n\n".join(blocks)


def _compact_scratchpad(
    entries: list[dict[str, Any]],
    max_chars: int,
    *,
    keep_recent: int = 2,
) -> tuple[str, bool]:
    """Compress older observations into 1-line summaries, keeping recent steps verbatim when possible."""
    if not entries:
        return _format_scratchpad_entries(entries), False

    working = [dict(e) for e in entries]
    trimmed = False

    # Always compress entries older than the most recent ``keep_recent`` steps.
    cutoff = max(0, len(working) - max(1, keep_recent))
    for idx in range(cutoff):
        summary = str(working[idx].get("summary") or "（省略）")
        compacted_obs = f"（過去ステップのため要約）{summary}"
        if working[idx].get("observation") != compacted_obs:
            working[idx]["observation"] = compacted_obs
            trimmed = True

    rendered = _format_scratchpad_entries(working)
    if len(rendered) <= max_chars or len(working) <= 1:
        return rendered, trimmed

    # If still over budget, compress remaining older entries except the very latest.
    for idx in range(cutoff, len(working) - 1):
        summary = str(working[idx].get("summary") or "（省略）")
        compacted_obs = f"（過去ステップのため要約）{summary}"
        if working[idx].get("observation") != compacted_obs:
            working[idx]["observation"] = compacted_obs
            trimmed = True
        rendered = _format_scratchpad_entries(working)
        if len(rendered) <= max_chars:
            return rendered, trimmed

    return rendered[-max_chars:], True


def _conversation_char_count(messages: list[dict[str, Any]]) -> int:
    # Exclude static system prompt + initial question when measuring scratchpad budget.
    return sum(len(str(m.get("content") or "")) for m in messages[2:])


class ReactAgent:
    """Multi-step ReACT orchestrator that yields StepEvents immediately per reasoning/tool step."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        config: AgentConfig | None = None,
        *,
        kb_concept_count: int = 0,
        concepts: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.config = config or AgentConfig()
        self.kb_concept_count = kb_concept_count
        self._concepts = concepts
        _okf, search_mod, _select = load_knowledge_shelf_modules()
        self._extract_concept_ids = search_mod.extract_concept_ids
        self._wait_switch, self._broker, self._failures = load_cognitive_circuit_modules()

    def _evaluate_cognitive_state(
        self,
        question: str,
        visited_concepts: list[str],
        extra_items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        broker_context = ""
        broker_conflicts: list[dict[str, Any]] = []
        needs_reaudit_ids: set[str] = set()
        domain_conflict_ids: set[str] = set()
        retrieved_items: list[dict[str, Any]] = list(extra_items)

        for entry in extra_items:
            cid = str(entry.get("concept_id") or "").strip()
            if cid and bool(entry.get("needs_reaudit")):
                needs_reaudit_ids.add(cid)
            if cid and bool(entry.get("flag_domain_conflict")):
                domain_conflict_ids.add(cid)

        if self._concepts and visited_concepts:
            mem_items = self._broker.memory_items_from_okf_concepts(self._concepts, visited_concepts)
            ordered = self._broker.order_for_presentation(mem_items)
            broker_context = self._broker.format_broker_context(ordered)
            broker_conflicts = [c for c in self._broker.detect_subject_conflicts(ordered) if c["kind"] == "conflict"]
            for it in ordered:
                if it.needs_reaudit:
                    needs_reaudit_ids.add(it.item_id)
                if it.flag_domain_conflict:
                    domain_conflict_ids.add(it.item_id)
                retrieved_items.append(
                    {
                        "concept_id": it.item_id,
                        "subject": it.subject,
                        "value": it.value,
                        "needs_reaudit": it.needs_reaudit,
                        "flag_domain_conflict": it.flag_domain_conflict,
                        "source_layer": it.source_layer,
                    }
                )

        ws_res = self._wait_switch.evaluate_wait_switch(
            self._wait_switch.WaitSwitchInput(
                query=question,
                retrieved_items=retrieved_items,
            )
        )
        return {
            "wait_switch": {
                "should_wait": ws_res.should_wait,
                "mode": ws_res.mode,
                "reasons": list(ws_res.reasons),
            },
            "broker_context": broker_context,
            "broker_conflicts": broker_conflicts,
            "needs_reaudit_ids": sorted(needs_reaudit_ids),
            "domain_conflict_ids": sorted(domain_conflict_ids),
        }

    def _effective_step_max_tokens(self) -> int:
        if getattr(self.llm, "enable_thinking", False):
            return max(self.config.step_max_tokens, self.config.thinking_step_max_tokens)
        return self.config.step_max_tokens

    def _effective_final_max_tokens(self) -> int:
        if getattr(self.llm, "enable_thinking", False):
            return max(self.config.final_max_tokens, self.config.thinking_final_max_tokens)
        return self.config.final_max_tokens

    def _build_system_prompt(self) -> str:
        parts: list[str] = []
        if self.config.persona_text.strip():
            parts.append(self.config.persona_text.strip())
        parts.append(DEFAULT_AGENT_SYSTEM_INSTRUCTIONS.strip())
        tool_desc = self.registry.describe_for_prompt().strip()
        if tool_desc:
            parts.append(f"### 利用可能なツール\n{tool_desc}")
        return "\n\n".join(parts)

    def _extract_citations(self, answer: str, visited_concepts: list[str]) -> list[str]:
        cited: list[str] = []
        seen: set[str] = set()
        for cid in self._extract_concept_ids(answer):
            if cid not in seen:
                seen.add(cid)
                cited.append(cid)
        for cid in visited_concepts:
            if cid in answer and cid not in seen:
                seen.add(cid)
                cited.append(cid)
        if not cited:
            for cid in visited_concepts:
                if cid not in seen:
                    seen.add(cid)
                    cited.append(cid)
        return cited

    def _synthesize_final_answer(
        self,
        question: str,
        scratchpad: list[dict[str, Any]],
        stop_reason: str,
        conversation: list[dict[str, Any]] | None = None,
        *,
        broker_context: str = "",
    ) -> str:
        final_max_tokens = self._effective_final_max_tokens()
        broker_block = f"### 権威順・時系列順の根拠（MemoryBroker）\n{broker_context.strip()}\n\n" if broker_context.strip() else ""
        if conversation and len(conversation) >= 2:
            # Append onto the existing prefix so slot-1 KV cache is reused for synthesis.
            synth_messages = [
                *conversation,
                {
                    "role": "user",
                    "content": (
                        f"調査は打ち切り（理由: {stop_reason}）になりました。\n"
                        f"{broker_block}"
                        f"{SYNTHESIS_SYSTEM_INSTRUCTIONS}\n\n"
                        "JSON 形式ではなく、通常の日本語テキストで最終回答のみを出力してください。"
                    ),
                },
            ]
        else:
            sys_parts: list[str] = []
            if self.config.persona_text.strip():
                sys_parts.append(self.config.persona_text.strip())
            sys_parts.append(SYNTHESIS_SYSTEM_INSTRUCTIONS)
            compact_text, _ = _compact_scratchpad(
                scratchpad,
                self.config.max_scratchpad_chars,
                keep_recent=self.config.keep_recent_observations,
            )
            user_msg = (
                f"質問: {question}\n"
                f"打ち切り理由: {stop_reason}\n\n"
                f"{broker_block}"
                f"### これまでに収集した観測結果\n{compact_text}\n\n"
                "上記の観測結果のみを根拠に、質問への最終回答を日本語でまとめてください。"
            )
            synth_messages = [
                {"role": "system", "content": "\n\n".join(sys_parts)},
                {"role": "user", "content": user_msg},
            ]

        resp = self.llm.complete(
            synth_messages,
            max_tokens=final_max_tokens,
            temperature=self.config.temperature,
            response_format=None,
        )
        answer = resp.content.strip()
        if not answer and resp.reasoning_content.strip():
            # Last-resort extraction if thinking exhausted tokens before emitting content.
            parsed, _mode = parse_react_step(resp.reasoning_content)
            if parsed is not None and str(parsed.get("final_answer") or "").strip():
                answer = str(parsed["final_answer"]).strip()
        if not answer:
            return "所蔵資料から十分な根拠を確認できませんでした。"
        return answer

    def _call_step_with_retry(
        self,
        step: int,
        messages: list[dict[str, Any]],
        response_format: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str, LLMResponse, list[StepEvent]]:
        guards: list[StepEvent] = []
        attempt_messages = list(messages)
        last_resp = LLMResponse(content="", elapsed_ms=0.0)
        step_max_tokens = self._effective_step_max_tokens()

        for attempt in range(self.config.max_parse_retries + 1):
            last_resp = self.llm.complete(
                attempt_messages,
                max_tokens=step_max_tokens,
                temperature=self.config.temperature,
                response_format=response_format,
            )
            parsed, parse_mode = parse_react_step(last_resp.content)
            if parsed is not None:
                mode_label = "retry" if attempt > 0 else parse_mode
                return parsed, mode_label, last_resp, guards

            if last_resp.reasoning_content.strip():
                r_parsed, _r_mode = parse_react_step(last_resp.reasoning_content)
                if r_parsed is not None:
                    return r_parsed, "reasoning_fallback", last_resp, guards

            if last_resp.finish_reason == "length" and not last_resp.content.strip() and last_resp.reasoning_content.strip():
                guards.append(
                    StepEvent(
                        kind="guard",
                        step=step,
                        data={
                            "reason": "thinking_truncated",
                            "detail": (
                                f"thinking が max_tokens={step_max_tokens} を消費し切って content が空になりました"
                                "（--step-max-tokens の引き上げまたは --thinking 無効化を検討してください）"
                            ),
                            "reasoning_preview": last_resp.reasoning_content[:200],
                        },
                    )
                )

            if attempt < self.config.max_parse_retries:
                guards.append(
                    StepEvent(
                        kind="guard",
                        step=step,
                        data={
                            "reason": "parse_retry",
                            "detail": f"JSON 解析失敗のため形式修正リトライ ({attempt + 1}/{self.config.max_parse_retries})",
                            "raw_preview": (last_resp.content or last_resp.reasoning_content)[:200],
                        },
                    )
                )
                attempt_messages.append({"role": "assistant", "content": last_resp.content or "(empty)"})
                attempt_messages.append({"role": "user", "content": PARSE_RETRY_PROMPT})

        return None, "parse_failed", last_resp, guards

    def run_iter(self, question: str) -> Iterator[StepEvent]:
        """Run the ReACT loop and yield each StepEvent immediately as it occurs."""
        t_start = time.perf_counter()
        max_steps = max(1, self.config.max_steps)
        tool_names = self.registry.tool_names()
        response_format = build_react_step_response_format(tool_names)
        system_prompt = self._build_system_prompt()

        yield StepEvent(
            kind="run_start",
            step=0,
            data={
                "question": question,
                "max_steps": max_steps,
                "tool_names": tool_names,
                "kb_concept_count": self.kb_concept_count,
            },
        )

        # Append-only conversation keeps the prompt prefix invariant across steps
        # so slot-1 KV caching (cache_prompt=True) avoids re-prefilling prior turns.
        conversation: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"質問: {question}\n\n最大ステップ数: {max_steps}\n最初の1ステップを JSON オブジェクト1つだけで出力してください。"
                ),
            },
        ]
        scratchpad: list[dict[str, Any]] = []
        seen_calls: set[tuple[str, str]] = set()
        visited_concepts: list[str] = []
        observed_flag_items: list[dict[str, Any]] = []
        relation_checked = False
        steps_executed = 0
        stop_reason = "max_steps_reached"
        final_answer_text: str | None = None

        for step in range(1, max_steps + 1):
            elapsed_sec = time.perf_counter() - t_start
            if elapsed_sec >= self.config.total_timeout_sec:
                stop_reason = "timeout"
                yield StepEvent(
                    kind="guard",
                    step=step,
                    data={
                        "reason": "timeout",
                        "detail": f"総タイムアウト {self.config.total_timeout_sec:.1f}s に到達したため回答を統合します",
                    },
                )
                break

            steps_executed = step
            yield StepEvent(kind="step_start", step=step, data={"max_steps": max_steps})

            need_compress = bool(
                scratchpad
                and (
                    _conversation_char_count(conversation) > self.config.max_scratchpad_chars
                    or (self.config.compress_old_steps and len(scratchpad) > max(1, self.config.keep_recent_observations))
                )
            )
            if need_compress:
                pad_text, was_trimmed = _compact_scratchpad(
                    scratchpad,
                    self.config.max_scratchpad_chars,
                    keep_recent=self.config.keep_recent_observations,
                )
                if was_trimmed or _conversation_char_count(conversation) > self.config.max_scratchpad_chars:
                    yield StepEvent(
                        kind="guard",
                        step=step,
                        data={
                            "reason": "budget_trimmed",
                            "detail": (
                                f"履歴を軽量化するため古い観測結果を要約へ圧縮（直近 {self.config.keep_recent_observations} ステップを保持 / 上限 {self.config.max_scratchpad_chars} 文字）"
                            ),
                            "compacted_chars": len(pad_text),
                        },
                    )
                    conversation = [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": (
                                f"質問: {question}\n\n"
                                f"残りステップ数: {max_steps - step + 1}/{max_steps}\n"
                                f"### これまでの調査履歴（圧縮済み）\n{pad_text}\n\n"
                                "次の1ステップを JSON オブジェクト1つだけで出力してください。"
                            ),
                        },
                    ]

            parsed, parse_mode, llm_resp, retry_guards = self._call_step_with_retry(step, conversation, response_format)
            yield from retry_guards

            if parsed is None:
                stop_reason = "parse_error"
                yield StepEvent(
                    kind="guard",
                    step=step,
                    data={
                        "reason": "parse_error",
                        "detail": "JSON 出力の解析に失敗したため収集済み情報から回答を統合します",
                        "raw_preview": (llm_resp.content or llm_resp.reasoning_content)[:200],
                    },
                )
                break

            thought = str(parsed.get("thought") or "").strip()
            action = str(parsed.get("action") or "").strip()
            raw_input = parsed.get("action_input")
            action_input: dict[str, Any] = raw_input if isinstance(raw_input, dict) else {}
            step_final_answer = str(parsed.get("final_answer") or "").strip()

            ta_data: dict[str, Any] = {
                "max_steps": max_steps,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "elapsed_ms": round(llm_resp.elapsed_ms, 2),
                "prompt_n": llm_resp.prompt_n,
                "predicted_n": llm_resp.predicted_n,
                "parse_mode": parse_mode,
                "raw_output": llm_resp.content,
            }
            if llm_resp.finish_reason:
                ta_data["finish_reason"] = llm_resp.finish_reason
            if llm_resp.reasoning_content:
                ta_data["reasoning_content"] = llm_resp.reasoning_content

            yield StepEvent(kind="thought_action", step=step, data=ta_data)

            if action == "final":
                reject_reason = ""
                reject_detail = ""
                if self.config.min_steps > 0 and step < self.config.min_steps and step < max_steps:
                    reject_reason = "min_steps"
                    reject_detail = (
                        f"最小ステップ数 min_steps={self.config.min_steps} 未達（現在 Step {step}）のため final を差し戻しました"
                    )
                elif self.config.require_relation_check and not relation_checked and step < max_steps:
                    reject_reason = "relation_check"
                    reject_detail = (
                        "関連・機構の確認（follow_links / expand_links / get_concept(mode='full')）が未実施のため final を差し戻しました"
                    )

                if reject_reason:
                    yield StepEvent(
                        kind="guard",
                        step=step,
                        data={"reason": "completion_rejected", "required": reject_reason, "detail": reject_detail},
                    )
                    obs_msg = (
                        f"{reject_detail}。"
                        "get_concept(mode='full') や follow_links / expand_links で概念同士の機構・関係性を確認してから action='final' に進んでください。"
                    )
                    assistant_turn_json = json.dumps(
                        {"thought": thought, "action": action, "action_input": action_input},
                        ensure_ascii=False,
                    )
                    scratchpad.append(
                        {
                            "step": step,
                            "thought": thought,
                            "action": action,
                            "action_input": action_input,
                            "observation": obs_msg,
                            "summary": f"完了差し戻し ({reject_reason})",
                        }
                    )
                    conversation.append({"role": "assistant", "content": assistant_turn_json})
                    conversation.append(
                        {
                            "role": "user",
                            "content": (
                                f"[Observation Step {step}] {obs_msg}\n"
                                f"残りステップ数: {max_steps - step}/{max_steps}。次の1ステップを JSON で出力してください。"
                            ),
                        }
                    )
                    continue

                if llm_resp.finish_reason == "length":
                    stop_reason = "truncated_final"
                    yield StepEvent(
                        kind="guard",
                        step=step,
                        data={
                            "reason": "final_truncated",
                            "detail": "final_answer が上限トークンで途中切断されたため収集済み情報から回答を統合します",
                        },
                    )
                    break

                stop_reason = "completed"
                if step_final_answer:
                    final_answer_text = step_final_answer
                break

            assistant_turn_json = json.dumps(
                {"thought": thought, "action": action, "action_input": action_input},
                ensure_ascii=False,
            )

            call_key = _canonical_call_key(action, action_input)
            if call_key in seen_calls:
                detail = f"同一呼び出し {action}({json.dumps(action_input, ensure_ascii=False)}) は実行済みです"
                yield StepEvent(
                    kind="guard",
                    step=step,
                    data={"reason": "duplicate_action", "detail": detail, "action": action, "action_input": action_input},
                )
                obs_msg = (
                    "このツール呼び出しはすでに実行済みです。"
                    "別の検索語・別の概念 ID を使うか、収集済みの根拠で action='final' に進んでください。"
                )
                scratchpad.append(
                    {
                        "step": step,
                        "thought": thought,
                        "action": action,
                        "action_input": action_input,
                        "observation": obs_msg,
                        "summary": "重複呼び出しを抑止",
                    }
                )
                conversation.append({"role": "assistant", "content": assistant_turn_json})
                conversation.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Observation Step {step}] {obs_msg}\n"
                            f"残りステップ数: {max_steps - step}/{max_steps}。次の1ステップを JSON で出力してください。"
                        ),
                    }
                )
                continue

            if self.registry.get(action) is None:
                available = ", ".join(tool_names)
                detail = f"未知のツール '{action}'。利用可能: {available}"
                yield StepEvent(
                    kind="guard",
                    step=step,
                    data={"reason": "unknown_tool", "detail": detail, "action": action},
                )
                obs_msg = f"{detail}。正しいツール名または 'final' を選択してください。"
                scratchpad.append(
                    {
                        "step": step,
                        "thought": thought,
                        "action": action,
                        "action_input": action_input,
                        "observation": obs_msg,
                        "summary": f"未知ツール: {action}",
                    }
                )
                conversation.append({"role": "assistant", "content": assistant_turn_json})
                conversation.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Observation Step {step}] {obs_msg}\n"
                            f"残りステップ数: {max_steps - step}/{max_steps}。次の1ステップを JSON で出力してください。"
                        ),
                    }
                )
                continue

            seen_calls.add(call_key)
            t_tool = time.perf_counter()
            tool_res: ToolResult = self.registry.execute(action, action_input)
            tool_ms = (time.perf_counter() - t_tool) * 1000.0

            obs_content = tool_res.content
            truncated = False
            if len(obs_content) > self.config.max_observation_chars:
                obs_content = (
                    obs_content[: self.config.max_observation_chars].rstrip()
                    + '\n…（上限超過のため省略。必要なら mode="compact" や edge_types / limit / top_k で絞り込んでください）'
                )
                truncated = True

            _record_visited(visited_concepts, tool_res.meta)
            prov_meta = tool_res.meta.get("provenance")
            if isinstance(prov_meta, Mapping):
                prov_cid = str(prov_meta.get("concept_id") or tool_res.meta.get("concept_id") or "").strip()
                if prov_cid and (bool(prov_meta.get("needs_reaudit")) or bool(prov_meta.get("flag_domain_conflict"))):
                    observed_flag_items.append(
                        {
                            "concept_id": prov_cid,
                            "needs_reaudit": bool(prov_meta.get("needs_reaudit")),
                            "flag_domain_conflict": bool(prov_meta.get("flag_domain_conflict")),
                        }
                    )
            for flagged_cid in tool_res.meta.get("needs_reaudit_ids") or ():
                if flagged_cid:
                    observed_flag_items.append({"concept_id": str(flagged_cid), "needs_reaudit": True})
            for conflict_cid in tool_res.meta.get("conflict_ids") or ():
                if conflict_cid:
                    observed_flag_items.append({"concept_id": str(conflict_cid), "flag_domain_conflict": True})

            if action in ("follow_links", "expand_links", "evidence_context") or (
                action == "get_concept" and tool_res.meta.get("mode") == "full"
            ):
                relation_checked = True

            yield StepEvent(
                kind="observation",
                step=step,
                data={
                    "action": action,
                    "summary": tool_res.summary,
                    "content": obs_content,
                    "chars": len(obs_content),
                    "truncated": truncated,
                    "elapsed_ms": round(tool_ms, 2),
                    "meta": tool_res.meta,
                },
            )

            scratchpad.append(
                {
                    "step": step,
                    "thought": thought,
                    "action": action,
                    "action_input": action_input,
                    "observation": obs_content,
                    "summary": tool_res.summary,
                }
            )
            conversation.append({"role": "assistant", "content": assistant_turn_json})
            conversation.append(
                {
                    "role": "user",
                    "content": (
                        f"[Observation Step {step} ({action})]\n{obs_content}\n\n"
                        f"残りステップ数: {max_steps - step}/{max_steps}。"
                        "根拠が揃っていれば action='final' で回答し、不足があれば次のツールを JSON で出力してください。"
                    ),
                }
            )

        cog = self._evaluate_cognitive_state(question, visited_concepts, observed_flag_items)
        if final_answer_text is None:
            final_answer_text = self._synthesize_final_answer(
                question,
                scratchpad,
                stop_reason,
                conversation=conversation,
                broker_context=cog["broker_context"],
            )

        citations = self._extract_citations(final_answer_text, visited_concepts)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        yield StepEvent(
            kind="final_answer",
            step=steps_executed,
            data={
                "answer": final_answer_text,
                "citations": citations,
                "visited_concepts": visited_concepts,
                "stop_reason": stop_reason,
                "total_steps": steps_executed,
                "total_ms": round(total_ms, 2),
                "wait_switch": cog["wait_switch"],
                "broker_context": cog["broker_context"],
                "broker_conflicts": cog["broker_conflicts"],
                "needs_reaudit_ids": cog["needs_reaudit_ids"],
                "domain_conflict_ids": cog["domain_conflict_ids"],
            },
        )

    def run(
        self,
        question: str,
        *,
        on_event: Callable[[StepEvent], None] | None = None,
    ) -> AgentRunResult:
        """Execute run_iter(), firing on_event synchronously for every emitted StepEvent."""
        events: list[StepEvent] = []
        final_event: StepEvent | None = None
        for event in self.run_iter(question):
            events.append(event)
            if on_event is not None:
                on_event(event)
            if event.kind == "final_answer":
                final_event = event

        data = final_event.data if final_event is not None else {}
        return AgentRunResult(
            question=question,
            answer=str(data.get("answer") or ""),
            citations=list(data.get("citations") or []),
            visited_concepts=list(data.get("visited_concepts") or []),
            stop_reason=str(data.get("stop_reason") or "error"),
            total_steps=int(data.get("total_steps") or 0),
            total_ms=float(data.get("total_ms") or 0.0),
            events=events,
            wait_switch=dict(data.get("wait_switch") or {}),
            broker_context=str(data.get("broker_context") or ""),
            broker_conflicts=list(data.get("broker_conflicts") or []),
            needs_reaudit_ids=list(data.get("needs_reaudit_ids") or []),
            domain_conflict_ids=list(data.get("domain_conflict_ids") or []),
        )
