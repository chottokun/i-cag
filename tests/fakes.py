from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from cag_gateway.config import GatewayConfig


class FakeLlamaSlotClient:
    """In-memory mock of LlamaSlotClient that records every slot call for strict assertions."""

    def __init__(
        self,
        snapshot_dir: Path,
        fail_consolidate_json: bool = False,
        chat_reply: str | None = None,
        extract_corrections: list[dict[str, Any]] | None = None,
        extract_facts: list[dict[str, str]] | None = None,
        extract_raw_reply: str | None = None,
        consolidate_output: dict[str, Any] | Callable[[str], dict[str, Any]] | None = None,
        doc_snapshot_size_fn: Callable[[str], int] | None = None,
        fail_doc_prefill: bool = False,
        fail_chat_slot_restore: bool = False,
        fail_restore_filenames: set[str] | None = None,
        simulate_lcp_cache: bool = False,
        simulate_full_lcp: bool = False,
        extract_fn: Callable[[str, str], tuple[list[dict[str, str]], list[dict[str, Any]]]] | None = None,
        chat_reply_fn: Callable[[list[dict[str, Any]]], str] | None = None,
    ) -> None:
        self.snapshot_dir = snapshot_dir
        self.fail_consolidate_json = fail_consolidate_json
        self.chat_reply = chat_reply
        self.extract_corrections = extract_corrections
        self.extract_facts = extract_facts
        self.extract_raw_reply = extract_raw_reply
        self.consolidate_output = consolidate_output
        self.doc_snapshot_size_fn = doc_snapshot_size_fn
        self.fail_doc_prefill = fail_doc_prefill
        self.fail_chat_slot_restore = fail_chat_slot_restore
        self.fail_restore_filenames: set[str] = set(fail_restore_filenames or ())
        self.simulate_lcp_cache = simulate_lcp_cache
        self.simulate_full_lcp = simulate_full_lcp
        self.extract_fn = extract_fn
        self.chat_reply_fn = chat_reply_fn
        self.chat_slot_prompt: str = ""
        self.saved_prompts: dict[str, str] = {}
        self.calls: list[dict[str, Any]] = []
        self.slot_actions: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True

    async def health(self) -> bool:
        return True

    async def slot_action(self, slot: int, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        self.slot_actions.append((action, payload or {}))
        if action == "save" and payload and payload.get("filename"):
            (self.snapshot_dir / payload["filename"]).write_bytes(b"FAKE_KV_SNAPSHOT")
        if action == "restore" and payload and payload.get("filename"):
            if not (self.snapshot_dir / payload["filename"]).exists():
                raise RuntimeError("snapshot not found")
        return {"ok": True}

    async def chat_slot_action(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        self.slot_actions.append((action, payload or {}))
        if action == "erase":
            self.chat_slot_prompt = ""
        elif action == "save" and payload and payload.get("filename"):
            fname = str(payload["filename"])
            if self.doc_snapshot_size_fn is not None and fname.startswith("doc_"):
                size = max(1, self.doc_snapshot_size_fn(self.chat_slot_prompt))
                (self.snapshot_dir / fname).write_bytes(b"K" * size)
            else:
                (self.snapshot_dir / fname).write_bytes(b"FAKE_KV_SNAPSHOT")
            self.saved_prompts[fname] = self.chat_slot_prompt
        elif action == "restore" and payload and payload.get("filename"):
            fname = str(payload["filename"])
            if self.fail_chat_slot_restore or fname in self.fail_restore_filenames:
                raise RuntimeError("simulated chat_slot restore failure")
            self.chat_slot_prompt = self.saved_prompts.get(fname, "")
        return {"ok": True}

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        slot: int,
        cache_prompt: bool,
        max_tokens: int,
        temperature: float,
        extra_params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "kind": "complete",
                "slot": slot,
                "cache_prompt": cache_prompt,
                "max_tokens": max_tokens,
                "extra_params": extra_params,
                "timeout": timeout,
                "messages": messages,
            }
        )
        sys_msg = messages[0]["content"] if messages else ""
        user_msg = messages[-1]["content"] if messages else ""

        # 1) Fact extractor on EXTRACT_SLOT
        if "JSON抽出器" in sys_msg:
            if self.extract_raw_reply is not None:
                content = self.extract_raw_reply
            elif self.extract_fn is not None:
                facts, corrections = self.extract_fn(sys_msg, user_msg)
                content = json.dumps({"facts": facts, "corrections": corrections}, ensure_ascii=False)
            else:
                if "発言内容:" in user_msg:
                    _, sep, utterance = user_msg.partition("発言内容:")
                else:
                    _, sep, utterance = user_msg.partition("ユーザー発言:")
                target_msg = utterance if sep else user_msg
                if self.extract_facts is not None:
                    facts = list(self.extract_facts)
                else:
                    facts = []
                    if "東京" in target_msg:
                        facts.append({"key": "居住地", "value": "東京"})
                    if "組み込み" in target_msg:
                        facts.append({"key": "職業", "value": "組み込みエンジニア"})
                    if "クラウド" in target_msg:
                        facts.append({"key": "仕事", "value": "クラウドAI基盤"})
                    if "サーモンのお寿司" in target_msg:
                        facts.append({"key": "好きな食べ物", "value": "サーモンのお寿司"})
                    if "アレルギー" in target_msg:
                        facts.append({"key": "アレルギー", "value": "魚介アレルギー"})
                    if "コーヒー" in target_msg:
                        facts.append({"key": "趣味", "value": "コーヒー"})
                    if "福岡" in target_msg:
                        facts.append({"key": "居住地", "value": "福岡"})
                corrections = list(self.extract_corrections) if self.extract_corrections is not None else []
                content = json.dumps({"facts": facts, "corrections": corrections}, ensure_ascii=False)
            return {
                "id": "ext-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "timings": {"cache_n": 160, "prompt_n": 20},
            }

        # 2) Dreaming LLM consolidator on EXTRACT_SLOT
        if "記憶整理（Dreaming）エンジン" in sys_msg:
            if user_msg == "(consolidation standby)":
                content = json.dumps({"hot_base": {}, "demote_to_rag": []}, ensure_ascii=False)
            elif self.fail_consolidate_json:
                content = "NOT_VALID_JSON"
            elif self.consolidate_output is not None:
                out = self.consolidate_output(user_msg) if callable(self.consolidate_output) else self.consolidate_output
                content = json.dumps(out, ensure_ascii=False)
            else:
                content = json.dumps(
                    {
                        "hot_base": {
                            "居住地": "東京",
                            "仕事": "クラウドAI基盤",
                            "アレルギー": "魚介アレルギー",
                        },
                        "demote_to_rag": [
                            {"key": "趣味", "value": "コーヒー"},
                        ],
                    },
                    ensure_ascii=False,
                )
            return {
                "id": "dream-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "timings": {"cache_n": 0, "prompt_n": 120},
            }

        # 3) Chat completion on CHAT_SLOT
        if self.fail_doc_prefill and sys_msg.endswith("(knowledge standby)"):
            raise RuntimeError("simulated doc prefill failure")
        if self.chat_reply_fn is not None:
            reply = self.chat_reply_fn(messages)
        elif self.chat_reply is not None:
            reply = self.chat_reply
        else:
            reply = f"承知しました。記憶を参照して回答します。(sys_len={len(sys_msg)})"
        if self.simulate_full_lcp:
            serialized = self._serialize_messages(messages)
            lcp = 0
            for a, b in zip(self.chat_slot_prompt, serialized, strict=False):
                if a != b:
                    break
                lcp += 1
            self.chat_slot_prompt = serialized + f"<|assistant|>\n{reply}\n"
            timings = {"cache_n": lcp, "prompt_n": max(1, len(serialized) - lcp)}
        elif self.simulate_lcp_cache:
            lcp = 0
            for a, b in zip(self.chat_slot_prompt, sys_msg, strict=False):
                if a != b:
                    break
                lcp += 1
            self.chat_slot_prompt = sys_msg
            timings = {"cache_n": lcp, "prompt_n": max(1, len(sys_msg) - lcp)}
        else:
            self.chat_slot_prompt = sys_msg
            timings = {"cache_n": 128, "prompt_n": 24}
        return {
            "id": "chat-1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            "timings": timings,
        }

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        cache_prompt: bool = True,
        max_tokens: int = 512,
        temperature: float = 0.2,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[bytes]:
        self.calls.append(
            {
                "kind": "stream",
                "slot": 0,
                "cache_prompt": cache_prompt,
                "messages": messages,
            }
        )
        yield b'data: {"id":"s1","choices":[{"delta":{"content":"\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    @staticmethod
    def _serialize_messages(messages: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if isinstance(content, list):
                text = "\n".join(
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                )
            else:
                text = str(content)
            parts.append(f"<|{role}|>\n{text}\n")
        return "".join(parts)


def make_config(tmp_path: Path, **overrides: Any) -> GatewayConfig:
    defaults: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "snapshot_dir": tmp_path / "snapshots",
        "max_hot_keys": 3,
        "max_buffer_items": 3,
        "idle_dream_sec": 0.15,
        "overflow_policy": "defer_to_idle_or_batch",
    }
    defaults.update(overrides)
    cfg = GatewayConfig(**defaults)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)
    return cfg
