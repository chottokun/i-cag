"""LLM client protocol and llama-server HTTP client locked off chat_slot (default slot=1)."""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_LLAMA_URL = os.environ.get("REACT_LLAMA_URL", "http://127.0.0.1:8086").rstrip("/")
DEFAULT_LLAMA_SLOT = int(os.environ.get("REACT_LLAMA_SLOT", "1"))
DEFAULT_TIMEOUT_SEC = float(os.environ.get("REACT_REQUEST_TIMEOUT_SEC", "300"))


def _parse_bool_env(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    return default


DEFAULT_ENABLE_THINKING = _parse_bool_env(os.environ.get("REACT_ENABLE_THINKING"), default=False)


def validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported URL scheme or host: {url!r}")
    return url


def build_react_step_response_format(tool_names: list[str]) -> dict[str, Any]:
    """Build an OpenAI-compatible JSON Schema response_format for one ReACT step."""
    allowed_actions = [*tool_names, "final"]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "react_step",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "thought": {"type": "string"},
                    "action": {"type": "string", "enum": allowed_actions},
                    "action_input": {"type": "object"},
                    "final_answer": {"type": "string"},
                },
                "required": ["thought", "action", "action_input"],
                "additionalProperties": False,
            },
        },
    }


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM completion result including timing, token counters, and reasoning metadata."""

    content: str
    elapsed_ms: float
    prompt_n: int = 0
    predicted_n: int = 0
    reasoning_content: str = ""
    finish_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    """Minimal synchronous chat completion interface used by ReactAgent."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


class LlamaHttpClient:
    """Stdlib HTTP client for llama-server /v1/chat/completions.

    Defaults to ``slot=1`` and ``cache_prompt=True`` (for ``slot != 0``) so
    multi-step ReACT reuses the slot-1 KV prefix across steps on CPU without
    touching ``chat_slot=0``. When ``slot == 0``, ``cache_prompt`` defaults to
    ``False`` to avoid polluting user chat KV snapshots.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_LLAMA_URL,
        *,
        slot: int = DEFAULT_LLAMA_SLOT,
        enable_thinking: bool = DEFAULT_ENABLE_THINKING,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        use_response_format: bool = True,
        cache_prompt: bool | None = None,
    ) -> None:
        self.base_url = validate_http_url(base_url.rstrip("/"))
        if slot < 0:
            raise ValueError(f"slot must be >= 0, got {slot}")
        self.slot = slot
        self.enable_thinking = enable_thinking
        self.timeout_sec = timeout_sec
        self.use_response_format = use_response_format
        if cache_prompt is None:
            env_cache = os.environ.get("REACT_CACHE_PROMPT")
            if env_cache is not None and env_cache.strip():
                self.cache_prompt = _parse_bool_env(env_cache, default=(slot != 0))
            else:
                self.cache_prompt = slot != 0
        else:
            self.cache_prompt = cache_prompt

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        url = validate_http_url(f"{self.base_url}/v1/chat/completions")
        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "id_slot": self.slot,
            "cache_prompt": self.cache_prompt,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if response_format is not None and self.use_response_format:
            payload["response_format"] = response_format

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:  # noqa: S310
            raw_txt = resp.read().decode("utf-8", errors="replace")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        data: dict[str, Any] = json.loads(raw_txt) if raw_txt.strip() else {}
        choices = data.get("choices") or []
        content = ""
        reasoning_content = ""
        finish_reason = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
            reasoning_content = str(msg.get("reasoning_content") or "")
            finish_reason = str(choices[0].get("finish_reason") or "")
        timings = data.get("timings") or {}
        return LLMResponse(
            content=content,
            elapsed_ms=elapsed_ms,
            prompt_n=int(timings.get("prompt_n") or 0),
            predicted_n=int(timings.get("predicted_n") or 0),
            reasoning_content=reasoning_content,
            finish_reason=finish_reason,
            raw=data,
        )
