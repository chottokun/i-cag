from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx

from .config import GatewayConfig

SlotAction = Literal["erase", "save", "restore"]


class LlamaSlotClient:
    """Async client for llama-server enforcing strict slot separation (chat_slot vs extract_slot)."""

    def __init__(self, config: GatewayConfig, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=config.llama_url.rstrip("/"),
            timeout=httpx.Timeout(config.request_timeout_sec),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def health(self) -> bool:
        try:
            resp = await self._client.get("/health", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    def _validate_slot(self, slot: int) -> None:
        if slot not in (self.config.chat_slot, self.config.extract_slot):
            raise ValueError(f"Invalid slot={slot}. Allowed: chat_slot={self.config.chat_slot}, extract_slot={self.config.extract_slot}")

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
        """Single entry point for non-streaming completions; forces explicit slot assignment."""
        self._validate_slot(slot)
        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "id_slot": slot,
            "cache_prompt": cache_prompt,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if extra_params:
            for k, v in extra_params.items():
                if k not in ("messages", "id_slot", "cache_prompt", "stream"):
                    payload[k] = v

        if timeout is not None:
            resp = await self._client.post("/v1/chat/completions", json=payload, timeout=timeout)
        else:
            resp = await self._client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        return resp.json()

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        cache_prompt: bool = True,
        max_tokens: int = 512,
        temperature: float = 0.2,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[bytes]:
        """Streaming chat completion locked strictly to chat_slot."""
        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "id_slot": self.config.chat_slot,
            "cache_prompt": cache_prompt,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if extra_params:
            for k, v in extra_params.items():
                if k not in ("messages", "id_slot", "cache_prompt", "stream"):
                    payload[k] = v

        async with self._client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes():
                if chunk:
                    yield chunk

    async def slot_action(self, slot: int, action: SlotAction, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Snapshot save/restore/erase for an arbitrary slot (chat_slot_action stays chat-only)."""
        self._validate_slot(slot)
        if action not in ("erase", "save", "restore"):
            raise ValueError(f"Unsupported slot action: {action}")
        resp = await self._client.post(f"/slots/{slot}?action={action}", json=payload or {})
        resp.raise_for_status()
        if not resp.text.strip():
            return {}
        return resp.json()

    async def chat_slot_action(self, action: SlotAction, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Snapshot save/restore/erase restricted to chat_slot (wrapper over slot_action)."""
        return await self.slot_action(self.config.chat_slot, action, payload)
