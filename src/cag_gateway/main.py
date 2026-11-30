from __future__ import annotations

import os
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import GatewayConfig, OverflowPolicy
from .llama_client import LlamaSlotClient
from .memory import MemoryEngine
from .scheduler import DreamScheduler
from .store import SQLiteMemoryStore


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    user: str | None = None
    temperature: float = 0.2
    max_tokens: int = 512
    stream: bool = False
    top_p: float | None = None
    stop: Any | None = None


class ConfigUpdateRequest(BaseModel):
    overflow_policy: OverflowPolicy | None = None
    idle_dream_sec: float | None = Field(default=None, ge=0.0)
    max_hot_keys: int | None = Field(default=None, ge=1)
    max_buffer_items: int | None = Field(default=None, ge=1)


class BatchDreamRequest(BaseModel):
    force: bool = False


def create_app(
    config: GatewayConfig | None = None,
    llama_client: LlamaSlotClient | None = None,
) -> FastAPI:
    cfg = config or GatewayConfig.load()
    store = SQLiteMemoryStore(db_path=cfg.data_dir / "cag_memory.db", snapshot_dir=cfg.snapshot_dir)
    llama = llama_client or LlamaSlotClient(cfg)
    engine = MemoryEngine(cfg, store, llama)
    scheduler = DreamScheduler(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await scheduler.shutdown()
            await llama.aclose()

    app = FastAPI(title="cag-memory-gateway", version=__version__, lifespan=lifespan)
    app.state.config = cfg
    app.state.store = store
    app.state.llama = llama
    app.state.engine = engine
    app.state.scheduler = scheduler

    def verify_api_key(authorization: str | None = Header(default=None)) -> None:
        if not cfg.api_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
        token = authorization.split(" ", 1)[1].strip()
        if not secrets.compare_digest(token, cfg.api_key):
            raise HTTPException(status_code=401, detail="Invalid API key")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        backend_ok = await llama.health()
        return {
            "status": "ok" if backend_ok else "degraded",
            "llama_backend": backend_ok,
            "overflow_policy": cfg.overflow_policy,
            "chat_slot": cfg.chat_slot,
            "extract_slot": cfg.extract_slot,
        }

    @app.get("/v1/models", dependencies=[Depends(verify_api_key)])
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local-cag-gateway",
                }
            ],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
    async def chat_completions(
        req: ChatCompletionRequest,
        x_user_id: str | None = Header(default=None),
    ) -> Any:
        uid = x_user_id or req.user or "default_user"
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        extra: dict[str, Any] = {}
        if req.top_p is not None:
            extra["top_p"] = req.top_p
        if req.stop is not None:
            extra["stop"] = req.stop

        if req.stream:
            return StreamingResponse(
                engine.chat_stream(
                    uid,
                    msgs,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    extra_params=extra,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        return await engine.chat(
            uid,
            msgs,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            extra_params=extra,
        )

    @app.get("/admin/memory/{user_id}", dependencies=[Depends(verify_api_key)])
    async def get_memory(user_id: str) -> dict[str, Any]:
        return {
            "hot_base": store.get_hot_base(user_id),
            "buffer": store.get_buffer(user_id),
            "cold_rag": store.get_cold_rag(user_id),
        }

    @app.get("/admin/memory/{user_id}/cold_rag.jsonl", dependencies=[Depends(verify_api_key)])
    async def export_cold_rag(user_id: str) -> PlainTextResponse:
        return PlainTextResponse(store.export_cold_rag_jsonl(user_id), media_type="application/x-ndjson")

    @app.post("/admin/dream/{user_id}", dependencies=[Depends(verify_api_key)])
    async def trigger_dream(user_id: str) -> dict[str, Any]:
        return await engine.dream_compact(user_id, trigger="manual_endpoint")

    @app.post("/admin/dream_all", dependencies=[Depends(verify_api_key)])
    async def trigger_dream_all(req: BatchDreamRequest) -> dict[str, Any]:
        return {"batch_results": await scheduler.dream_all_pending(force=req.force)}

    @app.get("/admin/dream_log", dependencies=[Depends(verify_api_key)])
    async def get_dream_log(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        return {"dream_log": store.get_dream_logs(limit=limit)}

    @app.post("/admin/config", dependencies=[Depends(verify_api_key)])
    async def update_config(req: ConfigUpdateRequest) -> dict[str, Any]:
        async with engine.slot_lock:
            if req.overflow_policy is not None:
                cfg.overflow_policy = req.overflow_policy
            if req.idle_dream_sec is not None:
                cfg.idle_dream_sec = req.idle_dream_sec
            if req.max_hot_keys is not None:
                cfg.max_hot_keys = req.max_hot_keys
            if req.max_buffer_items is not None:
                cfg.max_buffer_items = req.max_buffer_items
        return {
            "overflow_policy": cfg.overflow_policy,
            "idle_dream_sec": cfg.idle_dream_sec,
            "max_hot_keys": cfg.max_hot_keys,
            "max_buffer_items": cfg.max_buffer_items,
        }

    return app


def cli() -> None:
    host = os.environ.get("CAG_HOST", "0.0.0.0")
    port = int(os.environ.get("CAG_PORT", "8090"))
    uvicorn.run("cag_gateway.main:create_app", factory=True, host=host, port=port, reload=False)
