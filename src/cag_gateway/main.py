from __future__ import annotations

import logging
import os
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any
from urllib.parse import unquote

import httpx
import uvicorn
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import __version__
from .config import GatewayConfig, OverflowPolicy
from .knowledge import (
    DocAlreadyExistsError,
    DocBudgetExceededError,
    DocInUseError,
    DocNotFoundError,
    InvalidDocIdError,
    normalize_doc_content,
    validate_doc_id,
)
from .llama_client import LlamaSlotClient
from .memory import MemoryEngine, sanitize_speaker_name
from .scheduler import DreamScheduler
from .store import SQLiteMemoryStore, sanitize_channel_id, sanitize_user_id

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[ChatMessage]
    user: str | None = None
    temperature: float = 0.2
    max_tokens: int = Field(default=512, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    top_p: float | None = None
    stop: Any | None = None


class ConfigUpdateRequest(BaseModel):
    overflow_policy: OverflowPolicy | None = None
    idle_dream_sec: float | None = Field(default=None, ge=0.0)
    max_hot_keys: int | None = Field(default=None, ge=1)
    max_buffer_items: int | None = Field(default=None, ge=1)
    mix_user_memory_in_channel: bool | None = None


class BatchDreamRequest(BaseModel):
    force: bool = False


class DocCreateRequest(BaseModel):
    doc_id: str | None = None
    content: str

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            return validate_doc_id(v)
        except InvalidDocIdError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("content")
    @classmethod
    def _check_content(cls, v: str) -> str:
        return normalize_doc_content(v)


class DocUpsertRequest(BaseModel):
    content: str

    @field_validator("content")
    @classmethod
    def _check_content(cls, v: str) -> str:
        return normalize_doc_content(v)


class MountRequest(BaseModel):
    doc_id: str

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, v: str) -> str:
        try:
            return validate_doc_id(v)
        except InvalidDocIdError as exc:
            raise ValueError(str(exc)) from exc


def create_app(
    config: GatewayConfig | None = None,
    llama_client: LlamaSlotClient | None = None,
) -> FastAPI:
    cfg = config or GatewayConfig.load()
    configured_api_key = cfg.api_key.strip() if cfg.api_key else ""
    if not configured_api_key:
        if not cfg.allow_no_auth:
            raise RuntimeError(
                "CAG_API_KEY is not set. Refusing to start without authentication (fail-closed). "
                "Set CAG_API_KEY, or set CAG_ALLOW_NO_AUTH=1 to explicitly allow unauthenticated local development."
            )
        logger.warning(
            "CAG_ALLOW_NO_AUTH is enabled and CAG_API_KEY is not set; serving requests WITHOUT authentication (local development only)."
        )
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

    @app.exception_handler(httpx.TimeoutException)
    async def handle_upstream_timeout(_request: Request, exc: httpx.TimeoutException) -> JSONResponse:
        return JSONResponse(
            status_code=504,
            content={
                "error": {
                    "message": f"Upstream llama-server timed out: {exc}",
                    "type": "upstream_timeout",
                    "code": "upstream_timeout",
                }
            },
        )

    @app.exception_handler(httpx.HTTPError)
    async def handle_upstream_http_error(_request: Request, exc: httpx.HTTPError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": f"Upstream llama-server request failed: {exc}",
                    "type": "upstream_error",
                    "code": "upstream_error",
                }
            },
        )

    @app.exception_handler(DocBudgetExceededError)
    async def handle_doc_budget_exceeded(_request: Request, exc: DocBudgetExceededError) -> JSONResponse:
        return JSONResponse(
            status_code=507,
            content={
                "error": {
                    "message": str(exc),
                    "type": "budget_exceeded",
                    "code": "doc_snapshot_budget_exceeded",
                    "details": {
                        "budget_bytes": exc.budget_bytes,
                        "used_bytes": exc.used_bytes,
                        "required_bytes": exc.required_bytes,
                        "available_bytes": exc.available_bytes,
                    },
                }
            },
        )

    @app.exception_handler(DocNotFoundError)
    async def handle_doc_not_found(_request: Request, exc: DocNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": str(exc),
                    "type": "not_found",
                    "code": "doc_not_found",
                }
            },
        )

    @app.exception_handler(DocAlreadyExistsError)
    async def handle_doc_already_exists(_request: Request, exc: DocAlreadyExistsError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "message": str(exc),
                    "type": "conflict",
                    "code": "doc_already_exists",
                }
            },
        )

    @app.exception_handler(DocInUseError)
    async def handle_doc_in_use(_request: Request, exc: DocInUseError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "message": str(exc),
                    "type": "conflict",
                    "code": "doc_in_use",
                    "details": {
                        "doc_id": exc.doc_id,
                        "mounted_users": exc.mounted_users,
                    },
                }
            },
        )

    @app.exception_handler(InvalidDocIdError)
    async def handle_invalid_doc_id(_request: Request, exc: InvalidDocIdError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "invalid_doc_id",
                }
            },
        )

    def verify_api_key(authorization: str | None = Header(default=None)) -> None:
        active_key = cfg.api_key.strip() if cfg.api_key else ""
        if not active_key:
            if cfg.allow_no_auth:
                return
            raise HTTPException(status_code=503, detail="Gateway authentication is not configured")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
        token = authorization.split(" ", 1)[1].strip()
        if not secrets.compare_digest(token, active_key):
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
        x_channel_id: str | None = Header(default=None),
        x_speaker_name: str | None = Header(default=None),
    ) -> Any:
        uid = x_user_id or req.user or "default_user"
        cid = sanitize_channel_id(x_channel_id)
        speaker = sanitize_speaker_name(unquote(x_speaker_name)) if x_speaker_name else None
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        extra: dict[str, Any] = {}
        if req.top_p is not None:
            extra["top_p"] = req.top_p
        if req.stop is not None:
            extra["stop"] = req.stop

        effective_max_tokens = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens

        if req.stream:
            return StreamingResponse(
                engine.chat_stream(
                    uid,
                    msgs,
                    max_tokens=effective_max_tokens,
                    temperature=req.temperature,
                    extra_params=extra,
                    channel_id=cid,
                    speaker_name=speaker,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        return await engine.chat(
            uid,
            msgs,
            max_tokens=effective_max_tokens,
            temperature=req.temperature,
            extra_params=extra,
            channel_id=cid,
            speaker_name=speaker,
        )

    @app.get("/admin/memory/{user_id}", dependencies=[Depends(verify_api_key)])
    async def get_memory(user_id: str) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        return {
            "scope_type": "user",
            "scope_id": uid,
            "hot_base": store.get_hot_base(user_id),
            "buffer": store.get_buffer(user_id),
            "cold_rag": store.get_cold_rag(user_id),
            "pending_flags": [
                {
                    "key": f["key"],
                    "action": f["action"],
                    "value": f["value"],
                    "source": f["source"],
                    "evidence_text": f["evidence_text"],
                    "created_at": f["created_at"],
                }
                for f in store.list_pending_flags(user_id)
            ],
        }

    @app.get("/admin/memory/{user_id}/cold_rag.jsonl", dependencies=[Depends(verify_api_key)])
    async def export_cold_rag(user_id: str) -> PlainTextResponse:
        return PlainTextResponse(store.export_cold_rag_jsonl(user_id), media_type="application/x-ndjson")

    @app.post("/admin/dream/{user_id}", dependencies=[Depends(verify_api_key)])
    async def trigger_dream(user_id: str) -> dict[str, Any]:
        return await engine.dream_compact(user_id, trigger="manual_endpoint")

    @app.post("/admin/dream_all", dependencies=[Depends(verify_api_key)])
    async def trigger_dream_all(req: Annotated[BatchDreamRequest | None, Body()] = None) -> dict[str, Any]:
        force = req.force if req is not None else False
        return {"batch_results": await scheduler.dream_all_pending(force=force)}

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
            if req.mix_user_memory_in_channel is not None and req.mix_user_memory_in_channel != cfg.mix_user_memory_in_channel:
                cfg.mix_user_memory_in_channel = req.mix_user_memory_in_channel
                engine.invalidate_all_channel_caches_unlocked()
        return {
            "overflow_policy": cfg.overflow_policy,
            "idle_dream_sec": cfg.idle_dream_sec,
            "max_hot_keys": cfg.max_hot_keys,
            "max_buffer_items": cfg.max_buffer_items,
            "mix_user_memory_in_channel": cfg.mix_user_memory_in_channel,
        }

    def _require_channel_id(channel_id: str) -> str:
        cid = sanitize_channel_id(channel_id)
        if cid is None:
            raise HTTPException(status_code=422, detail="Invalid channel_id")
        return cid

    @app.get("/admin/channels", dependencies=[Depends(verify_api_key)])
    async def list_channels() -> dict[str, Any]:
        channels = [
            {
                "channel_id": cid,
                "hot_keys_count": len(store.get_hot_base(cid, scope_type="channel")),
                "buffer_len": len(store.get_buffer(cid, scope_type="channel")),
                "pending_flags_count": len(store.list_pending_flags(cid, scope_type="channel")),
            }
            for cid in store.list_channels()
        ]
        return {"channels": channels}

    @app.get("/admin/channels/{channel_id}/memory", dependencies=[Depends(verify_api_key)])
    async def get_channel_memory(channel_id: str) -> dict[str, Any]:
        cid = _require_channel_id(channel_id)
        return {
            "scope_type": "channel",
            "scope_id": cid,
            "hot_base": store.get_hot_base(cid, scope_type="channel"),
            "buffer": store.get_buffer(cid, scope_type="channel"),
            "cold_rag": store.get_cold_rag(cid, scope_type="channel"),
            "pending_flags": [
                {
                    "key": f["key"],
                    "action": f["action"],
                    "value": f["value"],
                    "source": f["source"],
                    "evidence_text": f["evidence_text"],
                    "created_at": f["created_at"],
                }
                for f in store.list_pending_flags(cid, scope_type="channel")
            ],
        }

    @app.get("/admin/channels/{channel_id}/cold_rag.jsonl", dependencies=[Depends(verify_api_key)])
    async def export_channel_cold_rag(channel_id: str) -> PlainTextResponse:
        cid = _require_channel_id(channel_id)
        return PlainTextResponse(
            store.export_cold_rag_jsonl(cid, scope_type="channel"),
            media_type="application/x-ndjson",
        )

    @app.post("/admin/channels/{channel_id}/dream", dependencies=[Depends(verify_api_key)])
    async def trigger_channel_dream(channel_id: str) -> dict[str, Any]:
        cid = _require_channel_id(channel_id)
        return await engine.dream_compact(cid, trigger="manual_endpoint", scope_type="channel")

    @app.post("/admin/docs", status_code=201, dependencies=[Depends(verify_api_key)])
    async def create_doc(req: DocCreateRequest) -> dict[str, Any]:
        return await engine.register_doc(req.content, doc_id=req.doc_id)

    @app.put("/admin/docs/{doc_id}", dependencies=[Depends(verify_api_key)])
    async def upsert_doc(doc_id: str, req: DocUpsertRequest) -> dict[str, Any]:
        return await engine.upsert_doc(doc_id, req.content)

    @app.get("/admin/docs", dependencies=[Depends(verify_api_key)])
    async def list_docs() -> dict[str, Any]:
        docs = [
            {
                "doc_id": d["doc_id"],
                "prefix_hash": d["prefix_hash"],
                "snapshot_status": d["status"],
                "snapshot_bytes": d["snapshot_bytes"],
                "content_chars": d["content_chars"],
                "mounted_users": d["mounted_users"],
                "created_at": d["created_at"],
                "updated_at": d["updated_at"],
            }
            for d in store.list_docs()
        ]
        return {
            "docs": docs,
            "budget": engine._budget_summary(),
        }

    @app.get("/admin/docs/{doc_id}", dependencies=[Depends(verify_api_key)])
    async def get_doc(doc_id: str) -> dict[str, Any]:
        validate_doc_id(doc_id)
        doc = store.get_doc(doc_id)
        if doc is None:
            raise DocNotFoundError(doc_id)
        return {
            "doc_id": doc["doc_id"],
            "prefix_hash": doc["prefix_hash"],
            "snapshot_status": doc["status"],
            "snapshot_filename": doc["snapshot_filename"],
            "snapshot_bytes": doc["snapshot_bytes"],
            "content_chars": len(doc["content"]),
            "mounted_users": store.list_users_mounting_doc(doc_id),
            "created_at": doc["created_at"],
            "updated_at": doc["updated_at"],
            "content": doc["content"],
            "budget": engine._budget_summary(),
        }

    @app.delete("/admin/docs/{doc_id}", dependencies=[Depends(verify_api_key)])
    async def delete_doc(doc_id: str, force: bool = Query(default=False)) -> dict[str, Any]:
        return await engine.delete_doc(doc_id, force=force)

    @app.put("/admin/mounts/{user_id}", dependencies=[Depends(verify_api_key)])
    async def put_mount(user_id: str, req: MountRequest) -> dict[str, Any]:
        return await engine.mount_doc(user_id, req.doc_id)

    @app.get("/admin/mounts/{user_id}", dependencies=[Depends(verify_api_key)])
    async def get_mount(user_id: str) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        mounted = store.get_mounted_doc(uid)
        if mounted is None:
            return {
                "user_id": uid,
                "mounted": False,
                "doc_id": None,
                "prefix_hash": None,
                "snapshot_status": None,
                "mounted_at": None,
            }
        return {
            "user_id": uid,
            "mounted": True,
            "doc_id": mounted["doc_id"],
            "prefix_hash": mounted["prefix_hash"],
            "snapshot_status": mounted["status"],
            "mounted_at": mounted["mounted_at"],
        }

    @app.get("/admin/mounts", dependencies=[Depends(verify_api_key)])
    async def list_mounts() -> dict[str, Any]:
        return {"mounts": store.list_mounts()}

    @app.delete("/admin/mounts/{user_id}", dependencies=[Depends(verify_api_key)])
    async def delete_mount(user_id: str) -> dict[str, Any]:
        return await engine.unmount_doc(user_id)

    return app


def cli() -> None:
    host = os.environ.get("CAG_HOST", "0.0.0.0")
    port = int(os.environ.get("CAG_PORT", "8090"))
    uvicorn.run("cag_gateway.main:create_app", factory=True, host=host, port=port, reload=False)
