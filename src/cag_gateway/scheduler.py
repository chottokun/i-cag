from __future__ import annotations

import asyncio
import logging
from typing import Any

from .memory import MemoryEngine
from .store import ScopeType, sanitize_channel_id, sanitize_user_id

logger = logging.getLogger(__name__)


class DreamScheduler:
    """Manages per-scope debounce idle timers and nightly batch Dreaming."""

    def __init__(self, engine: MemoryEngine) -> None:
        self.engine = engine
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.engine.bind_scheduler_callbacks(
            on_schedule_idle=self.schedule_idle,
            on_cancel_idle=self.cancel_idle,
        )

    @staticmethod
    def _task_key(scope_type: ScopeType, target_id: str) -> tuple[str, str]:
        if scope_type == "user":
            uid = sanitize_user_id(target_id)
            return uid, uid
        if scope_type == "channel":
            cid = sanitize_channel_id(target_id)
            if cid is None:
                raise ValueError("channel_id must not be empty")
            return f"channel:{cid}", cid
        raise ValueError(f"Unsupported scope_type: {scope_type!r}")

    def cancel_idle(self, target_id: str, *, scope_type: ScopeType = "user") -> None:
        task_key, _ = self._task_key(scope_type, target_id)
        task = self._tasks.pop(task_key, None)
        if task is not None and not task.done():
            task.cancel()

    def schedule_idle(self, target_id: str, *, scope_type: ScopeType = "user") -> None:
        delay = self.engine.config.idle_dream_sec
        if delay <= 0:
            return
        task_key, scope_id = self._task_key(scope_type, target_id)
        self.cancel_idle(scope_id, scope_type=scope_type)
        loop = asyncio.get_running_loop()
        self._tasks[task_key] = loop.create_task(
            self._idle_worker(task_key, scope_type, scope_id, delay),
            name=f"idle-dream-{task_key}",
        )

    async def _idle_worker(self, task_key: str, scope_type: ScopeType, scope_id: str, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            self._tasks.pop(task_key, None)
            has_pending = (
                bool(self.engine.store.get_buffer(scope_id, scope_type=scope_type))
                or (len(self.engine.store.get_hot_base(scope_id, scope_type=scope_type)) > self.engine.config.max_hot_keys)
                or self.engine.store.has_pending_flags(scope_id, scope_type=scope_type)
            )
            if has_pending:
                await self.engine.dream_compact(scope_id, trigger="idle_timer", scope_type=scope_type)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("Idle dreaming failed for scope=%s:%s", scope_type, scope_id)

    async def dream_all_pending(self, force: bool = False) -> list[dict[str, Any]]:
        if force:
            scopes = self.engine.store.list_all_scopes()
        else:
            scopes = self.engine.store.list_scopes_needing_dream(self.engine.config.max_hot_keys)

        results: list[dict[str, Any]] = []
        for scope_type, scope_id in scopes:
            results.append(
                await self.engine.dream_compact(
                    scope_id,
                    trigger="nightly_batch",
                    force=force,
                    scope_type=scope_type,
                )
            )
        return results

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.engine.wait_background_tasks()
