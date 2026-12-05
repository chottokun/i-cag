from __future__ import annotations

import asyncio
import logging
from typing import Any

from .memory import MemoryEngine
from .store import sanitize_user_id

logger = logging.getLogger(__name__)


class DreamScheduler:
    """Manages per-user debounce idle timers and nightly batch Dreaming."""

    def __init__(self, engine: MemoryEngine) -> None:
        self.engine = engine
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.engine.bind_scheduler_callbacks(
            on_schedule_idle=self.schedule_idle,
            on_cancel_idle=self.cancel_idle,
        )

    def cancel_idle(self, user_id: str) -> None:
        uid = sanitize_user_id(user_id)
        task = self._tasks.pop(uid, None)
        if task is not None and not task.done():
            task.cancel()

    def schedule_idle(self, user_id: str) -> None:
        delay = self.engine.config.idle_dream_sec
        if delay <= 0:
            return
        uid = sanitize_user_id(user_id)
        self.cancel_idle(uid)
        loop = asyncio.get_running_loop()
        self._tasks[uid] = loop.create_task(self._idle_worker(uid, delay), name=f"idle-dream-{uid}")

    async def _idle_worker(self, uid: str, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            self._tasks.pop(uid, None)
            has_pending = (
                bool(self.engine.store.get_buffer(uid))
                or (len(self.engine.store.get_hot_base(uid)) > self.engine.config.max_hot_keys)
                or self.engine.store.has_pending_flags(uid)
            )
            if has_pending:
                await self.engine.dream_compact(uid, trigger="idle_timer")
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("Idle dreaming failed for user=%s", uid)

    async def dream_all_pending(self, force: bool = False) -> list[dict[str, Any]]:
        if force:
            users = self.engine.store.list_all_users()
        else:
            users = self.engine.store.list_users_needing_dream(self.engine.config.max_hot_keys)

        results: list[dict[str, Any]] = []
        for uid in users:
            results.append(await self.engine.dream_compact(uid, trigger="nightly_batch", force=force))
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
