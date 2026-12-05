"""Warm pool: keep ``min_idle`` sandboxes started so a claim skips the cold start.

Sandboxes are never reused across sessions (no state leaks between tasks); a released
sandbox is destroyed and the pool refills in the background.
"""

from __future__ import annotations

import asyncio
import logging
import time

from ..config import SandboxConfig
from .sandbox import DockerSandbox

log = logging.getLogger(__name__)


class WarmPool:
    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg
        self._idle: asyncio.Queue[DockerSandbox] = asyncio.Queue()
        self._refilling = 0
        self._tasks: set[asyncio.Task] = set()
        self.claim_latencies_ms: list[float] = []  # exported to metrics later

    async def start(self) -> None:
        await asyncio.gather(*(self._spawn() for _ in range(self.cfg.min_idle)))

    async def claim(self) -> DockerSandbox:
        t0 = time.perf_counter()
        try:
            sb = self._idle.get_nowait()
        except asyncio.QueueEmpty:
            sb = await DockerSandbox.create(self.cfg)  # cold path
        self.claim_latencies_ms.append((time.perf_counter() - t0) * 1000)
        self._refill()
        return sb

    async def release(self, sb: DockerSandbox) -> None:
        await sb.destroy()

    async def close(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        while not self._idle.empty():
            await self._idle.get_nowait().destroy()

    def _refill(self) -> None:
        deficit = self.cfg.min_idle - self._idle.qsize() - self._refilling
        for _ in range(max(0, deficit)):
            task = asyncio.create_task(self._spawn())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _spawn(self) -> None:
        self._refilling += 1
        try:
            self._idle.put_nowait(await DockerSandbox.create(self.cfg))
        except Exception:  # noqa: BLE001 — pool refill must never crash the worker
            log.exception("warm pool refill failed")
        finally:
            self._refilling -= 1
