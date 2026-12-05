"""Workers are cattle: claim a runnable session, wake it, repeat. Kill any of them at
any time; another worker picks the session up once the lease expires."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
from pathlib import Path
from typing import Protocol

from .brain import LLM, Harness
from .config import HarnessConfig, SandboxConfig
from .hands import DockerSandbox, Hand, SandboxHand, WarmPool
from .hands.local import LocalProcessHand
from .session import EventKind, EventStore, Lease, LeaseLost

log = logging.getLogger(__name__)


class HandProvider(Protocol):
    async def acquire(self, store: EventStore, lease: Lease) -> Hand: ...
    async def release(self, session_id: str) -> None: ...


class DockerHandProvider:
    """Binds each session to one sandbox for its whole life, across worker crashes."""

    def __init__(self, pool: WarmPool, cfg: SandboxConfig):
        self.pool, self.cfg = pool, cfg
        self._live: dict[str, DockerSandbox] = {}

    async def acquire(self, store: EventStore, lease: Lease) -> Hand:
        events = store.get_events(lease.session_id)
        bound = next((e for e in reversed(events) if e.kind == EventKind.SANDBOX_BOUND), None)
        sb = await DockerSandbox.attach(bound.payload["sandbox_id"], self.cfg) if bound else None
        if sb is None:
            sb = await self.pool.claim()
            store.append(lease, EventKind.SANDBOX_BOUND, {"sandbox_id": sb.container_id})
            if bound:  # the old sandbox died with its files; the model must know
                store.append(
                    lease,
                    EventKind.NOTE,
                    {
                        "to_model": True,
                        "text": "Your previous sandbox was lost; this is a fresh one. Files you created are gone.",
                    },
                )
        self._live[lease.session_id] = sb
        return SandboxHand(sb)

    async def release(self, session_id: str) -> None:
        sb = self._live.pop(session_id, None)
        if sb:
            await self.pool.release(sb)


class LocalHandProvider:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    async def acquire(self, store: EventStore, lease: Lease) -> Hand:
        return LocalProcessHand(self.root / lease.session_id)

    async def release(self, session_id: str) -> None:
        pass


class Worker:
    def __init__(
        self,
        store: EventStore,
        llm: LLM,
        hands: HandProvider,
        cfg: HarnessConfig | None = None,
        worker_id: str | None = None,
    ):
        self.store, self.llm, self.hands = store, llm, hands
        self.cfg = cfg or HarnessConfig()
        self.id = worker_id or f"{socket.gethostname()}:{os.getpid()}"

    async def run_once(self) -> bool:
        lease = self.store.claim(self.id, self.cfg.lease_ttl_s)
        if lease is None:
            return False
        log.info("worker %s claimed session %s (token %d)", self.id, lease.session_id, lease.token)
        try:
            hand = await self.hands.acquire(self.store, lease)
            status = await Harness(self.store, self.llm, hand, self.cfg).wake(lease)
            log.info("session %s -> %s", lease.session_id, status)
            await self.hands.release(lease.session_id)
        except LeaseLost:
            log.warning("lost lease on %s; another worker owns it now", lease.session_id)
        except Exception:
            log.exception("session %s crashed in-process; releasing lease for retry", lease.session_id)
            self.store.release(lease)
        return True

    async def run_forever(self, poll_s: float = 0.5, exit_when_idle: bool = False) -> None:
        while True:
            if await self.run_once():
                continue
            if exit_when_idle and not self.store.has_runnable():
                return
            await asyncio.sleep(poll_s)
