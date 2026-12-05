"""The brain: a stateless loop that can be killed at any point and resumed by any worker.

    wake(lease):
        events = log.get_events(session)          # the only state there is
        repair interrupted tool calls              # TOOL_STARTED without TOOL_RESULT
        loop:
            if last model message has unanswered tool calls -> run them
            else if last model message is final            -> DONE
            else                                           -> call the model

Every decision is derived from the log, so re-running ``wake`` after a crash continues
exactly where the log ends. Writes are fenced by the lease token.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from ..config import HarnessConfig
from ..hands.base import Hand, ToolOutput
from ..session import Event, EventKind, EventStore, Lease
from .context import build_messages
from .llm import LLM

log = logging.getLogger(__name__)


class Harness:
    def __init__(self, store: EventStore, llm: LLM, hand: Hand, cfg: HarnessConfig | None = None):
        self.store = store
        self.llm = llm
        self.hand = hand
        self.cfg = cfg or HarnessConfig()

    async def wake(self, lease: Lease) -> str:
        """Drive one session until done/failed. Returns the final status."""
        hb = asyncio.create_task(self._heartbeat(lease))
        try:
            await self._repair_interrupted(lease)
            return await self._loop(lease)
        finally:
            hb.cancel()

    # -- main loop ------------------------------------------------------------
    async def _loop(self, lease: Lease) -> str:
        sid = lease.session_id
        while True:
            events = self.store.get_events(sid)
            steps = sum(1 for e in events if e.kind == EventKind.MODEL_CALL)
            pending = self._unanswered_calls(events)

            if pending:
                for call in pending:
                    await self._run_tool(lease, call)
                continue

            last = events[-1]
            if last.kind in (EventKind.DONE, EventKind.FAILED):  # crashed between append and finish
                status = "done" if last.kind == EventKind.DONE else "failed"
                self.store.finish(lease, status)
                return status
            if last.kind == EventKind.MODEL_CALL and not last.payload["message"].get("tool_calls"):
                self.store.append(lease, EventKind.DONE, {"answer": last.payload["message"].get("content", "")})
                self.store.finish(lease, "done")
                return "done"

            if steps >= self.cfg.max_steps:
                self.store.append(lease, EventKind.FAILED, {"reason": f"step budget {self.cfg.max_steps} exhausted"})
                self.store.finish(lease, "failed")
                return "failed"

            msg, usage = await self.llm.complete(build_messages(events), self.hand.tool_specs())
            self.store.append(lease, EventKind.MODEL_CALL, {"message": msg, "usage": usage})

    async def _run_tool(self, lease: Lease, call: dict[str, Any]) -> None:
        call_id, name = call["id"], call["function"]["name"]
        key = f"{lease.session_id}:{call_id}"
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError as e:
            self._result(lease, key, call_id, ToolOutput(status="error", output=f"invalid JSON arguments: {e}"))
            return
        # Write-ahead: record intent BEFORE side effects, so a crash leaves a trace.
        self.store.append(lease, EventKind.TOOL_STARTED, {"key": key, "call_id": call_id, "name": name, "args": args})
        out = await self.hand.execute(name, args, key)
        self._result(lease, key, call_id, out)

    def _result(self, lease: Lease, key: str, call_id: str, out: ToolOutput) -> None:
        self.store.append(
            lease, EventKind.TOOL_RESULT, {"key": key, "call_id": call_id, "status": out.status, "output": out.output}
        )

    # -- crash recovery -------------------------------------------------------
    async def _repair_interrupted(self, lease: Lease) -> None:
        """Resolve TOOL_STARTED events that have no TOOL_RESULT (the previous worker died mid-call)."""
        events = self.store.get_events(lease.session_id)
        done = {e.payload["key"] for e in events if e.kind == EventKind.TOOL_RESULT}
        dangling = [e for e in events if e.kind == EventKind.TOOL_STARTED and e.payload["key"] not in done]
        if not dangling:
            return
        self.store.append(lease, EventKind.NOTE, {"text": f"resumed; {len(dangling)} interrupted tool call(s)"})
        for e in dangling:
            p = e.payload
            recorded = await self.hand.lookup(p["key"])
            if recorded is not None:
                out, how = recorded, "replayed recorded result"
            elif self.hand.is_idempotent(p["name"]):
                out, how = await self.hand.execute(p["name"], p["args"], p["key"]), "re-executed (idempotent)"
            else:
                out = ToolOutput(
                    status="unknown", output=f"`{p['name']}` may or may not have taken effect; inspect before retrying."
                )
                how = "marked unknown"
            log.info("session %s: call %s %s", lease.session_id, p["call_id"], how)
            self._result(lease, p["key"], p["call_id"], out)

    @staticmethod
    def _unanswered_calls(events: list[Event]) -> list[dict[str, Any]]:
        last_model = next((e for e in reversed(events) if e.kind == EventKind.MODEL_CALL), None)
        if last_model is None:
            return []
        calls = last_model.payload["message"].get("tool_calls") or []
        answered = {e.payload["call_id"] for e in events if e.kind == EventKind.TOOL_RESULT and e.seq > last_model.seq}
        return [c for c in calls if c["id"] not in answered]

    async def _heartbeat(self, lease: Lease) -> None:
        while True:
            await asyncio.sleep(self.cfg.heartbeat_s)
            try:
                self.store.heartbeat(lease, self.cfg.lease_ttl_s)
            except Exception:  # noqa: BLE001 — lease lost; the next append will raise LeaseLost
                log.warning("heartbeat failed for %s", lease.session_id)
                return
