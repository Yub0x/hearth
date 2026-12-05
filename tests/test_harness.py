import json

from hearth.brain import Harness, ScriptedLLM
from hearth.brain.llm import final, tool_call
from hearth.config import HarnessConfig
from hearth.hands.base import ToolOutput
from hearth.hands.local import LocalProcessHand
from hearth.session import EventKind


def steps_then_done(n_steps: int, seconds: float = 0.0) -> ScriptedLLM:
    def script(n_results, _messages):
        if n_results < n_steps:
            return tool_call(f"call_{n_results}", "slow_step", json.dumps({"step": n_results, "seconds": seconds}))
        return final("done")

    return ScriptedLLM(script)


async def test_runs_tools_then_finishes(store, tmp_path):
    sid = store.create_session("do three steps")
    hand = LocalProcessHand(tmp_path / "hand")
    lease = store.claim("w", ttl=10)

    status = await Harness(store, steps_then_done(3), hand).wake(lease)

    assert status == "done"
    assert store.status(sid) == "done"
    assert len(hand.ledger()) == 3
    kinds = [e.kind for e in store.get_events(sid)]
    assert kinds.count(EventKind.TOOL_STARTED) == kinds.count(EventKind.TOOL_RESULT) == 3


async def test_step_budget_fails_session(store, tmp_path):
    sid = store.create_session("never ends")
    lease = store.claim("w", ttl=10)
    harness = Harness(store, steps_then_done(100), LocalProcessHand(tmp_path), HarnessConfig(max_steps=2))

    assert await harness.wake(lease) == "failed"
    assert store.status(sid) == "failed"


class RecordingHand(LocalProcessHand):
    """Simulates a crash: the call ran (result recorded) but its TOOL_RESULT never reached the log."""

    def __init__(self, root, recorded: ToolOutput | None, idempotent: bool):
        super().__init__(root)
        self.recorded, self.idempotent, self.executions = recorded, idempotent, 0

    def is_idempotent(self, name):
        return self.idempotent

    async def lookup(self, key, wait_s=0):
        return self.recorded

    async def execute(self, name, args, key):
        self.executions += 1
        return ToolOutput(status="ok", output="executed")


def _crash_after_tool_started(store):
    sid = store.create_session("t")
    lease = store.claim("dead-worker", ttl=10)
    store.append(lease, EventKind.MODEL_CALL, {"message": tool_call("c0", "slow_step", "{}"), "usage": {}})
    store.append(lease, EventKind.TOOL_STARTED, {"key": f"{sid}:c0", "call_id": "c0", "name": "slow_step", "args": {}})
    store.release(lease)
    return sid


async def _resume(store, hand):
    lease = store.claim("new-worker", ttl=10)
    await Harness(store, steps_then_done(1), hand).wake(lease)


def _result_for(store, sid, call_id):
    return next(e for e in store.get_events(sid) if e.kind == EventKind.TOOL_RESULT and e.payload["call_id"] == call_id)


async def test_recovery_replays_recorded_result(store, tmp_path):
    sid = _crash_after_tool_started(store)
    hand = RecordingHand(tmp_path, ToolOutput(status="ok", output="from sandbox"), idempotent=False)
    await _resume(store, hand)
    assert hand.executions == 0
    assert _result_for(store, sid, "c0").payload["output"] == "from sandbox"


async def test_recovery_reruns_idempotent_tool(store, tmp_path):
    sid = _crash_after_tool_started(store)
    hand = RecordingHand(tmp_path, None, idempotent=True)
    await _resume(store, hand)
    assert hand.executions == 1
    assert _result_for(store, sid, "c0").payload["status"] == "ok"


async def test_recovery_marks_unsafe_call_unknown(store, tmp_path):
    sid = _crash_after_tool_started(store)
    hand = RecordingHand(tmp_path, None, idempotent=False)
    await _resume(store, hand)
    assert hand.executions == 0
    assert _result_for(store, sid, "c0").payload["status"] == "unknown"
