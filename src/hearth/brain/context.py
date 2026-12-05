"""Turn the event log into model messages.

Rules (context engineering, KV-cache friendly):
* The system prompt is a constant: no timestamps, no session ids, no per-run values,
  so the prefix is byte-identical across turns and sessions.
* Context is append-only: earlier messages are never rewritten, so each turn's prompt
  extends the previous one and the server's prefix cache stays valid.
* Tool results are rendered deterministically from the log.
Compression (summaries of old turns) is a week-3 concern; when it lands it must keep
the prefix stable and stay recoverable via get_events().
"""

from __future__ import annotations

from ..session.events import Event, EventKind
from .llm import Message

SYSTEM_PROMPT = """You are Hearth, an autonomous engineering agent.
You act only through the provided tools, inside an isolated Linux sandbox with no network.
Work step by step: inspect before you change, run tests to verify, and keep outputs short.
If a tool result says the outcome is unknown (the previous worker crashed mid-call),
check the sandbox state before repeating any action that is not safe to repeat.
When the task is complete, reply with a concise final answer and no tool calls."""


def build_messages(events: list[Event]) -> list[Message]:
    msgs: list[Message] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for e in events:
        if e.kind == EventKind.USER_MSG:
            msgs.append({"role": "user", "content": e.payload["text"]})
        elif e.kind == EventKind.MODEL_CALL:
            msgs.append(e.payload["message"])
        elif e.kind == EventKind.TOOL_RESULT:
            body = e.payload["output"]
            if e.payload["status"] == "unknown":
                body = "[outcome unknown: worker crashed during this call]\n" + body
            msgs.append({"role": "tool", "tool_call_id": e.payload["call_id"], "content": body})
        elif e.kind == EventKind.NOTE and e.payload.get("to_model"):
            msgs.append({"role": "user", "content": f"[runtime] {e.payload['text']}"})
    return msgs
