"""The session is an append-only event log that lives outside the context window.

Everything the brain needs to resume lives here; workers hold no state of their own.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class EventKind(StrEnum):
    USER_MSG = "user_msg"  # {"text": str}
    MODEL_CALL = "model_call"  # {"message": <assistant message>, "usage": {...}}
    TOOL_STARTED = "tool_started"  # {"key", "call_id", "name", "args"} — written BEFORE execution
    TOOL_RESULT = "tool_result"  # {"key", "call_id", "output", "status": ok|error|unknown}
    SANDBOX_BOUND = "sandbox_bound"  # {"sandbox_id"}
    NOTE = "note"  # harness-level annotations (e.g. resumed after crash)
    DONE = "done"  # {"answer": str}
    FAILED = "failed"  # {"reason": str}


class Event(BaseModel):
    session_id: str
    seq: int
    kind: EventKind
    payload: dict[str, Any]
    ts: float
