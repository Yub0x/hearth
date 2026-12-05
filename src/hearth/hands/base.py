"""Hands: everything the brain can act through, behind one contract.

    execute(name, args, key) -> ToolOutput

``key`` is an idempotency key ("<session>:<call_id>"). A hand that can recover the
outcome of an interrupted call implements ``lookup(key)``; this is what lets the
harness avoid running a non-idempotent command twice after a worker crash.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel

MAX_OUTPUT_CHARS = 12_000


class ToolOutput(BaseModel):
    status: Literal["ok", "error", "unknown"]
    output: str


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep head and tail; the middle of a long log is rarely what the model needs."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars truncated] ...\n{text[-half:]}"


class Hand(Protocol):
    def tool_specs(self) -> list[dict[str, Any]]:
        """OpenAI-style function tool definitions."""
        ...

    def is_idempotent(self, name: str) -> bool: ...

    async def execute(self, name: str, args: dict[str, Any], key: str) -> ToolOutput: ...

    async def lookup(self, key: str) -> ToolOutput | None:
        """Return the recorded outcome of a call that may have run, or None if unknown."""
        ...
