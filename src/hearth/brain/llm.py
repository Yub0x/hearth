"""Model adapters. Anything that speaks OpenAI-style chat completions with tools works:
DeepSeek, Qwen (DashScope compatible mode), Kimi, or a local vLLM / SGLang server.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import httpx

from ..config import LLMConfig

Message = dict[str, Any]


class LLM(Protocol):
    async def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> tuple[Message, dict[str, Any]]:
        """Return (assistant message, usage)."""
        ...


class OpenAICompatLLM:
    def __init__(self, cfg: LLMConfig | None = None):
        self.cfg = cfg or LLMConfig()
        self._client = httpx.AsyncClient(
            base_url=self.cfg.base_url,
            headers={"Authorization": f"Bearer {self.cfg.api_key}"},
            timeout=self.cfg.timeout_s,
        )

    async def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> tuple[Message, dict[str, Any]]:
        body = {"model": self.cfg.model, "messages": messages, "tools": tools, "temperature": 0}
        r = await self._client.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        # Keep only fields we replay; providers add extras that other providers reject.
        clean: Message = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            clean["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]},
                }
                for tc in msg["tool_calls"]
            ]
        return clean, data.get("usage", {})

    async def aclose(self) -> None:
        await self._client.aclose()


class ScriptedLLM:
    """Deterministic stand-in for tests and the crash-recovery demo.

    ``script`` maps the number of tool results seen so far to the next assistant message,
    so the same script works no matter which worker (or how many) drive the session.
    """

    def __init__(self, script: Callable[[int, list[Message]], Message]):
        self.script = script
        self.calls = 0

    async def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> tuple[Message, dict[str, Any]]:
        self.calls += 1
        n_results = sum(1 for m in messages if m["role"] == "tool")
        return self.script(n_results, messages), {"prompt_tokens": 0, "completion_tokens": 0}


def tool_call(call_id: str, name: str, arguments: str) -> Message:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    }


def final(text: str) -> Message:
    return {"role": "assistant", "content": text}
