"""A process-backed hand for tests and the crash-recovery demo. NOT a sandbox.

It mirrors SandboxHand's durability contract with files on the host:
* work runs in a detached child process (new session), so it survives a ``kill -9``
  of the worker — just like ``docker exec`` keeps running when the docker client dies;
* the child writes ``<key>.out`` first and renames ``<key>.rc`` into place last;
* every real execution appends one line to ``ledger.txt``, so duplicates are countable.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

from .base import ToolOutput

_SAFE_KEY = re.compile(r"[^A-Za-z0-9_.-]")

_CHILD = r"""
import json, os, sys, time
key, args, root = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
out, rc = f"{root}/{key}.out", f"{root}/{key}.rc"
open(out, "w").close()
time.sleep(float(args.get("seconds", 1)))
with open(f"{root}/ledger.txt", "a") as f:
    f.write(f"{key} step={args.get('step')}\n")
with open(out, "w") as f:
    f.write(f"step {args.get('step')} finished")
with open(rc + ".tmp", "w") as f:
    f.write("0")
os.replace(rc + ".tmp", rc)
"""

SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "slow_step",
            "description": "Perform one slow, NON-idempotent step of a job (appends to a ledger).",
            "parameters": {
                "type": "object",
                "properties": {"step": {"type": "integer"}, "seconds": {"type": "number"}},
                "required": ["step"],
            },
        },
    }
]


class LocalProcessHand:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def tool_specs(self) -> list[dict[str, Any]]:
        return SPECS

    def is_idempotent(self, name: str) -> bool:
        return False

    async def execute(self, name: str, args: dict[str, Any], key: str) -> ToolOutput:
        if name != "slow_step":
            return ToolOutput(status="error", output=f"unknown tool: {name}")
        k = _SAFE_KEY.sub("_", key)
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", _CHILD, k, json.dumps(args), str(self.root), start_new_session=True
        )
        await proc.wait()
        return await self.lookup(key, wait_s=0) or ToolOutput(status="error", output="step failed")

    async def lookup(self, key: str, wait_s: float = 30.0) -> ToolOutput | None:
        k = _SAFE_KEY.sub("_", key)
        out, rc = self.root / f"{k}.out", self.root / f"{k}.rc"
        deadline = asyncio.get_running_loop().time() + wait_s
        while True:
            if rc.exists():
                return ToolOutput(status="ok" if rc.read_text() == "0" else "error", output=out.read_text())
            if not out.exists() or asyncio.get_running_loop().time() > deadline:
                return None
            await asyncio.sleep(0.2)

    def ledger(self) -> list[str]:
        f = self.root / "ledger.txt"
        return f.read_text().splitlines() if f.exists() else []
