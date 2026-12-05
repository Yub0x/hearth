"""Sandbox-backed tools: bash, read_file, write_file.

Every bash call writes its output and exit code to /var/hearth/results/<key>.* inside
the sandbox, with the exit code file renamed into place last. After a worker crash
the harness asks ``lookup(key)``: if the rc file exists, the command finished and its
recorded output is replayed instead of running the command a second time.
"""

from __future__ import annotations

import asyncio
import base64
import re
import shlex
from typing import Any

from .base import ToolOutput, truncate
from .sandbox import DockerSandbox

RESULTS = "/var/hearth/results"
_SAFE_KEY = re.compile(r"[^A-Za-z0-9_.-]")

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a shell command in the sandbox (cwd /workspace, no network). "
                "Returns combined stdout/stderr and exit code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer", "description": "default 60"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the sandbox.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text file in the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
]

IDEMPOTENT = {"read_file", "write_file"}


class SandboxHand:
    def __init__(self, sandbox: DockerSandbox):
        self.sandbox = sandbox

    def tool_specs(self) -> list[dict[str, Any]]:
        return TOOL_SPECS

    def is_idempotent(self, name: str) -> bool:
        return name in IDEMPOTENT

    async def execute(self, name: str, args: dict[str, Any], key: str) -> ToolOutput:
        try:
            if name == "bash":
                return await self._bash(args["command"], int(args.get("timeout_s", 60)), key)
            if name == "read_file":
                r = await self.sandbox.exec(f"cat -- {shlex.quote(args['path'])}")
                return ToolOutput(status="ok" if r.exit_code == 0 else "error", output=truncate(r.output))
            if name == "write_file":
                data = base64.b64encode(args["content"].encode()).decode()
                path = shlex.quote(args["path"])
                r = await self.sandbox.exec(f'mkdir -p "$(dirname {path})" && echo {data} | base64 -d > {path}')
                return ToolOutput(status="ok" if r.exit_code == 0 else "error", output=r.output or "written")
        except KeyError as e:
            return ToolOutput(status="error", output=f"missing argument: {e}")
        return ToolOutput(status="error", output=f"unknown tool: {name}")

    async def lookup(self, key: str, wait_s: float = 60.0) -> ToolOutput | None:
        """Recover an interrupted bash call.

        ``docker exec`` keeps running after the client (our worker) dies, so a command
        may still be in flight: .out exists but .rc does not. Wait for it to finish.
        """
        k = _SAFE_KEY.sub("_", key)
        deadline = asyncio.get_running_loop().time() + wait_s
        while True:
            r = await self.sandbox.exec(
                f"if [ -f {RESULTS}/{k}.rc ]; then echo DONE; cat {RESULTS}/{k}.rc {RESULTS}/{k}.out; "
                f"elif [ -f {RESULTS}/{k}.out ]; then echo RUNNING; else echo ABSENT; fi"
            )
            state, _, rest = r.output.partition("\n")
            if r.exit_code != 0 or state == "ABSENT":
                return None
            if state == "DONE":
                rc, _, out = rest.partition("\n")
                return self._format(int(rc.strip() or 1), out)
            if asyncio.get_running_loop().time() > deadline:
                return None
            await asyncio.sleep(0.5)

    async def _bash(self, command: str, timeout_s: int, key: str) -> ToolOutput:
        k = _SAFE_KEY.sub("_", key)
        out, rc = f"{RESULTS}/{k}.out", f"{RESULTS}/{k}.rc"
        script = f"( {command} ) > {out} 2>&1; echo $? > {rc}.tmp && mv {rc}.tmp {rc}; cat {out}; exit $(cat {rc})"
        r = await self.sandbox.exec(script, timeout_s=timeout_s)
        if r.timed_out:
            return ToolOutput(status="error", output=f"[timed out after {timeout_s}s]\n{truncate(r.output)}")
        return self._format(r.exit_code, r.output)

    @staticmethod
    def _format(rc: int, output: str) -> ToolOutput:
        return ToolOutput(status="ok" if rc == 0 else "error", output=f"[exit {rc}]\n{truncate(output)}")
