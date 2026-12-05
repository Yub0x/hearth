"""One Docker container per sandbox, driven through the docker CLI.

Isolation defaults: no network, all capabilities dropped, no-new-privileges, cgroup
limits on CPU / memory / pids, non-root user. Set HEARTH_SANDBOX_RUNTIME=runsc to run
under gVisor (user-space kernel) when it is installed.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

from ..config import SandboxConfig

LABEL = "hearth.sandbox=1"


class SandboxError(RuntimeError):
    pass


@dataclass
class ExecResult:
    exit_code: int
    output: str
    timed_out: bool = False


async def _docker(*args: str, timeout: float | None = None) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        "docker", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode or 0, out.decode(errors="replace")


@dataclass
class DockerSandbox:
    container_id: str
    cfg: SandboxConfig
    created_at: float = field(default_factory=time.time)

    @property
    def id(self) -> str:
        return self.container_id[:12]

    @classmethod
    async def create(cls, cfg: SandboxConfig) -> DockerSandbox:
        name = f"hearth-{uuid.uuid4().hex[:10]}"
        code, out = await _docker(
            "run",
            "-d",
            "--name",
            name,
            "--label",
            LABEL,
            "--runtime",
            cfg.runtime,
            "--network",
            cfg.network,
            "--cpus",
            cfg.cpus,
            "--memory",
            cfg.memory,
            "--pids-limit",
            str(cfg.pids_limit),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            cfg.image,
            timeout=60,
        )
        if code != 0:
            raise SandboxError(f"docker run failed: {out.strip()}")
        return cls(out.strip().splitlines()[-1], cfg)

    @classmethod
    async def attach(cls, container_id: str, cfg: SandboxConfig) -> DockerSandbox | None:
        """Re-attach to a sandbox that outlived the worker that created it."""
        code, out = await _docker("inspect", "-f", "{{.State.Running}}", container_id, timeout=10)
        if code != 0 or out.strip() != "true":
            return None
        return cls(container_id, cfg)

    async def exec(self, script: str, timeout_s: float | None = None) -> ExecResult:
        t = timeout_s or self.cfg.exec_timeout_s
        # `timeout` inside the container kills the process tree; the outer wait_for is a backstop.
        argv = ["exec", self.container_id, "timeout", "-k", "2", str(int(t)), "sh", "-c", script]
        try:
            code, out = await _docker(*argv, timeout=t + 10)
        except TimeoutError:
            return ExecResult(124, "", timed_out=True)
        return ExecResult(code, out, timed_out=(code == 124))

    async def destroy(self) -> None:
        await _docker("rm", "-f", self.container_id, timeout=30)


async def reap_orphans() -> int:
    """Remove all hearth sandboxes (e.g. after tests). Returns how many were removed."""
    code, out = await _docker("ps", "-aq", "--filter", f"label={LABEL}", timeout=30)
    ids = out.split() if code == 0 else []
    if ids:
        await _docker("rm", "-f", *ids, timeout=60)
    return len(ids)
