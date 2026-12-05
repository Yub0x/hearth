from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = field(default_factory=lambda: _env("HEARTH_LLM_BASE_URL", "https://api.deepseek.com/v1"))
    model: str = field(default_factory=lambda: _env("HEARTH_LLM_MODEL", "deepseek-chat"))
    api_key: str = field(default_factory=lambda: _env("HEARTH_LLM_API_KEY", ""))
    timeout_s: float = 120.0


@dataclass(frozen=True)
class SandboxConfig:
    image: str = field(default_factory=lambda: _env("HEARTH_SANDBOX_IMAGE", "hearth-sandbox:latest"))
    runtime: str = field(default_factory=lambda: _env("HEARTH_SANDBOX_RUNTIME", "runc"))
    cpus: str = "1.0"
    memory: str = "512m"
    pids_limit: int = 256
    network: str = "none"  # default-deny egress; an allowlist proxy comes in week 2
    exec_timeout_s: float = 60.0
    min_idle: int = field(default_factory=lambda: int(_env("HEARTH_POOL_MIN_IDLE", "2")))


@dataclass(frozen=True)
class HarnessConfig:
    max_steps: int = 30
    lease_ttl_s: float = 10.0

    @property
    def heartbeat_s(self) -> float:
        # Renew well before expiry so one slow heartbeat does not lose the lease.
        return self.lease_ttl_s / 3


def db_path() -> str:
    return _env("HEARTH_DB", "hearth.db")
