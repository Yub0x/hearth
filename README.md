# Hearth

A self-hosted runtime for always-on agents. Workers are stateless and disposable; the
session lives in a durable event log; tools run in isolated sandboxes. Kill any worker
at any moment and another one resumes the session without repeating side effects.

```
           ┌────────────── brain (stateless workers) ──────────────┐
 claim ──▶ │ replay log → repair interrupted calls → model → tools │ ──▶ append
           └───────────────────────────┬───────────────────────────┘
                                       │ execute(name, args, key)
   session: append-only event log      ▼
   (leases + fencing tokens)     hands: Docker sandboxes from a warm pool
                                 (no network, no caps, cgroup limits)
```

## Guarantees

| Failure | What happens |
| --- | --- |
| Worker killed between model call and tool call | Next worker sees the unanswered tool call in the log and runs it |
| Worker killed **during** a tool call | Write-ahead `tool_started` event marks it; on resume the result is recovered from the sandbox, re-run only if the tool is idempotent, otherwise reported to the model as `unknown` |
| Worker paused, lease taken over, then wakes up | Its writes are rejected by the fencing token (`LeaseLost`) |
| Sandbox lost | Session is bound to a fresh sandbox and the model is told its files are gone |

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                      # Docker tests are skipped until the image exists
```

Crash-recovery demo (no API key, no Docker):

```bash
hearth new "demo job"
hearth worker --hands local --llm demo --lease-ttl 2 &   # kill -9 it mid-run
hearth worker --hands local --llm demo --lease-ttl 2 --once
hearth show <session_id>
```

Real runs use any OpenAI-compatible endpoint and Docker sandboxes:

```bash
cp .env.example .env && set -a && . ./.env && set +a
docker build -t hearth-sandbox:latest sandbox/
hearth new "Create a Python package in /workspace with a failing test, then fix it"
hearth worker --hands docker
```

Set `HEARTH_SANDBOX_RUNTIME=runsc` to run sandboxes under gVisor.

## Layout

```
src/hearth/
  session/   event log, leases, fencing tokens (SQLite WAL)
  brain/     harness loop, context building, model adapters
  hands/     tool contract, Docker sandbox, warm pool, sandbox tools
  worker.py  claim → bind sandbox → wake → release
  cli.py
```

## Roadmap

- [x] Durable session log, stateless harness, crash recovery, sandbox warm pool
- [ ] Issue-reproduction workload, MCP tool servers, egress allowlist, chaos benchmark
- [ ] Temporal memory layer evaluated on LongMemEval
- [ ] Prefix-cache experiments / RL environment from recorded trajectories
