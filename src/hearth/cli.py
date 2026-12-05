"""hearth CLI.

hearth new "fix the failing test in /workspace/app"
hearth worker --hands docker            # real model + Docker sandboxes
hearth worker --hands local --llm demo  # no API key, no Docker: crash-recovery demo
hearth show <session_id>
hearth ls
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

from .brain.llm import OpenAICompatLLM, ScriptedLLM, final, tool_call
from .config import HarnessConfig, SandboxConfig, db_path
from .hands import WarmPool
from .session import EventStore
from .worker import DockerHandProvider, LocalHandProvider, Worker

DEMO_STEPS = 5


def demo_llm(step_seconds: float = 1.5) -> ScriptedLLM:
    def script(n_results: int, _msgs):
        if n_results < DEMO_STEPS:
            return tool_call(f"call_{n_results}", "slow_step", json.dumps({"step": n_results, "seconds": step_seconds}))
        return final(f"all {DEMO_STEPS} steps done")

    return ScriptedLLM(script)


async def _worker(args: argparse.Namespace) -> None:
    store = EventStore(args.db)
    cfg = HarnessConfig(lease_ttl_s=args.lease_ttl)
    llm = demo_llm(args.step_seconds) if args.llm == "demo" else OpenAICompatLLM()
    pool = None
    if args.hands == "docker":
        scfg = SandboxConfig()
        pool = WarmPool(scfg)
        await pool.start()
        hands = DockerHandProvider(pool, scfg)
    else:
        hands = LocalHandProvider(args.local_root)
    try:
        await Worker(store, llm, hands, cfg).run_forever(exit_when_idle=args.once)
    finally:
        if pool:
            await pool.close()
        if isinstance(llm, OpenAICompatLLM):
            await llm.aclose()


def main() -> None:
    p = argparse.ArgumentParser(prog="hearth")
    p.add_argument("--db", default=db_path())
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    n = sub.add_parser("new", help="create a session")
    n.add_argument("task")

    w = sub.add_parser("worker", help="run a worker")
    w.add_argument("--hands", choices=["docker", "local"], default="docker")
    w.add_argument("--llm", choices=["openai", "demo"], default="openai")
    w.add_argument("--local-root", default=".hearth-local")
    w.add_argument("--lease-ttl", type=float, default=HarnessConfig.lease_ttl_s)
    w.add_argument("--step-seconds", type=float, default=1.5)
    w.add_argument("--once", action="store_true", help="exit once no session is left to run")

    s = sub.add_parser("show", help="print a session's event log")
    s.add_argument("session_id")
    sub.add_parser("ls", help="list sessions")

    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose or args.cmd == "worker" else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    store = EventStore(args.db)
    if args.cmd == "new":
        print(store.create_session(args.task))
    elif args.cmd == "worker":
        asyncio.run(_worker(args))
    elif args.cmd == "show":
        for e in store.get_events(args.session_id):
            print(f"{e.seq:>4} {e.kind:<14} {json.dumps(e.payload, ensure_ascii=False)[:160]}")
    elif args.cmd == "ls":
        for sid, status, _ in store.list_sessions():
            print(sid, status)


if __name__ == "__main__":
    main()
