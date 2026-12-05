"""End-to-end: kill -9 a worker mid-tool-call, start another, check the job finishes
with every non-idempotent step executed exactly once."""

import os
import signal
import subprocess
import sys
import time

from hearth.cli import DEMO_STEPS
from hearth.session import EventKind, EventStore


def _worker(db, root, *extra):
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "hearth.cli",
            "--db",
            db,
            "worker",
            "--hands",
            "local",
            "--llm",
            "demo",
            "--local-root",
            root,
            "--lease-ttl",
            "1",
            "--step-seconds",
            "0.6",
            *extra,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _wait_for_inflight_call(store, sid, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        events = store.get_events(sid)
        started = [e for e in events if e.kind == EventKind.TOOL_STARTED]
        finished = {e.payload["key"] for e in events if e.kind == EventKind.TOOL_RESULT}
        if len(started) >= 2 and started[-1].payload["key"] not in finished:
            return
        time.sleep(0.05)
    raise TimeoutError("worker never reached an in-flight tool call")


def test_kill_dash_nine_mid_call(tmp_path):
    db, root = str(tmp_path / "hearth.db"), str(tmp_path / "local")
    store = EventStore(db)
    sid = store.create_session("demo job")

    first = _worker(db, root)
    _wait_for_inflight_call(store, sid)
    os.kill(first.pid, signal.SIGKILL)
    first.wait()

    second = _worker(db, root, "--once")
    assert second.wait(timeout=60) == 0

    assert store.status(sid) == "done"
    ledger = (tmp_path / "local" / sid / "ledger.txt").read_text().splitlines()
    assert len(ledger) == DEMO_STEPS
    assert len(set(ledger)) == DEMO_STEPS  # no step ran twice
