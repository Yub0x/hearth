"""Durable session log + leases, backed by SQLite in WAL mode.

Concurrency model
-----------------
* A worker must hold a *lease* on a session to write to it.
* Every claim bumps ``lease_token`` (a fencing token). ``append`` checks the token
  inside the same write transaction, so a worker that was presumed dead (e.g. a long
  GC pause, a network partition) cannot write after another worker took over.
* Leases expire; a crashed worker's session becomes claimable after ``ttl``.

Postgres is the production target (``SELECT ... FOR UPDATE SKIP LOCKED``); the
interface is kept small so a second backend is a drop-in.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .events import Event, EventKind

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id            TEXT PRIMARY KEY,
    status        TEXT NOT NULL DEFAULT 'runnable',   -- runnable | done | failed
    lease_owner   TEXT,
    lease_token   INTEGER NOT NULL DEFAULT 0,
    lease_expires REAL NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    seq        INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    payload    TEXT NOT NULL,
    ts         REAL NOT NULL,
    PRIMARY KEY (session_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_sessions_claim ON sessions(status, lease_expires);
"""


class LeaseLost(RuntimeError):
    """Raised when a worker tries to write without holding the current lease."""


@dataclass(frozen=True)
class Lease:
    session_id: str
    owner: str
    token: int


class EventStore:
    def __init__(self, path: str):
        self.path = path
        with self._conn() as c:
            c.executescript(SCHEMA)

    # -- plumbing -----------------------------------------------------------
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")  # an acknowledged append survives power loss
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise

    # -- sessions -----------------------------------------------------------
    def create_session(self, task: str) -> str:
        sid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._write() as c:
            c.execute("INSERT INTO sessions(id, created_at) VALUES (?, ?)", (sid, now))
            c.execute(
                "INSERT INTO events(session_id, seq, kind, payload, ts) VALUES (?, 0, ?, ?, ?)",
                (sid, EventKind.USER_MSG, json.dumps({"text": task}), now),
            )
        return sid

    def claim(self, owner: str, ttl: float, session_id: str | None = None) -> Lease | None:
        """Atomically take the lease on one runnable session whose lease has expired."""
        now = time.time()
        with self._write() as c:
            q = "SELECT id, lease_token FROM sessions WHERE status='runnable' AND lease_expires < ?"
            args: list[Any] = [now]
            if session_id:
                q += " AND id = ?"
                args.append(session_id)
            row = c.execute(q + " ORDER BY created_at LIMIT 1", args).fetchone()
            if row is None:
                return None
            sid, token = row[0], row[1] + 1
            c.execute(
                "UPDATE sessions SET lease_owner=?, lease_token=?, lease_expires=? WHERE id=?",
                (owner, token, now + ttl, sid),
            )
        return Lease(sid, owner, token)

    def heartbeat(self, lease: Lease, ttl: float) -> None:
        with self._write() as c:
            self._check(c, lease)
            c.execute("UPDATE sessions SET lease_expires=? WHERE id=?", (time.time() + ttl, lease.session_id))

    def release(self, lease: Lease) -> None:
        with self._write() as c:
            c.execute(
                "UPDATE sessions SET lease_owner=NULL, lease_expires=0 WHERE id=? AND lease_token=?",
                (lease.session_id, lease.token),
            )

    def finish(self, lease: Lease, status: str) -> None:
        assert status in ("done", "failed")
        with self._write() as c:
            self._check(c, lease)
            c.execute(
                "UPDATE sessions SET status=?, lease_owner=NULL, lease_expires=0 WHERE id=?",
                (status, lease.session_id),
            )

    def status(self, session_id: str) -> str:
        with self._conn() as c:
            row = c.execute("SELECT status FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise KeyError(session_id)
        return row[0]

    def has_runnable(self) -> bool:
        """True if any session still needs work, including ones leased by other workers."""
        with self._conn() as c:
            return c.execute("SELECT 1 FROM sessions WHERE status='runnable' LIMIT 1").fetchone() is not None

    def list_sessions(self) -> list[tuple[str, str, float]]:
        with self._conn() as c:
            return c.execute("SELECT id, status, created_at FROM sessions ORDER BY created_at").fetchall()

    # -- events -------------------------------------------------------------
    def append(self, lease: Lease, kind: EventKind, payload: dict[str, Any]) -> int:
        with self._write() as c:
            self._check(c, lease)
            (seq,) = c.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM events WHERE session_id=?", (lease.session_id,)
            ).fetchone()
            c.execute(
                "INSERT INTO events(session_id, seq, kind, payload, ts) VALUES (?, ?, ?, ?, ?)",
                (lease.session_id, seq, kind, json.dumps(payload, ensure_ascii=False), time.time()),
            )
        return seq

    def get_events(self, session_id: str, start: int = 0, end: int | None = None) -> list[Event]:
        """Page through history without loading everything into the context window."""
        q = "SELECT seq, kind, payload, ts FROM events WHERE session_id=? AND seq >= ?"
        args: list[Any] = [session_id, start]
        if end is not None:
            q += " AND seq < ?"
            args.append(end)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY seq", args).fetchall()
        return [Event(session_id=session_id, seq=s, kind=k, payload=json.loads(p), ts=t) for s, k, p, t in rows]

    @staticmethod
    def _check(c: sqlite3.Connection, lease: Lease) -> None:
        row = c.execute("SELECT lease_token FROM sessions WHERE id=?", (lease.session_id,)).fetchone()
        if row is None or row[0] != lease.token:
            raise LeaseLost(f"session {lease.session_id}: lease token {lease.token} is stale")
