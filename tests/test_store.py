import time

import pytest

from hearth.session import EventKind, LeaseLost


def test_create_session_writes_user_message(store):
    sid = store.create_session("hello")
    [event] = store.get_events(sid)
    assert event.kind == EventKind.USER_MSG
    assert event.payload == {"text": "hello"}


def test_only_one_worker_can_claim(store):
    store.create_session("t")
    assert store.claim("a", ttl=10) is not None
    assert store.claim("b", ttl=10) is None


def test_expired_lease_can_be_reclaimed(store):
    store.create_session("t")
    first = store.claim("a", ttl=0.05)
    time.sleep(0.1)
    second = store.claim("b", ttl=10)
    assert second is not None
    assert second.token == first.token + 1


def test_stale_lease_is_fenced_off(store):
    store.create_session("t")
    stale = store.claim("a", ttl=0.05)
    time.sleep(0.1)
    fresh = store.claim("b", ttl=10)
    with pytest.raises(LeaseLost):
        store.append(stale, EventKind.NOTE, {"text": "zombie write"})
    store.append(fresh, EventKind.NOTE, {"text": "ok"})


def test_events_are_sequential_and_pageable(store):
    sid = store.create_session("t")
    lease = store.claim("a", ttl=10)
    for i in range(5):
        store.append(lease, EventKind.NOTE, {"i": i})
    assert [e.seq for e in store.get_events(sid)] == list(range(6))
    assert [e.seq for e in store.get_events(sid, start=2, end=4)] == [2, 3]


def test_finished_session_is_not_claimable(store):
    store.create_session("t")
    lease = store.claim("a", ttl=10)
    store.finish(lease, "done")
    store.release(lease)
    assert store.claim("b", ttl=10) is None
