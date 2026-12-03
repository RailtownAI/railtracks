"""The deferred-work module on its own: queueing, release, draining and failure reporting.

These tests drive ``_release`` directly, standing in for ``Session.__exit__`` with a patched
session id. The wiring through a real ``Flow`` is covered in ``integration_tests/test_deferred.py``.
"""

import asyncio
import logging
import threading
import time

import pytest
from railtracks import deferred
from railtracks.exceptions import ContextError
from railtracks.observability import Event, configure, configure_writers


class _Collecting:
    def __init__(self):
        self.events: list[Event] = []

    def start(self):
        pass

    def write(self, event: Event):
        self.events.append(event)

    def shutdown(self):
        pass


@pytest.fixture
def writer():
    w = _Collecting()
    configure_writers([w])
    yield w
    configure.reset_for_tests()


@pytest.fixture(autouse=True)
def _no_leftover_state():
    yield
    deferred.drain("flow", timeout=10)
    assert deferred._queued == {}
    assert deferred._pending == {}


@pytest.fixture
def in_session(monkeypatch):
    """Pretend a run with session id ``sess`` is active."""
    monkeypatch.setattr(deferred, "get_session_id", lambda: "sess")
    monkeypatch.setattr(deferred, "is_context_active", lambda: True)


def _types(writer, session_id="sess"):
    return [
        e.event_type
        for e in writer.events
        if e.scope_id == session_id and e.event_type.startswith("deferred.")
    ]


def test_defer_outside_a_run_raises_context_error():
    with pytest.raises(ContextError):
        deferred.defer(print)


def test_defer_rejects_a_non_callable(in_session):
    with pytest.raises(TypeError, match="callable"):
        deferred.defer("not callable")  # type: ignore[arg-type]
    assert deferred._queued == {}


def test_jobs_are_only_queued_until_the_session_releases(in_session):
    ran = []
    deferred.defer(ran.append, 1)

    assert deferred.drain("flow", timeout=0.1) is True
    assert ran == []
    assert len(deferred._queued["sess"]) == 1

    deferred._release("sess", "flow")
    assert deferred.drain("flow", timeout=5) is True
    assert ran == [1]


def test_args_and_kwargs_pass_through_uncopied(in_session):
    seen = []
    payload = threading.Lock()  # not picklable, not copyable

    def job(a, b=None):
        seen.append((a, b))

    deferred.defer(job, payload, b=payload)
    deferred._release("sess", "flow")
    deferred.drain("flow", timeout=5)

    assert seen[0][0] is payload and seen[0][1] is payload


def test_releasing_a_session_with_no_jobs_does_nothing():
    deferred._release("nobody", "flow")
    assert deferred._queued == {}
    assert deferred._pending == {}


def test_a_completed_job_emits_started_then_completed(in_session, writer):
    deferred.defer(lambda: None)
    deferred._release("sess", "flow")
    deferred.drain("flow", timeout=5)

    assert _types(writer) == ["deferred.started", "deferred.completed"]
    completed = writer.events[-1]
    assert completed.scope_type == "session"
    assert completed.payload["duration_seconds"] >= 0
    assert completed.payload["deferred_id"] == writer.events[-2].payload["deferred_id"]


def test_a_failing_job_is_reported_and_logged_not_raised(in_session, writer, caplog):
    def broken():
        raise RuntimeError("heal failed")

    deferred.defer(broken)
    with caplog.at_level(logging.WARNING):
        deferred._release("sess", "flow")
        assert deferred.drain("flow", timeout=5) is True

    assert _types(writer) == ["deferred.started", "deferred.failed"]
    failed = writer.events[-1].payload
    assert failed["exception_name"] == "RuntimeError"
    assert failed["exception_message"] == "heal failed"
    assert "RuntimeError('heal failed')" in caplog.text


def test_the_executor_survives_a_failing_job(in_session):
    ran = []

    def broken():
        raise ValueError("boom")

    for _ in range(deferred._MAX_WORKERS * 2):
        deferred.defer(broken)
    deferred.defer(ran.append, "after")
    deferred._release("sess", "flow")

    assert deferred.drain("flow", timeout=10) is True
    assert ran == ["after"]


def test_an_async_callable_is_run_to_completion(in_session):
    hit = []

    async def job(x):
        await asyncio.sleep(0.05)
        hit.append(x)

    deferred.defer(job, "ok")
    deferred._release("sess", "flow")
    deferred.drain("flow", timeout=5)

    assert hit == ["ok"]


def test_a_failing_async_callable_is_reported(in_session, writer):
    async def job():
        raise KeyError("missing")

    deferred.defer(job)
    deferred._release("sess", "flow")
    deferred.drain("flow", timeout=5)

    assert _types(writer)[-1] == "deferred.failed"


def test_drain_times_out_then_succeeds(in_session):
    deferred.defer(time.sleep, 0.6)
    deferred._release("sess", "flow")

    assert deferred.drain("flow", timeout=0.05) is False
    assert deferred.drain("flow", timeout=10) is True


def test_drain_only_waits_for_its_own_flow(in_session):
    deferred.defer(time.sleep, 0.6)
    deferred._release("sess", "other-flow")

    assert deferred.drain("flow", timeout=0.05) is True
    assert deferred.drain("other-flow", timeout=10) is True


def test_drain_with_nothing_pending_returns_true_immediately():
    start = time.perf_counter()
    assert deferred.drain("flow") is True
    assert deferred.drain("flow") is True
    assert time.perf_counter() - start < 0.5


def test_finished_jobs_are_forgotten_and_empty_buckets_deleted(in_session):
    for _ in range(10):
        deferred.defer(lambda: None)
    deferred._release("sess", "flow")
    deferred.drain("flow", timeout=5)

    # done-callbacks run in the worker thread, just after the future resolves
    deadline = time.time() + 5
    while deferred._pending and time.time() < deadline:
        time.sleep(0.01)
    assert deferred._pending == {}


def test_drain_inside_a_job_is_refused_instead_of_deadlocking(in_session, writer):
    deferred.defer(lambda: deferred.drain("flow"))
    deferred._release("sess", "flow")

    assert deferred.drain("flow", timeout=5) is True
    assert _types(writer)[-1] == "deferred.failed"
    assert "drain cannot be called" in writer.events[-1].payload["exception_message"]


def test_defer_from_many_threads_loses_nothing(monkeypatch):
    sessions = [f"sess-{i}" for i in range(8)]
    current = threading.local()
    monkeypatch.setattr(deferred, "get_session_id", lambda: current.sid)
    monkeypatch.setattr(deferred, "is_context_active", lambda: True)
    counter = []
    lock = threading.Lock()

    def job():
        with lock:
            counter.append(1)

    def worker(sid):
        current.sid = sid
        for _ in range(50):
            deferred.defer(job)

    threads = [threading.Thread(target=worker, args=(s,)) for s in sessions]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for s in sessions:
        deferred._release(s, "flow")

    assert deferred.drain("flow", timeout=30) is True
    assert len(counter) == 8 * 50
