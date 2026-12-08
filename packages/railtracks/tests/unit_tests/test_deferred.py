"""The deferred-work module on its own: queueing, release, draining and failure reporting.

These tests drive ``_release`` directly, standing in for ``Session.__exit__`` with a patched
session id. The wiring through a real ``Flow`` is covered in ``integration_tests/test_deferred.py``.
"""

import asyncio
import functools
import json
import logging
import threading
import time

import pytest
from railtracks import deferred
from railtracks.exceptions import ContextError
from railtracks.observability import (
    Event,
    JsonlWriter,
    configure,
    configure_writers,
)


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
    assert deferred.drain(timeout=10) is True
    assert deferred._queued == {}
    deferred._reset()


@pytest.fixture
def in_session(monkeypatch):
    """Pretend a run with session id ``sess`` is active, called from node ``node-1``."""
    monkeypatch.setattr(deferred, "get_session_id", lambda: "sess")
    monkeypatch.setattr(deferred, "is_context_active", lambda: True)
    monkeypatch.setattr(deferred, "get_parent_id", lambda: "node-1")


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

    assert deferred.drain(timeout=0.1) is True
    assert ran == []
    assert len(deferred._queued["sess"]) == 1

    deferred._release("sess")
    assert deferred.drain(timeout=5) is True
    assert ran == [1]


def test_args_and_kwargs_pass_through_uncopied(in_session):
    seen = []
    payload = threading.Lock()  # not picklable, not copyable

    def job(a, b=None):
        seen.append((a, b))

    deferred.defer(job, payload, b=payload)
    deferred._release("sess")
    deferred.drain(timeout=5)

    assert seen[0][0] is payload and seen[0][1] is payload


def test_releasing_a_session_with_no_jobs_does_nothing():
    deferred._release("nobody")
    assert deferred._queued == {}
    assert deferred._pool is None


def test_a_completed_job_emits_started_then_completed(in_session, writer):
    deferred.defer(lambda: None)
    deferred._release("sess")
    deferred.drain(timeout=5)

    assert _types(writer) == ["deferred.started", "deferred.completed"]
    completed = writer.events[-1]
    assert completed.scope_type == "session"
    assert completed.payload["duration_seconds"] >= 0
    assert completed.payload["deferred_id"] == writer.events[-2].payload["deferred_id"]


def test_every_event_carries_the_node_that_deferred_the_job(in_session, writer):
    def broken():
        raise RuntimeError("boom")

    deferred.defer(lambda: None)
    deferred.defer(broken)
    deferred._release("sess")
    deferred.drain(timeout=5)

    assert len(writer.events) == 4
    assert {e.payload["node_id"] for e in writer.events} == {"node-1"}


def test_the_node_id_is_read_when_deferring_not_when_the_job_runs(
    in_session, writer, monkeypatch
):
    deferred.defer(lambda: None)
    monkeypatch.setattr(deferred, "get_parent_id", lambda: "a-later-node")
    deferred._release("sess")
    deferred.drain(timeout=5)

    assert {e.payload["node_id"] for e in writer.events} == {"node-1"}


def test_a_failure_to_read_the_node_id_queues_nothing(in_session, monkeypatch):
    def no_scope():
        raise ContextError(message="no scope")

    monkeypatch.setattr(deferred, "get_parent_id", no_scope)
    with pytest.raises(ContextError):
        deferred.defer(print)
    assert deferred._queued == {}


def test_a_failing_job_is_reported_and_logged_not_raised(in_session, writer, caplog):
    def broken():
        raise RuntimeError("heal failed")

    deferred.defer(broken)
    with caplog.at_level(logging.WARNING):
        deferred._release("sess")
        assert deferred.drain(timeout=5) is True

    assert _types(writer) == ["deferred.started", "deferred.failure"]
    failed = writer.events[-1].payload
    assert failed["exception_name"] == "RuntimeError"
    assert failed["exception_message"] == "heal failed"
    assert "RuntimeError('heal failed')" in caplog.text


def test_the_executor_survives_a_failing_job(in_session):
    ran = []

    def broken():
        raise ValueError("boom")

    for _ in range(deferred._DEFAULT_MAX_WORKERS * 2):
        deferred.defer(broken)
    deferred.defer(ran.append, "after")
    deferred._release("sess")

    assert deferred.drain(timeout=10) is True
    assert ran == ["after"]


def test_an_async_callable_is_run_to_completion(in_session):
    hit = []

    async def job(x):
        await asyncio.sleep(0.05)
        hit.append(x)

    deferred.defer(job, "ok")
    deferred._release("sess")
    deferred.drain(timeout=5)

    assert hit == ["ok"]


def test_a_failing_async_callable_is_reported(in_session, writer):
    async def job():
        raise KeyError("missing")

    deferred.defer(job)
    deferred._release("sess")
    deferred.drain(timeout=5)

    assert _types(writer)[-1] == "deferred.failure"


def test_drain_times_out_then_succeeds(in_session):
    deferred.defer(time.sleep, 0.6)
    deferred._release("sess")

    assert deferred.drain(timeout=0.05) is False
    assert deferred.drain(timeout=10) is True


def test_drain_with_nothing_pending_returns_true_immediately():
    start = time.perf_counter()
    assert deferred.drain() is True
    assert deferred.drain() is True
    assert time.perf_counter() - start < 0.5


def test_finished_jobs_leave_nothing_outstanding(in_session):
    for _ in range(10):
        deferred.defer(lambda: None)
    deferred._release("sess")

    assert deferred.drain(timeout=5) is True
    assert deferred._pool is not None and deferred._pool.outstanding == 0


def test_drain_inside_a_job_is_refused_instead_of_deadlocking(in_session, writer):
    deferred.defer(lambda: deferred.drain())
    deferred._release("sess")

    assert deferred.drain(timeout=5) is True
    assert _types(writer)[-1] == "deferred.failure"
    assert "drain cannot be called" in writer.events[-1].payload["exception_message"]


def test_defer_from_many_threads_loses_nothing(monkeypatch):
    sessions = [f"sess-{i}" for i in range(8)]
    current = threading.local()
    monkeypatch.setattr(deferred, "get_session_id", lambda: current.sid)
    monkeypatch.setattr(deferred, "is_context_active", lambda: True)
    monkeypatch.setattr(deferred, "get_parent_id", lambda: None)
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
        deferred._release(s)

    assert deferred.drain(timeout=30) is True
    assert len(counter) == 8 * 50


def _job(*args, **kwargs):
    pass


class _CallableInstance:
    def __call__(self):
        pass

    def method(self):
        pass


@pytest.mark.parametrize(
    "make, expected",
    [
        (lambda: _job, "_job"),
        (lambda: functools.partial(_job, api_key="sk-secret"), "_job"),
        (
            lambda: functools.partial(
                functools.partial(_job, "sk-secret"), token="sk-secret"
            ),
            "_job",
        ),
        (lambda: _CallableInstance(), "_CallableInstance"),
        (lambda: _CallableInstance().method, "_CallableInstance.method"),
        (lambda: lambda: None, "<lambda>"),
        (
            lambda: functools.partial(_CallableInstance(), "sk-secret"),
            "_CallableInstance",
        ),
    ],
)
def test_job_names_never_leak_arguments(make, expected):
    name = deferred._name_of(make())

    assert name.endswith(expected)
    assert "sk-secret" not in name
    assert "0x" not in name


def test_the_event_and_log_name_of_a_partial_has_no_secret(in_session, writer, caplog):
    def broken(api_key):
        raise RuntimeError("boom")

    deferred.defer(functools.partial(broken, api_key="sk-secret"))
    with caplog.at_level(logging.WARNING):
        deferred._release("sess")
        deferred.drain(timeout=5)

    assert all("sk-secret" not in str(e.payload) for e in writer.events)
    assert "sk-secret" not in caplog.text
    assert writer.events[0].payload["name"].endswith("broken")


def test_defer_racing_the_end_of_a_session_never_strands_a_job(monkeypatch):
    monkeypatch.setenv(deferred.MAX_PENDING_ENV, "10000000")
    open_ = threading.Event()
    open_.set()
    monkeypatch.setattr(deferred, "get_session_id", lambda: "sess")
    monkeypatch.setattr(deferred, "is_context_active", open_.is_set)
    monkeypatch.setattr(deferred, "get_parent_id", lambda: None)
    ran, accepted, rejected = [], [], []

    def caller():
        i = 0
        while True:
            i += 1
            try:
                deferred.defer(ran.append, i)
            except ContextError:
                rejected.append(i)
                return
            accepted.append(i)
            time.sleep(0.0002)

    threads = [threading.Thread(target=caller) for _ in range(8)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    # what Session.__exit__ does: stop the publisher, then release the queue
    open_.clear()
    deferred._release("sess")
    for t in threads:
        t.join()

    assert deferred.drain(timeout=30) is True
    assert deferred._queued == {}
    assert len(rejected) == len(threads)
    assert sorted(ran) == sorted(accepted)


@pytest.fixture
def fresh_pool(monkeypatch):
    """A pool that reads the environment again when its first job is released."""
    for name in (
        deferred.MAX_WORKERS_ENV,
        deferred.MAX_PENDING_ENV,
        deferred.EXIT_TIMEOUT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    deferred._reset()
    yield monkeypatch
    deferred._reset()


def _failures(writer):
    return [e for e in writer.events if e.event_type == "deferred.failure"]


def test_the_pool_defaults(fresh_pool):
    pool = deferred._get_pool()

    assert (pool.max_workers, pool.max_pending, pool.exit_timeout) == (4, 1000, 30.0)


@pytest.mark.parametrize(
    "env, value, attribute, expected",
    [
        (deferred.MAX_WORKERS_ENV, "1", "max_workers", 1),
        (deferred.MAX_WORKERS_ENV, " 7 ", "max_workers", 7),
        (deferred.MAX_PENDING_ENV, "1", "max_pending", 1),
        (deferred.MAX_PENDING_ENV, "25", "max_pending", 25),
        (deferred.EXIT_TIMEOUT_ENV, "0", "exit_timeout", 0.0),
        (deferred.EXIT_TIMEOUT_ENV, "2.5", "exit_timeout", 2.5),
    ],
)
def test_valid_environment_values_are_used(fresh_pool, env, value, attribute, expected):
    fresh_pool.setenv(env, value)

    assert getattr(deferred._get_pool(), attribute) == expected


@pytest.mark.parametrize(
    "env, value, attribute, default",
    [
        (deferred.MAX_WORKERS_ENV, "0", "max_workers", 4),
        (deferred.MAX_WORKERS_ENV, "-3", "max_workers", 4),
        (deferred.MAX_WORKERS_ENV, "many", "max_workers", 4),
        (deferred.MAX_WORKERS_ENV, "1.5", "max_workers", 4),
        (deferred.MAX_PENDING_ENV, "0", "max_pending", 1000),
        (deferred.MAX_PENDING_ENV, "lots", "max_pending", 1000),
        (deferred.EXIT_TIMEOUT_ENV, "-1", "exit_timeout", 30.0),
        (deferred.EXIT_TIMEOUT_ENV, "soon", "exit_timeout", 30.0),
        (deferred.EXIT_TIMEOUT_ENV, "nan", "exit_timeout", 30.0),
        (deferred.EXIT_TIMEOUT_ENV, "inf", "exit_timeout", 30.0),
    ],
)
def test_invalid_environment_values_warn_and_use_the_default(
    fresh_pool, env, value, attribute, default
):
    fresh_pool.setenv(env, value)

    with pytest.warns(UserWarning, match=env):
        pool = deferred._get_pool()

    assert getattr(pool, attribute) == default


def test_the_configured_worker_count_is_the_most_jobs_that_run_at_once(
    fresh_pool, in_session
):
    fresh_pool.setenv(deferred.MAX_WORKERS_ENV, "2")
    release = threading.Event()
    lock = threading.Lock()
    running = peak = 0

    def job():
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        release.wait(10)
        with lock:
            running -= 1

    for _ in range(6):
        deferred.defer(job)
    deferred._release("sess")

    deadline = time.time() + 10
    while peak < 2 and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.3)
    assert peak == 2
    release.set()
    assert deferred.drain(timeout=10) is True
    assert peak == 2


def test_a_full_queue_drops_the_job_and_reports_it(
    fresh_pool, in_session, writer, caplog
):
    fresh_pool.setenv(deferred.MAX_WORKERS_ENV, "1")
    fresh_pool.setenv(deferred.MAX_PENDING_ENV, "2")
    release = threading.Event()
    ran = []

    def blocker():
        release.wait(10)
        ran.append("blocker")

    deferred.defer(blocker)
    for i in range(3):
        deferred.defer(ran.append, i)
    with caplog.at_level(logging.WARNING):
        deferred._release("sess")

    dropped = _failures(writer)
    assert [e.payload["exception_name"] for e in dropped] == ["DeferredQueueFull"] * 2
    message = dropped[0].payload["exception_message"]
    assert "2" in message and deferred.MAX_PENDING_ENV in message
    assert dropped[0].scope_id == "sess"
    # a dropped job never gets a deferred.started, so its failure must name the node itself
    assert {e.payload["node_id"] for e in dropped} == {"node-1"}
    assert deferred.MAX_PENDING_ENV in caplog.text

    release.set()
    assert deferred.drain(timeout=10) is True
    assert ran == ["blocker", 0]

    # once there is room again, later jobs are accepted
    deferred.defer(ran.append, "later")
    deferred._release("sess")
    assert deferred.drain(timeout=10) is True
    assert ran == ["blocker", 0, "later"]


def test_a_cancelled_async_job_is_recorded_and_closes_its_file(
    in_session, tmp_path, caplog
):
    writer = JsonlWriter(tmp_path)
    configure_writers([writer])

    async def job():
        raise asyncio.CancelledError()

    deferred.defer(job)
    with caplog.at_level(logging.WARNING):
        deferred._release("sess")
        assert deferred.drain(timeout=10) is True

    try:
        lines = (tmp_path / "sess.jsonl").read_text().splitlines()
        assert [json.loads(line)["event_type"] for line in lines] == [
            "deferred.started",
            "deferred.failure",
        ]
        assert json.loads(lines[-1])["payload"]["exception_name"] == "CancelledError"
        assert "CancelledError" in caplog.text
        assert writer._files == {}
    finally:
        configure.reset_for_tests()


@pytest.mark.parametrize("exit_signal", [SystemExit, KeyboardInterrupt])
def test_a_job_that_exits_is_recorded_and_the_pool_keeps_running(
    in_session, writer, exit_signal
):
    ran = []

    def leaving():
        raise exit_signal()

    deferred.defer(leaving)
    deferred._release("sess")
    assert deferred.drain(timeout=10) is True

    for i in range(deferred._DEFAULT_MAX_WORKERS * 2):
        deferred.defer(ran.append, i)
    deferred._release("sess")
    assert deferred.drain(timeout=10) is True

    assert _failures(writer)[0].payload["exception_name"] == exit_signal.__name__
    assert len(ran) == deferred._DEFAULT_MAX_WORKERS * 2


def test_the_exit_hook_waits_then_abandons_and_says_so(fresh_pool, in_session, caplog):
    fresh_pool.setenv(deferred.EXIT_TIMEOUT_ENV, "0.1")
    release = threading.Event()
    deferred.defer(release.wait, 10)
    deferred._release("sess")

    start = time.perf_counter()
    with caplog.at_level(logging.WARNING):
        deferred._drain_at_exit()

    assert time.perf_counter() - start < 5
    assert "Abandoning 1 deferred job" in caplog.text
    assert deferred.EXIT_TIMEOUT_ENV in caplog.text
    release.set()
    assert deferred.drain(timeout=10) is True


def test_the_exit_hook_is_quiet_when_nothing_is_left(in_session, caplog):
    deferred.defer(lambda: None)
    deferred._release("sess")

    with caplog.at_level(logging.WARNING):
        deferred._drain_at_exit()

    assert "Abandoning" not in caplog.text
