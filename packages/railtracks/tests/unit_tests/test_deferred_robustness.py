"""Deferred work under load: nothing is lost and every job is accounted for."""

import threading
import time

import pytest
import railtracks as rt
from railtracks import deferred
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


@pytest.fixture(autouse=True)
def _fresh_observer():
    """A new observer per test, so no writer from an earlier test holds events."""
    configure.reset_for_tests()
    yield
    configure.reset_for_tests()


@pytest.fixture
def writer():
    w = _Collecting()
    configure_writers([w])
    return w


def _make_flow(name, body):
    @rt.function_node
    def entry(q: str) -> str:
        """Run the body, then answer.

        Args:
            q: The question.
        Returns:
            The answer.
        """
        body(q)
        return "42"

    return rt.Flow(name, entry_point=entry)


def _wait_until_state_is_empty():
    assert deferred.drain(10) is True
    assert deferred._queued == {}


def test_every_job_is_accounted_for_under_load(writer):
    runs, per_run = 50, 20

    def job(i):
        if i % 7 == 0:
            raise RuntimeError(f"job {i} failed")
        if i % 5 == 0:
            time.sleep(0.01)

    def body(q):
        for i in range(per_run):
            rt.defer(job, i)

    flow = _make_flow("stress", body)
    for _ in range(runs):
        flow.invoke("q")

    assert deferred.drain(60) is True
    _wait_until_state_is_empty()

    submitted = runs * per_run
    kinds = [
        e.event_type for e in writer.events if e.event_type.startswith("deferred.")
    ]
    assert kinds.count("deferred.started") == submitted
    assert (
        kinds.count("deferred.completed") + kinds.count("deferred.failure") == submitted
    )
    assert kinds.count("deferred.failure") == runs * len(range(0, per_run, 7))


def test_drain_can_be_called_again_after_the_work_is_done():
    flow = _make_flow("twice", lambda q: rt.defer(time.sleep, 0.05))
    flow.invoke("q")

    assert deferred.drain(10) is True
    assert deferred.drain(10) is True
    assert deferred.drain() is True


def test_defer_from_many_threads_at_once_in_separate_runs():
    hit = []
    lock = threading.Lock()

    def job(i):
        with lock:
            hit.append(i)

    flow = _make_flow("threads", lambda q: [rt.defer(job, q) for _ in range(5)])
    threads = [threading.Thread(target=flow.invoke, args=(str(i),)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert deferred.drain(30) is True
    _wait_until_state_is_empty()
    assert len(hit) == 100


def test_large_and_unpicklable_arguments_pass_through_uncopied():
    big = bytearray(5_000_000)
    lock = threading.Lock()
    seen = []

    flow = _make_flow(
        "payload", lambda q: rt.defer(lambda a, b: seen.append((a, b)), big, lock)
    )
    flow.invoke("q")
    deferred.drain(10)

    assert seen[0][0] is big and seen[0][1] is lock
