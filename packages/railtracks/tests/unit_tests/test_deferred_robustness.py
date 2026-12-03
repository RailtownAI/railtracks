"""Deferred work under load and at process exit: nothing is lost, nothing is retained."""

import gc
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import tracemalloc
from pathlib import Path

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
    deadline = time.time() + 10
    while (deferred._pending or deferred._queued) and time.time() < deadline:
        time.sleep(0.01)
    assert deferred._queued == {}
    assert deferred._pending == {}


def test_state_does_not_grow_over_many_runs():
    flow = _make_flow("memory", lambda q: rt.defer(lambda: None))
    for _ in range(20):
        flow.invoke("q")
    flow.drain(30)
    gc.collect()

    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    for _ in range(300):
        flow.invoke("q")
    flow.drain(60)
    _wait_until_state_is_empty()
    gc.collect()
    after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    retained = sum(
        stat.size_diff
        for stat in after.compare_to(before, "filename")
        if "railtracks/deferred.py" in str(stat.traceback)
    )
    assert retained < 10_000, f"deferred.py retains {retained} bytes after 300 runs"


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

    assert flow.drain(60) is True
    _wait_until_state_is_empty()

    submitted = runs * per_run
    kinds = [
        e.event_type for e in writer.events if e.event_type.startswith("deferred.")
    ]
    assert kinds.count("deferred.started") == submitted
    assert (
        kinds.count("deferred.completed") + kinds.count("deferred.failed") == submitted
    )
    assert kinds.count("deferred.failed") == runs * len(range(0, per_run, 7))


def test_drain_can_be_called_again_after_the_work_is_done():
    flow = _make_flow("twice", lambda q: rt.defer(time.sleep, 0.05))
    flow.invoke("q")

    assert flow.drain(10) is True
    assert flow.drain(10) is True
    assert flow.drain() is True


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

    assert flow.drain(30) is True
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
    flow.drain(10)

    assert seen[0][0] is big and seen[0][1] is lock


def test_pending_jobs_are_flushed_when_the_process_exits(tmp_path: Path):
    marker = tmp_path / "marker.txt"
    events_dir = tmp_path / "events"
    script = textwrap.dedent(
        f"""
        import time
        import railtracks as rt

        def slow(path):
            time.sleep(1.0)
            open(path, "w").write("done")

        @rt.function_node
        def entry(q: str) -> str:
            '''Defer a slow job, then answer.

            Args:
                q: The question.
            Returns:
                The answer.
            '''
            rt.defer(slow, {str(marker)!r})
            return "42"

        print(rt.Flow("exit", entry_point=entry).invoke("q"))
        """
    )
    env = {
        **os.environ,
        "RAILTRACKS_EVENTS_DIR": str(events_dir),
        "RAILTRACKS_HOME": str(tmp_path / ".railtracks"),
    }
    env.pop("RAILTRACKS_DISABLE_EVENTS", None)
    (tmp_path / ".railtracks").mkdir()

    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "42"
    assert marker.read_text() == "done"
    event_types = [
        json.loads(line)["event_type"]
        for path in events_dir.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert "deferred.started" in event_types
    assert event_types[-1] == "deferred.completed"
