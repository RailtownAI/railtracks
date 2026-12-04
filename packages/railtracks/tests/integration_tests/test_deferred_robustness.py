"""Deferred work over many runs and at process exit: nothing is retained, nothing blocks the exit."""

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
from railtracks.observability import configure


@pytest.fixture(autouse=True)
def _fresh_observer():
    configure.reset_for_tests()
    yield
    configure.reset_for_tests()


def _deferred_bytes(snapshot: tracemalloc.Snapshot) -> int:
    """Bytes allocated by the deferred module. Filtering on the module's own path, whatever the OS."""
    only_deferred = snapshot.filter_traces(
        [tracemalloc.Filter(True, deferred.__file__)]
    )
    return sum(stat.size for stat in only_deferred.statistics("filename"))


def test_state_does_not_grow_over_many_runs():
    release = threading.Event()

    @rt.function_node
    def entry(q: str) -> str:
        """Defer a job that waits for the test, then answer.

        Args:
            q: The question.
        Returns:
            The answer.
        """
        rt.defer(release.wait, 30)
        return "42"

    flow = rt.Flow("memory", entry_point=entry)
    release.set()
    for _ in range(20):
        flow.invoke("q")
    assert deferred.drain(30) is True
    gc.collect()

    tracemalloc.start()
    try:
        before = _deferred_bytes(tracemalloc.take_snapshot())

        # the filter is live: jobs that are held really show up as bytes of deferred.py
        release.clear()
        for _ in range(300):
            flow.invoke("q")
        held = _deferred_bytes(tracemalloc.take_snapshot())
        release.set()
        assert deferred.drain(60) is True
        assert deferred._queued == {}
        gc.collect()
        after = _deferred_bytes(tracemalloc.take_snapshot())
    finally:
        tracemalloc.stop()

    assert held - before > 5_000, f"the filter saw only {held - before} bytes held"
    assert after - before < 10_000, f"deferred.py retains {after - before} bytes"


def _run_script(
    tmp_path: Path,
    *,
    jobs: int,
    seconds: float,
    env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], float, list[str]]:
    """Run a script that defers ``jobs`` jobs of ``seconds`` each, then exits right away."""
    markers = tmp_path / "markers"
    markers.mkdir()
    events_dir = tmp_path / "events"
    script = textwrap.dedent(
        f"""
        import logging
        import time
        import railtracks as rt

        # the RT logger is silent unless the application configures logging
        logging.basicConfig(level=logging.WARNING)

        def slow(i):
            time.sleep({seconds})
            open({str(markers)!r} + "/" + str(i), "w").write("done")

        @rt.function_node
        def entry(q: str) -> str:
            '''Defer slow jobs, then answer.

            Args:
                q: The question.
            Returns:
                The answer.
            '''
            for i in range({jobs}):
                rt.defer(slow, i)
            return "42"

        print(rt.Flow("exit", entry_point=entry).invoke("q"))
        """
    )
    process_env = {
        **os.environ,
        "RAILTRACKS_EVENTS_DIR": str(events_dir),
        "RAILTRACKS_HOME": str(tmp_path / ".railtracks"),
        **(env or {}),
    }
    process_env.pop("RAILTRACKS_DISABLE_EVENTS", None)
    (tmp_path / ".railtracks").mkdir()

    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=process_env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    elapsed = time.perf_counter() - start
    event_types = [
        json.loads(line)["event_type"]
        for path in events_dir.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    return result, elapsed, event_types


def test_pending_jobs_are_flushed_when_the_process_exits(tmp_path: Path):
    result, _, event_types = _run_script(tmp_path, jobs=1, seconds=1.0)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "42"
    assert (tmp_path / "markers" / "0").read_text() == "done"
    assert "deferred.started" in event_types
    assert event_types[-1] == "deferred.completed"


def test_every_pending_job_is_flushed_with_the_default_timeout(tmp_path: Path):
    result, _, event_types = _run_script(tmp_path, jobs=6, seconds=0.3)

    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (tmp_path / "markers").iterdir()) == [
        str(i) for i in range(6)
    ]
    assert event_types.count("deferred.completed") == 6
    assert "Abandoning" not in result.stderr


def test_a_hung_job_cannot_block_the_exit_past_the_exit_timeout(tmp_path: Path):
    result, elapsed, event_types = _run_script(
        tmp_path,
        jobs=1,
        seconds=60,
        env={deferred.EXIT_TIMEOUT_ENV: "0.5"},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "42"
    assert elapsed < 30, f"the process took {elapsed:.1f}s to exit"
    assert "Abandoning 1 deferred job" in result.stderr
    assert "deferred.started" in event_types
    assert "deferred.completed" not in event_types
    assert not (tmp_path / "markers" / "0").exists()
