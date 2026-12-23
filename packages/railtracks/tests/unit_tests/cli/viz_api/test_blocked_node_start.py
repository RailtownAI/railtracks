"""A node its own middleware stops before it runs still records that it started."""

from __future__ import annotations

import asyncio
import io
import re
from pathlib import Path

import pytest
import railtracks as rt
from railtracks.cli.viz_api import queries
from railtracks.middleware import wrap_node
from railtracks.observability import Event, configure_writers
from railtracks.observability.writers.jsonl.jsonl import JsonlWriter
from railtracks.utils.logging import run_view
from railtracks.utils.logging.run_view import RunView
from rich.console import Console


class _CollectingWriter:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def start(self) -> None:
        pass

    def write(self, event: Event) -> None:
        self.events.append(event)

    def shutdown(self) -> None:
        pass


@pytest.fixture(autouse=True)
def close_shared_query():
    queries.close_query()
    yield
    queries.close_query()


def judge(text: str) -> str:
    """Judge a request.

    Args:
        text: The request.
    """
    return "no"


Judge = rt.function_node(judge)


@wrap_node
async def ask_judge_then_reject(call, *args, **kwargs):
    await rt.call(Judge, "may the worker run?")
    raise PermissionError("rejected")


def worker(text: str) -> str:
    """Never runs.

    Args:
        text: The request.
    """
    return text


Worker = rt.function_node(worker, middleware=[ask_judge_then_reject])


async def orchestrator(text: str) -> str:
    """Call the worker.

    Args:
        text: The request.
    """
    return await rt.call(Worker, text)


Orchestrator = rt.function_node(orchestrator)


@pytest.fixture
def blocked_run(tmp_path: Path) -> tuple[list[Event], dict[str, str]]:
    """The run's events, also recorded under ``tmp_path``, and node ids by name."""
    writer = _CollectingWriter()
    configure_writers([writer, JsonlWriter(tmp_path)])
    with pytest.raises(PermissionError):
        asyncio.run(rt.Flow("blocked", Orchestrator).ainvoke("go"))
    ids = {
        e.payload["name"]: e.payload["node_id"]
        for e in writer.events
        if e.event_type == "node.creation"
    }
    return writer.events, ids


def test_blocked_node_records_its_start_before_its_middleware_runs(blocked_run):
    events, ids = blocked_run
    order = [
        (e.event_type, e.payload.get("parent_node_id"))
        for e in events
        if e.event_type.startswith("node.")
    ]

    started = order.index(("node.started", ids["worker"]))
    assert started < order.index(("node.invocation", ids["judge"]))
    [event] = [
        e
        for e in events
        if e.event_type == "node.started"
        and e.payload["parent_node_id"] == ids["worker"]
    ]
    assert event.payload["spatial_parent_node_id"] == ids["orchestrator"]


def test_blocked_node_row_has_its_caller_and_start_time(blocked_run, tmp_path: Path):
    events, ids = blocked_run
    query = queries.get_query(tmp_path)
    assert query is not None

    rows = {
        row["node_id"]: row
        for row in queries.list_session_node_rows(query.con, events[0].scope_id)
    }

    worker_row = rows[ids["worker"]]
    assert worker_row["parent_node_id"] == ids["orchestrator"]
    assert worker_row["started_at"] is not None
    assert worker_row["failed"] is True
    assert rows[ids["judge"]]["parent_node_id"] == ids["worker"]


def test_run_view_nests_what_the_middleware_called_under_the_blocked_node(
    blocked_run, monkeypatch
):
    events, _ = blocked_run
    buffer = io.StringIO()
    monkeypatch.setattr(
        run_view, "_console", Console(file=buffer, width=200, color_system=None)
    )
    monkeypatch.setattr(run_view, "_run_view_level", lambda: 20)
    view = RunView()
    for event in events:
        view.record(event)

    lines = [
        re.sub(r"^\[\+\s*[\d.]+s\] ", "", line)
        for line in buffer.getvalue().splitlines()
    ]
    assert "      ↳ judge" in lines
    assert "    ✗ worker failed: PermissionError: rejected" in lines
