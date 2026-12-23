"""A blocked guard is attributed to the node it ran for, even with concurrent agents and tied timestamps."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import railtracks as rt
from railtracks.cli.viz_api import queries
from railtracks.cli.viz_api.models import MiddlewareSortField, SortOrder
from railtracks.observability import Event, configure_writers
from railtracks.observability.writers.jsonl.jsonl import JsonlWriter
from railtracks.prebuilt.guardrails import BlockTextInputGuard

TIED_STAMP = "2026-01-01T00:00:00+00:00"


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


@pytest.fixture
def blocked_pair(mock_llm, tmp_path: Path) -> list[Event]:
    """Events of one flow that runs two agents at once, each stopped by its own input guard.

    The run is also recorded under ``tmp_path / "recorded"`` as the visualizer stores it."""
    writer = _CollectingWriter()
    configure_writers([writer, JsonlWriter(tmp_path / "recorded")])

    agent_a = rt.agent_node(
        name="agent-a",
        llm=mock_llm(custom_response="ok"),
        model_middleware=[BlockTextInputGuard(pattern=r"blocked", name="guard-a")],
    )
    agent_b = rt.agent_node(
        name="agent-b",
        llm=mock_llm(custom_response="ok"),
        model_middleware=[BlockTextInputGuard(pattern=r"blocked", name="guard-b")],
    )

    @rt.function_node
    async def run_both() -> str:
        """Call both agents concurrently."""
        await asyncio.gather(
            rt.call(agent_a, user_input="blocked a"),
            rt.call(agent_b, user_input="blocked b"),
            return_exceptions=True,
        )
        return "done"

    asyncio.run(rt.Flow("blocked-pair", run_both).ainvoke())
    return writer.events


def _names_by_id(events: list[Event]) -> tuple[dict[str, str], dict[str, str]]:
    nodes = {
        e.payload["node_id"]: e.payload["name"]
        for e in events
        if e.event_type == "node.creation"
    }
    guards = {
        e.payload["middleware_type_id"]: e.payload["middleware_name"]
        for e in events
        if e.event_type == "middleware.creation"
    }
    return nodes, guards


def test_model_middleware_events_record_the_node_they_ran_for(blocked_pair):
    nodes, guards = _names_by_id(blocked_pair)
    guard_events = [
        e
        for e in blocked_pair
        if e.event_type.startswith("middleware.")
        and guards.get(e.payload.get("parent_middleware_type_id"), "").startswith(
            "guard-"
        )
    ]

    assert guard_events
    for event in guard_events:
        guard = guards[event.payload["parent_middleware_type_id"]]
        node = nodes.get(event.payload.get("spatial_parent_node_id"))
        assert node == guard.replace("guard", "agent"), event.event_type


def test_blocked_guards_land_on_their_own_node_with_tied_timestamps(
    blocked_pair, tmp_path: Path
):
    session_id = blocked_pair[0].scope_id
    recorded = tmp_path / "recorded" / f"{session_id}.jsonl"
    store = tmp_path / "tied"
    store.mkdir()
    lines = []
    for line in recorded.read_text(encoding="utf-8").splitlines():
        encoded = json.loads(line)
        encoded["stamp"] = TIED_STAMP
        encoded["payload"]["timestamp"] = TIED_STAMP
        lines.append(json.dumps(encoded))
    (store / recorded.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    nodes, _ = _names_by_id(blocked_pair)
    node_ids = {name: node_id for node_id, name in nodes.items()}
    query = queries.get_query(store)
    assert query is not None

    shields = queries.list_guardrails_by_node(query.con, session_id)
    rows = {
        agent: [
            (row["middleware_name"], row["blocks"])
            for row in queries.list_middleware_rows(
                query.con,
                limit=100,
                offset=0,
                node_id=node_ids[agent],
                sort_by=MiddlewareSortField.INVOCATIONS,
                order=SortOrder.DESC,
            )
            if row["middleware_name"].startswith("guard-")
        ]
        for agent in ("agent-a", "agent-b")
    }

    for agent, guard in (("agent-a", "guard-a"), ("agent-b", "guard-b")):
        assert [(s["rail_name"], s["action"]) for s in shields[node_ids[agent]]] == [
            (guard, "block")
        ]
        assert rows[agent] == [(guard, 1)]
