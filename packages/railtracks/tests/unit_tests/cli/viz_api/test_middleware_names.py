"""A session's middleware names come from that session's own events."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
import railtracks as rt
from railtracks.cli.viz_api import queries
from railtracks.cli.viz_api.models import (
    MiddlewareSortField,
    MiddlewareSummary,
    SessionMiddleware,
    SortOrder,
)
from railtracks.observability import configure_writers
from railtracks.observability.writers.jsonl.jsonl import JsonlWriter
from railtracks.prebuilt.guardrails import BlockTextInputGuard

SHARED_GUARD = BlockTextInputGuard(pattern=r"blocked", name="shared-guard")


@pytest.fixture(autouse=True)
def close_shared_query():
    queries.close_query()
    yield
    queries.close_query()


def _names(store: Path, session_id: str) -> dict[str, list[str | None]]:
    """Every name the queries resolve for the session's middleware, by consumer."""
    query = queries.get_query(store)
    assert query is not None
    con = query.con
    rows = queries.list_middleware_rows(
        con,
        limit=100,
        offset=0,
        session_id=session_id,
        sort_by=MiddlewareSortField.INVOCATIONS,
        order=SortOrder.DESC,
    )
    events = queries.list_event_rows(
        con, limit=100, offset=0, session_id=session_id, namespaces=["middleware"]
    )
    shields = queries.list_guardrails_by_node(con, session_id)
    queries.close_query()
    return {
        "rows": sorted({row["middleware_name"] for row in rows}, key=str),
        "events": sorted(
            {
                row["middleware_name"]
                for row in events
                if row["event_type"] != "middleware.creation"
            },
            key=str,
        ),
        "shields": sorted(
            {s["rail_name"] for marks in shields.values() for s in marks}, key=str
        ),
    }


def test_module_level_guard_is_named_in_each_session_on_its_own(
    mock_llm, tmp_path: Path
):
    recorded = tmp_path / "recorded"
    configure_writers([JsonlWriter(recorded)])
    agent = rt.agent_node(
        name="guarded",
        llm=mock_llm(custom_response="ok"),
        model_middleware=[SHARED_GUARD],
    )
    flow = rt.Flow("shared-guard", agent)
    for _ in range(2):
        with pytest.raises(Exception):
            asyncio.run(flow.ainvoke(user_input="blocked"))
    files = sorted(recorded.glob("*.jsonl"))
    assert len(files) == 2

    for file in files:
        store = tmp_path / file.stem
        store.mkdir()
        shutil.copy(file, store / file.name)

        for consumer, names in _names(store, file.stem).items():
            assert "shared-guard" in names, consumer
            assert None not in names, consumer


def _guard_session(
    session_id: str, type_id: str, *, name: str | None
) -> list[dict[str, object]]:
    """One blocked guard call, announced under ``name`` unless it is None."""
    stamp = "2026-01-01T00:00:00+00:00"
    node_id = f"node-{session_id}"
    relationship = {
        "spatial_parent_type": "llm_and_middleware",
        "spatial_parent_node_id": node_id,
        "spatial_parent_llm_invoke_id": f"llm-{session_id}",
        "parent_type": "middleware",
        "parent_middleware_type_id": type_id,
        "parent_middleware_invoke_id": f"invoke-{session_id}",
    }
    payloads: list[tuple[str, dict[str, object]]] = [
        ("session.started", {"session_id": session_id, "flow_name": "flow"}),
        ("node.creation", {"node_id": node_id, "name": node_id, "node_type": "Agent"}),
    ]
    if name is not None:
        payloads.append(
            (
                "middleware.creation",
                {"middleware_type_id": type_id, "middleware_name": name},
            )
        )
    payloads += [
        ("middleware.invocation", relationship),
        (
            "middleware.guard.input.response",
            {**relationship, "decision": {"action": "block", "reason": "no"}},
        ),
    ]
    return [
        {
            "event_id": f"{session_id}-{index}",
            "event_type": event_type,
            "scope_type": "session",
            "scope_id": session_id,
            "parent_scope_id": None,
            "stamp": stamp,
            "payload": {"timestamp": stamp, **payload},
        }
        for index, (event_type, payload) in enumerate(payloads)
    ]


def _write(store: Path, session_id: str, events: list[dict[str, object]]) -> None:
    store.mkdir(exist_ok=True)
    (store / f"{session_id}.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )


def test_session_names_do_not_depend_on_other_sessions_in_the_store(
    tmp_path: Path,
):
    unannounced = _guard_session("two", "type-shared", name=None)
    alone = tmp_path / "alone"
    _write(alone, "two", unannounced)
    together = tmp_path / "together"
    _write(together, "two", unannounced)
    _write(together, "one", _guard_session("one", "type-shared", name="audit"))

    assert _names(together, "two") == _names(alone, "two")


def test_unnamed_middleware_still_counts_its_block(tmp_path: Path):
    _write(tmp_path, "two", _guard_session("two", "type-shared", name=None))
    query = queries.get_query(tmp_path)
    assert query is not None
    con = query.con

    for include_internal in (False, True):
        rows = queries.list_middleware_rows(
            con,
            limit=100,
            offset=0,
            session_id="two",
            include_internal=include_internal,
            sort_by=MiddlewareSortField.INVOCATIONS,
            order=SortOrder.DESC,
        )
        assert [(row["middleware_name"], row["blocks"]) for row in rows] == [(None, 1)]
        MiddlewareSummary.model_validate(rows[0])
        stats = queries.get_middleware_stats(
            con, session_id="two", include_internal=include_internal
        )
        assert stats["blocks"] == 1
        options = queries.list_middleware_filter_options(
            con, include_internal=include_internal
        )
        assert options["middleware_names"] == []

    by_session = queries.list_middleware_by_session(con, ["two"])["two"]
    assert [entry["middleware_name"] for entry in by_session] == [None]
    SessionMiddleware.model_validate(by_session[0])
