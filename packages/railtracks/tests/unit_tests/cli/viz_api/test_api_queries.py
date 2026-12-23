from __future__ import annotations

import inspect
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest
from fastapi.testclient import TestClient
from railtracks.cli.viz_api import queries
from railtracks.cli.viz_api._logging import set_debug
from railtracks.cli.viz_api.models import (
    GraphNode,
    MiddlewareSortField,
    NodeDetail,
    NodeStatus,
    SortOrder,
)
from railtracks.cli.viz_api.routes._common import get_query_or_404, get_query_or_none
from railtracks.cli.viz_server import app
from railtracks.observability.storage import EVENTS_DIR_ENV


@pytest.fixture(autouse=True)
def close_shared_query() -> Iterator[None]:
    queries.close_query()
    yield
    queries.close_query()


def _event(
    event_id: str,
    event_type: str,
    session_id: str,
    payload: dict[str, object],
    *,
    stamp: str = "2026-01-01T00:00:00+00:00",
) -> dict[str, object]:
    return {
        "event_id": event_id,
        "event_type": event_type,
        "scope_type": "session",
        "scope_id": session_id,
        "parent_scope_id": None,
        "stamp": stamp,
        "payload": {"timestamp": stamp, **payload},
    }


def _write_events(path: Path, session_id: str, *events: dict[str, object]) -> Path:
    file = path / f"{session_id}.jsonl"
    file.write_text("".join(json.dumps(event) + "\n" for event in events))
    return file


def _raising_middleware_events(session_id: str, name: str) -> list[dict[str, object]]:
    node_id = f"node-{session_id}"
    type_id = f"type-{session_id}"
    invoke_id = f"invoke-{session_id}"
    relationship = {
        "spatial_parent_type": "node_and_middleware",
        "spatial_parent_node_id": node_id,
        "parent_type": "middleware",
        "parent_middleware_type_id": type_id,
        "parent_middleware_invoke_id": invoke_id,
    }
    return [
        _event(
            f"session-{session_id}",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": f"flow-{session_id}"},
        ),
        _event(
            f"node-{session_id}",
            "node.creation",
            session_id,
            {"node_id": node_id, "name": node_id, "node_type": "Agent"},
        ),
        _event(
            f"creation-{session_id}",
            "middleware.creation",
            session_id,
            {"middleware_type_id": type_id, "middleware_name": name},
        ),
        _event(
            f"invocation-{session_id}",
            "middleware.invocation",
            session_id,
            relationship,
        ),
        _event(
            f"failure-{session_id}",
            "middleware.failure",
            session_id,
            {
                **relationship,
                "exception_name": "RuntimeError",
                "exception_message": f"stopped-{session_id}",
                "raised_here": True,
            },
        ),
    ]


def _verifier_decision_events(
    session_id: str, name: str, action: str, *, overridden: bool = False
) -> list[dict[str, object]]:
    """Events for one verifier invocation, ending in a given decision.

    Mirrors ``_raising_middleware_events``'s node-and-middleware relationship,
    but for the decision path rather than a raw exception: a
    ``middleware.verifier.pre.response`` event carrying a ``decision`` payload
    (the shape ``pre_verifier``/``post_verifier`` actually emit), which
    queries/middleware.py normalizes onto the guard vocabulary.

    A ``"decline"`` additionally reports the ``VerifierRejectedError`` the
    wrapper's own generic ``middleware.failure`` carries — a verifier's node
    never runs to produce its own ``node.failure``/``llm.failure`` — and a
    failed ``session.completed``, matching what the Blocked/Failed split in
    sessions.py reads.
    """
    node_id = f"node-{session_id}"
    type_id = f"type-{session_id}"
    invoke_id = f"invoke-{session_id}"
    relationship = {
        "spatial_parent_type": "node_and_middleware",
        "spatial_parent_node_id": node_id,
        "parent_type": "middleware",
        "parent_middleware_type_id": type_id,
        "parent_middleware_invoke_id": invoke_id,
    }
    events = [
        _event(
            f"session-{session_id}",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": f"flow-{session_id}"},
        ),
        _event(
            f"node-{session_id}",
            "node.creation",
            session_id,
            {"node_id": node_id, "name": node_id, "node_type": "Agent"},
        ),
        _event(
            f"creation-{session_id}",
            "middleware.creation",
            session_id,
            {"middleware_type_id": type_id, "middleware_name": name},
        ),
        _event(
            f"invocation-{session_id}",
            "middleware.invocation",
            session_id,
            relationship,
        ),
        _event(
            f"decision-{session_id}",
            "middleware.verifier.pre.response",
            session_id,
            {**relationship, "decision": {"action": action, "overridden": overridden}},
        ),
    ]
    if action == "decline":
        events.append(
            _event(
                f"failure-{session_id}",
                "middleware.failure",
                session_id,
                {
                    **relationship,
                    "exception_name": "VerifierRejectedError",
                    "exception_message": f"rejected-{session_id}",
                },
            )
        )
        status = "failure"
    else:
        events.append(
            _event(
                f"response-{session_id}",
                "middleware.response",
                session_id,
                {**relationship, "response": None},
            )
        )
        status = "success"
    events.append(
        _event(
            f"completed-{session_id}",
            "session.completed",
            session_id,
            {"session_id": session_id, "status": status},
        )
    )
    return events


def _verifier_stack_events(
    session_id: str,
    outer_name: str,
    verifier_name: str,
    *,
    crash: bool,
) -> list[dict[str, object]]:
    """Events for a plain wrapper stacked *around* a verifier that fails.

    Both middleware share one node, so the exception unwinds through the
    verifier first and then the outer wrapper -- same exception message, two
    separate ``middleware.failure`` events, as a real run produces. A
    ``decline`` reports through ``middleware.verifier.pre.response``, the same
    as :func:`_verifier_decision_events`; a ``crash`` (``approve_fn`` itself
    raising) reports through ``middleware.verifier.pre.failure`` instead, since
    there is no decision to report. Either way, the verifier's own node never
    ran, so there is no ``node.failure``/``llm.failure`` for either failure to
    inherit; only ``raised_here`` tells the verifier from the wrapper.
    """
    node_id = f"node-{session_id}"
    message = f"stopped-{session_id}"
    outer = {
        "spatial_parent_type": "node_and_middleware",
        "spatial_parent_node_id": node_id,
        "parent_type": "middleware",
        "parent_middleware_type_id": f"type-outer-{session_id}",
        "parent_middleware_invoke_id": f"invoke-outer-{session_id}",
    }
    verifier = {
        "spatial_parent_type": "node_and_middleware",
        "spatial_parent_node_id": node_id,
        "parent_type": "middleware",
        "parent_middleware_type_id": f"type-verifier-{session_id}",
        "parent_middleware_invoke_id": f"invoke-verifier-{session_id}",
    }
    events = [
        _event(
            f"session-{session_id}",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": f"flow-{session_id}"},
        ),
        _event(
            f"node-{session_id}",
            "node.creation",
            session_id,
            {"node_id": node_id, "name": node_id, "node_type": "Agent"},
        ),
        _event(
            f"creation-outer-{session_id}",
            "middleware.creation",
            session_id,
            {
                "middleware_type_id": outer["parent_middleware_type_id"],
                "middleware_name": outer_name,
            },
        ),
        _event(
            f"creation-verifier-{session_id}",
            "middleware.creation",
            session_id,
            {
                "middleware_type_id": verifier["parent_middleware_type_id"],
                "middleware_name": verifier_name,
            },
        ),
        _event(
            f"invocation-outer-{session_id}", "middleware.invocation", session_id, outer
        ),
        _event(
            f"invocation-verifier-{session_id}",
            "middleware.invocation",
            session_id,
            verifier,
        ),
    ]
    if crash:
        events.append(
            _event(
                f"verifier-failure-{session_id}",
                "middleware.verifier.pre.failure",
                session_id,
                {
                    **verifier,
                    "exception_name": "ValueError",
                    "exception_message": message,
                },
            )
        )
    else:
        events.append(
            _event(
                f"decision-{session_id}",
                "middleware.verifier.pre.response",
                session_id,
                {**verifier, "decision": {"action": "decline"}},
            )
        )
    events.append(
        _event(
            f"failure-verifier-{session_id}",
            "middleware.failure",
            session_id,
            {
                **verifier,
                "exception_name": "ValueError" if crash else "VerifierRejectedError",
                "exception_message": message,
                "raised_here": True,
            },
        )
    )
    events.append(
        _event(
            f"failure-outer-{session_id}",
            "middleware.failure",
            session_id,
            {
                **outer,
                "exception_name": "ValueError",
                "exception_message": message,
                "raised_here": False,
            },
        )
    )
    return events


def test_empty_event_directory_returns_empty_api_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    response = TestClient(app).get("/api/v2/sessions")

    assert response.status_code == 200
    assert response.json() == {"rows": [], "total": 0, "limit": 50, "offset": 0}


def test_escaped_and_utf8_event_files_list_size_and_search_alike(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store can mix ``\\uXXXX``-escaped files with literal UTF-8 ones."""
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    text = "你好 😀 café"

    def started(session_id: str) -> dict[str, object]:
        return _event(
            f"start-{session_id}",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": text},
        )

    _write_events(tmp_path, "old-1", started("old-1"))
    (tmp_path / "new-1.jsonl").write_text(
        json.dumps(started("new-1"), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    client = TestClient(app)

    events = client.get("/api/v2/events", params={"search": "你好"})
    sessions = client.get("/api/v2/sessions")

    assert events.status_code == 200
    rows = {row["session_id"]: row for row in events.json()["rows"]}
    assert set(rows) == {"old-1", "new-1"}
    assert rows["old-1"]["payload"] == {
        **rows["new-1"]["payload"],
        "session_id": "old-1",
    }
    assert rows["old-1"]["payload_bytes"] == rows["new-1"]["payload_bytes"]
    assert sessions.status_code == 200
    assert {row["flow_name"] for row in sessions.json()["rows"]} == {text}


def test_sessions_are_sorted_and_paginated_before_middleware_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    for position, session_id in enumerate(("oldest", "middle", "newest"), start=1):
        stamp = f"2026-01-0{position}T00:00:00+00:00"
        _write_events(
            tmp_path,
            session_id,
            _event(
                session_id,
                "session.started",
                session_id,
                {
                    "session_id": session_id,
                    "flow_name": session_id,
                    "entry_point_name": f"entry-{position}",
                },
                stamp=stamp,
            ),
        )

    response = TestClient(app).get(
        "/api/v2/sessions",
        params={
            "limit": 1,
            "offset": 1,
            "sort_by": "start_time",
            "order": "desc",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert body["limit"] == 1
    assert body["offset"] == 1
    assert [row["session_id"] for row in body["rows"]] == ["middle"]


@pytest.mark.parametrize("origin", ("http://localhost:3001", "http://127.0.0.1:4317"))
def test_v2_api_allows_loopback_cross_origin_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    response = TestClient(app).options(
        "/api/v2/sessions",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize(
    "origin",
    (
        "https://untrusted.example",
        "http://localhost.evil.example:3001",
        "null",
    ),
)
def test_v2_api_rejects_untrusted_cross_origin_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)

    preflight = client.options(
        "/api/v2/sessions",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
        },
    )
    response = client.get("/api/v2/sessions", headers={"Origin": origin})

    assert preflight.status_code == 400
    assert "access-control-allow-origin" not in preflight.headers
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_connection_refreshes_when_older_file_is_added_or_removed(
    tmp_path: Path,
) -> None:
    newest = _write_events(
        tmp_path,
        "newest",
        _event("newest", "session.started", "newest", {"session_id": "newest"}),
    )
    os.utime(newest, (200, 200))

    query = queries.get_query(tmp_path)
    assert query is not None
    assert query.con.execute("SELECT COUNT(*) FROM events").fetchone() == (1,)

    older = _write_events(
        tmp_path,
        "older",
        _event("older", "session.started", "older", {"session_id": "older"}),
    )
    os.utime(older, (100, 100))

    query = queries.get_query(tmp_path)
    assert query is not None
    assert query.con.execute("SELECT COUNT(*) FROM events").fetchone() == (2,)

    older.unlink()
    query = queries.get_query(tmp_path)
    assert query is not None
    assert query.con.execute("SELECT COUNT(*) FROM events").fetchone() == (1,)


def test_connection_reads_appends_without_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = _write_events(
        tmp_path,
        "session",
        _event("event-one", "session.started", "session", {"session_id": "session"}),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    def unexpected_refresh() -> None:
        pytest.fail("an append to an existing path must not rebuild DuckDB views")

    monkeypatch.setattr(query, "refresh", unexpected_refresh)
    with file.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                _event(
                    "event-two",
                    "session.completed",
                    "session",
                    {"session_id": "session", "status": "success"},
                )
            )
            + "\n"
        )

    same_query = queries.get_query(tmp_path)

    assert same_query is query
    assert query.con.execute("SELECT COUNT(*) FROM events").fetchone() == (2,)


def test_connection_reads_same_path_replacement_without_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = _write_events(
        tmp_path,
        "session",
        _event("old-event", "session.started", "session", {"session_id": "session"}),
    )
    original_stat = file.stat()
    original_size = original_stat.st_size
    query = queries.get_query(tmp_path)
    assert query is not None

    def unexpected_refresh() -> None:
        pytest.fail("a same-path replacement must not rebuild DuckDB views")

    monkeypatch.setattr(query, "refresh", unexpected_refresh)
    _write_events(
        tmp_path,
        "session",
        _event("new-event", "session.started", "session", {"session_id": "session"}),
    )
    assert file.stat().st_size == original_size
    os.utime(
        file,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )

    same_query = queries.get_query(tmp_path)

    assert same_query is query
    assert query.con.execute("SELECT event_id FROM events").fetchall() == [
        ("new-event",)
    ]


def test_connection_closes_on_empty_store_and_reopens_for_a_new_file(
    tmp_path: Path,
) -> None:
    file = _write_events(
        tmp_path,
        "first",
        _event("first", "session.started", "first", {"session_id": "first"}),
    )
    first_query = queries.get_query(tmp_path)
    assert first_query is not None

    file.unlink()
    assert queries.get_query(tmp_path) is None
    with pytest.raises(duckdb.ConnectionException):
        first_query.con.execute("SELECT 1")

    _write_events(
        tmp_path,
        "second",
        _event("second", "session.started", "second", {"session_id": "second"}),
    )
    second_query = queries.get_query(tmp_path)

    assert second_query is not None
    assert second_query is not first_query
    assert second_query.con.execute("SELECT event_id FROM events").fetchall() == [
        ("second",)
    ]


def test_api_dependency_and_queries_share_the_event_loop_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    query = SimpleNamespace(con=object())
    thread_ids: dict[str, int] = {}

    def fake_get_query(_events_dir: Path):
        thread_ids["dependency"] = threading.get_ident()
        return query

    def fake_list_session_rows(*_args: object, **_kwargs: object):
        thread_ids["list"] = threading.get_ident()
        return []

    def fake_list_middleware(*_args: object, **_kwargs: object):
        thread_ids["middleware"] = threading.get_ident()
        return {}

    def fake_count_session_rows(*_args: object, **_kwargs: object):
        thread_ids["count"] = threading.get_ident()
        return 0

    monkeypatch.setattr(queries, "get_query", fake_get_query)
    monkeypatch.setattr(queries, "list_session_rows", fake_list_session_rows)
    monkeypatch.setattr(queries, "list_middleware_by_session", fake_list_middleware)
    monkeypatch.setattr(queries, "count_session_rows", fake_count_session_rows)

    response = TestClient(app).get("/api/v2/sessions")

    assert response.status_code == 200
    assert len(set(thread_ids.values())) == 1


def test_both_query_dependencies_remain_async() -> None:
    assert inspect.iscoroutinefunction(get_query_or_none)
    assert inspect.iscoroutinefunction(get_query_or_404)


def test_blocks_only_includes_middleware_that_raised(tmp_path: Path) -> None:
    _write_events(
        tmp_path,
        "one",
        *_raising_middleware_events("one", "raises_here"),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    rows = queries.list_middleware_rows(
        query.con,
        limit=100,
        offset=0,
        blocks_only=True,
        sort_by=MiddlewareSortField.INVOCATIONS,
        order=SortOrder.DESC,
    )

    assert [(row["middleware_name"], row["blocks"]) for row in rows] == [
        ("raises_here", 1)
    ]


def test_middleware_stats_count_exact_distinct_sessions(tmp_path: Path) -> None:
    _write_events(
        tmp_path,
        "one",
        *_raising_middleware_events("one", "first"),
    )
    _write_events(
        tmp_path,
        "two",
        *_raising_middleware_events("two", "second"),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    stats = queries.get_middleware_stats(query.con)

    assert stats["total_middleware"] == 2
    assert stats["blocks"] == 2
    assert stats["sessions"] == 2


def test_verifier_decisions_classify_as_verifier_kind(tmp_path: Path) -> None:
    _write_events(
        tmp_path,
        "one",
        *_verifier_decision_events("one", "approve_charge", "accept"),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    rows = queries.list_middleware_rows(
        query.con,
        limit=100,
        offset=0,
        sort_by=MiddlewareSortField.INVOCATIONS,
        order=SortOrder.DESC,
    )

    assert [
        row["kind"] for row in rows if row["middleware_name"] == "approve_charge"
    ] == ["verifier"]


def test_verifier_actions_normalize_to_guard_vocabulary(tmp_path: Path) -> None:
    _write_events(
        tmp_path, "allow", *_verifier_decision_events("allow", "allower", "accept")
    )
    _write_events(
        tmp_path,
        "transform",
        *_verifier_decision_events("transform", "overrider", "accept", overridden=True),
    )
    _write_events(
        tmp_path, "block", *_verifier_decision_events("block", "decliner", "decline")
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    rows = {
        row["middleware_name"]: row
        for row in queries.list_middleware_rows(
            query.con,
            limit=100,
            offset=0,
            sort_by=MiddlewareSortField.INVOCATIONS,
            order=SortOrder.DESC,
        )
    }

    assert (rows["allower"]["allows"], rows["allower"]["blocks"]) == (1, 0)
    assert (rows["overrider"]["transforms"], rows["overrider"]["blocks"]) == (1, 0)
    assert rows["decliner"]["blocks"] == 1


def test_verifier_reject_marks_session_blocked(tmp_path: Path) -> None:
    _write_events(
        tmp_path,
        "rejected",
        *_verifier_decision_events("rejected", "gatekeeper", "decline"),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    rows = queries.list_session_rows(query.con)

    assert [row["status"] for row in rows if row["session_id"] == "rejected"] == [
        "Blocked"
    ]


@pytest.mark.parametrize("crash", [False, True], ids=["decline", "crash"])
def test_wrapper_outside_a_failing_verifier_is_not_marked_blocked(
    tmp_path: Path, crash: bool
) -> None:
    """A verifier's own decline/crash never lets its node run, so there is no
    node.failure/llm.failure to excuse a plain middleware wrapped around it --
    the exact gap that let a stacked wrapper misread as having blocked the
    call it merely sat outside of.
    """
    _write_events(
        tmp_path,
        "one",
        *_verifier_stack_events("one", "outer_wrapper", "the_verifier", crash=crash),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    rows = {
        row["middleware_name"]: row
        for row in queries.list_middleware_rows(
            query.con,
            limit=100,
            offset=0,
            sort_by=MiddlewareSortField.INVOCATIONS,
            order=SortOrder.DESC,
        )
    }

    assert (
        rows["outer_wrapper"]["blocks"],
        rows["outer_wrapper"]["interruptions"],
    ) == (
        0,
        1,
    )
    assert (rows["the_verifier"]["blocks"], rows["the_verifier"]["interruptions"]) == (
        1,
        0,
    )


def _stacked_failure_events(
    session_id: str,
    layers: list[tuple[str, bool]],
    *,
    node_failure_message: str | None = None,
) -> list[dict[str, object]]:
    """Middleware ``layers`` (outermost first, each ``(name, raised_here)``) on one node,
    all failing with the same message, after an optional ``node.failure`` with that message."""
    node_id = f"node-{session_id}"
    message = "timed out"
    events = [
        _event(
            f"session-{session_id}",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": f"flow-{session_id}"},
        ),
        _event(
            f"node-{session_id}",
            "node.creation",
            session_id,
            {"node_id": node_id, "name": node_id, "node_type": "Agent"},
        ),
    ]
    if node_failure_message is not None:
        events.append(
            _event(
                f"node-failure-{session_id}",
                "node.failure",
                session_id,
                {
                    "spatial_parent_type": "node",
                    "parent_type": "node",
                    "parent_node_id": node_id,
                    "exception_name": "TimeoutError",
                    "exception_message": node_failure_message,
                },
            )
        )
    for name, raised_here in reversed(layers):
        relationship = {
            "spatial_parent_type": "node_and_middleware",
            "spatial_parent_node_id": node_id,
            "parent_type": "middleware",
            "parent_middleware_type_id": f"type-{name}",
            "parent_middleware_invoke_id": f"invoke-{name}",
        }
        events.extend(
            [
                _event(
                    f"creation-{name}",
                    "middleware.creation",
                    session_id,
                    {"middleware_type_id": f"type-{name}", "middleware_name": name},
                ),
                _event(
                    f"failure-{name}",
                    "middleware.failure",
                    session_id,
                    {
                        **relationship,
                        "exception_name": "TimeoutError",
                        "exception_message": message,
                        "raised_here": raised_here,
                    },
                ),
            ]
        )
    return events


def _middleware_rows_by_name(tmp_path: Path) -> dict[str, dict[str, object]]:
    query = queries.get_query(tmp_path)
    assert query is not None
    return {
        row["middleware_name"]: row
        for row in queries.list_middleware_rows(
            query.con,
            limit=100,
            offset=0,
            sort_by=MiddlewareSortField.INVOCATIONS,
            order=SortOrder.DESC,
        )
    }


def test_passthrough_wrapper_around_a_blocking_middleware_is_not_a_block(
    tmp_path: Path,
) -> None:
    _write_events(
        tmp_path,
        "one",
        *_stacked_failure_events(
            "one", [("outer_audit", False), ("policy_block", True)]
        ),
    )

    rows = _middleware_rows_by_name(tmp_path)

    assert (rows["outer_audit"]["blocks"], rows["outer_audit"]["interruptions"]) == (
        0,
        1,
    )
    assert (rows["policy_block"]["blocks"], rows["policy_block"]["interruptions"]) == (
        1,
        0,
    )


def test_middleware_raising_its_own_exception_with_a_callee_message_is_a_block(
    tmp_path: Path,
) -> None:
    _write_events(
        tmp_path,
        "one",
        *_stacked_failure_events(
            "one", [("own_timeout", True)], node_failure_message="timed out"
        ),
    )

    rows = _middleware_rows_by_name(tmp_path)

    assert (rows["own_timeout"]["blocks"], rows["own_timeout"]["interruptions"]) == (
        1,
        0,
    )


def test_query_failures_emit_structured_error_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    _write_events(
        tmp_path,
        "broken",
        _event(
            "broken",
            "session.started",
            "broken",
            {"session_id": "broken", "flow_name": "broken"},
        ),
    )

    def fail(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        raise RuntimeError("duckdb exploded")

    set_debug(False)
    monkeypatch.setattr(queries, "list_session_rows", fail)

    response = TestClient(app).get("/api/v2/sessions")

    assert response.status_code == 500
    payload = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert payload["level"] == "error"
    assert payload["event"] == "query_failed"
    assert payload["path"] == "/api/v2/sessions"
    assert payload["error_type"] == "RuntimeError"
    assert payload["error"] == "duckdb exploded"


def _llm_session_events(
    session_id: str,
    node_id: str,
    llm_id: str,
    total_cost: float | None,
) -> list[dict[str, object]]:
    """Minimal event stream for a session with one LLM response.

    ``total_cost`` is passed through unchanged so callers can write either a
    known value or ``None`` (unpriced model) and verify how the API renders it.
    """
    stamp = "2026-01-01T00:00:00+00:00"
    return [
        _event(
            f"started-{session_id}",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": f"flow-{session_id}"},
            stamp=stamp,
        ),
        _event(
            f"node-{session_id}",
            "node.creation",
            session_id,
            {"node_id": node_id, "name": "agent", "node_type": "Agent"},
            stamp=stamp,
        ),
        _event(
            f"llm-creation-{session_id}",
            "llm.creation",
            session_id,
            {"llm_id": llm_id, "model_provider": "openai", "model_name": "gpt-4o"},
            stamp=stamp,
        ),
        _event(
            f"llm-response-{session_id}",
            "llm.response",
            session_id,
            {
                "spatial_parent_node_id": node_id,
                "parent_llm_type_id": llm_id,
                "input_tokens": 10,
                "output_tokens": 5,
                "total_cost": total_cost,
                "message_input": [{"role": "user", "content": "hi"}],
                "output": {"role": "assistant", "content": "hello"},
            },
            stamp=stamp,
        ),
        _event(
            f"completed-{session_id}",
            "session.completed",
            session_id,
            {"status": "success", "duration_seconds": 1.0},
            stamp=stamp,
        ),
    ]


def test_null_cost_surfaces_as_null_in_session_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed pricing lookup must not silently render as $0.00.

    When every LLM call in a session has total_cost=NULL (unpriced model),
    the session-list endpoint must return total_cost=null, not 0.0.
    """
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    _write_events(
        tmp_path,
        "unpriced",
        *_llm_session_events("unpriced", "node-u", "llm-u", total_cost=None),
    )

    response = TestClient(app).get("/api/v2/sessions")

    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["total_cost"] is None, (
        f"expected null for unpriced model, got {rows[0]['total_cost']!r}"
    )


def test_zero_cost_surfaces_as_zero_in_session_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuinely free call must still render as $0.00, not null."""
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    _write_events(
        tmp_path,
        "free",
        *_llm_session_events("free", "node-f", "llm-f", total_cost=0.0),
    )

    response = TestClient(app).get("/api/v2/sessions")

    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["total_cost"] == 0.0, (
        f"expected 0.0 for a free call, got {rows[0]['total_cost']!r}"
    )


def test_null_cost_surfaces_as_null_in_llm_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """total_cost=null must pass through the LLM-traces endpoint unchanged."""
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    _write_events(
        tmp_path,
        "trace-unpriced",
        *_llm_session_events("trace-unpriced", "node-t", "llm-t", total_cost=None),
    )

    response = TestClient(app).get("/api/v2/llm-traces")

    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["total_cost"] is None, (
        f"expected null for unpriced trace, got {rows[0]['total_cost']!r}"
    )


def _llm_failure_session_events(
    session_id: str,
    node_id: str,
    llm_id: str,
) -> list[dict[str, object]]:
    """Minimal event stream for a session with one LLM failure.

    The failure row has no total_cost in the raw event; the CTE should
    return 0.0 (nothing is billed for a call that never came back).
    """
    stamp = "2026-01-01T00:00:00+00:00"
    return [
        _event(
            f"started-{session_id}",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": f"flow-{session_id}"},
            stamp=stamp,
        ),
        _event(
            f"node-{session_id}",
            "node.creation",
            session_id,
            {"node_id": node_id, "name": "agent", "node_type": "Agent"},
            stamp=stamp,
        ),
        _event(
            f"llm-creation-{session_id}",
            "llm.creation",
            session_id,
            {"llm_id": llm_id, "model_provider": "openai", "model_name": "gpt-4o"},
            stamp=stamp,
        ),
        _event(
            f"llm-failure-{session_id}",
            "llm.failure",
            session_id,
            {
                "spatial_parent_node_id": node_id,
                "parent_llm_type_id": llm_id,
                "message_input": [{"role": "user", "content": "hi"}],
                "exception_name": "TimeoutError",
                "exception_message": "request timed out",
            },
            stamp=stamp,
        ),
    ]


def test_failed_call_cost_surfaces_as_zero_in_llm_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed LLM call must render total_cost as 0.0, not null.

    Nothing is billed for a call that never returned a response. Returning
    null here would be misleading -- it reads as "pricing unknown" when the
    correct meaning is "$0.00 was charged."
    """
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    _write_events(
        tmp_path,
        "failed-call",
        *_llm_failure_session_events("failed-call", "node-f", "llm-f"),
    )

    response = TestClient(app).get("/api/v2/llm-traces")

    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["total_cost"] == 0.0, (
        f"expected 0.0 for failed call, got {rows[0]['total_cost']!r}"
    )


# ================= decision.* rollups =================

_DECISION_SESSION = "11111111-2222-3333-4444-555555555555"
_DECISION_NODE = "decision-node"
_AGENT_NODE = "agent-node"


def _decision_session_events(
    session_id: str, *, with_llm: bool = False
) -> list[dict[str, object]]:
    """A session whose Tool node made one decision request, optionally plus an
    Agent node with one LLM response."""
    on_decision_node = {
        "spatial_parent_type": "node",
        "spatial_parent_node_id": _DECISION_NODE,
        "parent_type": "node",
        "parent_node_id": _DECISION_NODE,
    }
    events = [
        _event(
            "started",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": "triage"},
        ),
        _event(
            "creation",
            "node.creation",
            session_id,
            {"node_id": _DECISION_NODE, "name": "Triage Ticket", "node_type": "Tool"},
        ),
        _event(
            "decision-invocation",
            "decision.invocation",
            session_id,
            {
                **on_decision_node,
                "decision_id": "d1",
                "model_name": "jev-latest",
                "state": "Help!",
                "questions": {"is_urgent": {"type": "predicate"}},
            },
        ),
        _event(
            "decision-response",
            "decision.response",
            session_id,
            {
                **on_decision_node,
                "decision_id": "d1",
                "model_name": "jev-latest",
                "reported_model_name": "jev-1.13.0",
                "provider": "TypeSafe",
                "answers": {"is_urgent": {"probability": 0.93}},
                "input_tokens": 296,
                "output_tokens": 20,
                "total_cost": 0.5,
                "latency": 9.0,
            },
        ),
        _event(
            "completed",
            "session.completed",
            session_id,
            {"status": "success", "duration_seconds": 1.0},
        ),
    ]
    if with_llm:
        events += [
            _event(
                "agent-creation",
                "node.creation",
                session_id,
                {"node_id": _AGENT_NODE, "name": "Agent", "node_type": "Agent"},
            ),
            _event(
                "llm-response",
                "llm.response",
                session_id,
                {
                    "spatial_parent_type": "node",
                    "spatial_parent_node_id": _AGENT_NODE,
                    "parent_type": "llm",
                    "parent_llm_type_id": "llm-type",
                    "parent_llm_invoke_id": "llm-call",
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "total_cost": 0.25,
                },
            ),
        ]
    return events


def test_session_totals_include_a_decision_only_session(tmp_path: Path) -> None:
    _write_events(
        tmp_path, _DECISION_SESSION, *_decision_session_events(_DECISION_SESSION)
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    row = queries.get_session_row(query.con, _DECISION_SESSION)

    assert row is not None
    assert row["total_cost"] == pytest.approx(0.5)
    assert row["input_tokens"] == 296
    assert row["output_tokens"] == 20


def test_session_totals_add_decisions_to_llm_calls(tmp_path: Path) -> None:
    _write_events(
        tmp_path,
        _DECISION_SESSION,
        *_decision_session_events(_DECISION_SESSION, with_llm=True),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    row = queries.get_session_row(query.con, _DECISION_SESSION)
    stats = queries.get_session_stats(query.con)

    assert row is not None
    assert row["total_cost"] == pytest.approx(0.75)
    assert row["input_tokens"] == 396
    assert row["output_tokens"] == 30
    assert stats["total_cost"] == pytest.approx(0.75)


def test_session_with_unpriced_decisions_has_null_cost(tmp_path: Path) -> None:
    events = _decision_session_events(_DECISION_SESSION)
    for event in events:
        if event["event_type"] == "decision.response":
            event["payload"]["total_cost"] = None  # type: ignore[index]
    _write_events(tmp_path, _DECISION_SESSION, *events)
    query = queries.get_query(tmp_path)
    assert query is not None

    row = queries.get_session_row(query.con, _DECISION_SESSION)

    assert row is not None
    assert row["total_cost"] is None
    assert row["input_tokens"] == 296


def test_node_totals_include_decisions_keyed_by_their_node(tmp_path: Path) -> None:
    _write_events(
        tmp_path,
        _DECISION_SESSION,
        *_decision_session_events(_DECISION_SESSION, with_llm=True),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    totals = {
        r["node_id"]: r
        for r in queries.list_llm_totals_by_node(query.con, _DECISION_SESSION)
    }

    assert totals[_DECISION_NODE]["total_cost"] == pytest.approx(0.5)
    assert totals[_DECISION_NODE]["input_tokens"] == 296
    assert totals[_DECISION_NODE]["output_tokens"] == 20
    assert totals[_DECISION_NODE]["model_name"] == "jev-1.13.0"
    assert totals[_DECISION_NODE]["model_provider"] == "TypeSafe"
    assert totals[_AGENT_NODE]["total_cost"] == pytest.approx(0.25)
    for node_id, expected in totals.items():
        assert queries.list_llm_totals_by_node(
            query.con, _DECISION_SESSION, node_id
        ) == [expected]
    assert (
        queries.list_llm_totals_by_node(query.con, _DECISION_SESSION, "missing") == []
    )


def test_tool_node_detail_and_graph_show_decision_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_events(
        tmp_path, _DECISION_SESSION, *_decision_session_events(_DECISION_SESSION)
    )
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)

    detail = client.get(
        f"/api/v2/sessions/{_DECISION_SESSION}/nodes/{_DECISION_NODE}"
    ).json()
    [graph_node] = client.get(f"/api/v2/sessions/{_DECISION_SESSION}/graph").json()[
        "nodes"
    ]

    for node in (detail, graph_node):
        assert node["total_cost"] == pytest.approx(0.5)
        assert node["input_tokens"] == 296
        assert node["output_tokens"] == 20
        assert node["model_name"] == "jev-1.13.0"
        assert node["model_provider"] == "TypeSafe"
        # decision latency (9.0) is nested inside the node, never added to it
        assert node["latency_seconds"] != pytest.approx(9.0)


_ON_DECISION_NODE = {
    "spatial_parent_type": "node",
    "spatial_parent_node_id": _DECISION_NODE,
    "parent_type": "node",
    "parent_node_id": _DECISION_NODE,
}
_QUESTIONS = {
    "is_urgent": {
        "type": "predicate",
        "name": "is_urgent",
        "instructions": "Is the ticket urgent?",
    },
    "team": {
        "type": "choice",
        "name": "team",
        "instructions": "Which team owns it?",
        "choices": [{"value": "billing"}, {"value": "support"}],
    },
}
_ANSWERS = {
    "is_urgent": {"probability": 0.93},
    "team": {
        "choice": "billing",
        "confidence": 0.8,
        "probabilities": {"billing": 0.9, "support": 0.1},
    },
}


def _decision_call_events(
    session_id: str, decision_id: str, outcome: str | None, stamp: str
) -> list[dict[str, object]]:
    """One decision request on the decision node, ending in ``outcome``
    (``"response"``, ``"failure"``, or None for a request still in flight)."""
    common = {**_ON_DECISION_NODE, "decision_id": decision_id, "model_name": "jev"}
    events = [
        _event(
            f"{decision_id}-invocation",
            "decision.invocation",
            session_id,
            {**common, "state": "Help!", "questions": _QUESTIONS},
            stamp=stamp,
        )
    ]
    if outcome == "response":
        payload = {
            **common,
            "reported_model_name": "jev-1.13.0",
            "provider": "TypeSafe",
            "answers": _ANSWERS,
            "input_tokens": 296,
            "output_tokens": 20,
            "total_cost": 0.5,
            "latency": 1.5,
        }
    elif outcome == "failure":
        payload = {
            **common,
            "exception_name": "DecisionProviderError",
            "exception_message": "upstream timed out",
        }
    else:
        return events
    events.append(
        _event(
            f"{decision_id}-{outcome}",
            f"decision.{outcome}",
            session_id,
            payload,
            stamp=stamp,
        )
    )
    return events


def test_list_decision_calls_returns_questions_and_answers(tmp_path: Path) -> None:
    _write_events(
        tmp_path,
        _DECISION_SESSION,
        *_decision_call_events(
            _DECISION_SESSION, "d1", "response", "2026-01-01T00:00:01+00:00"
        ),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    calls = queries.list_decision_calls(query.con, _DECISION_SESSION, _DECISION_NODE)

    assert calls == [
        {
            "decision_id": "d1",
            "status": "success",
            "model_name": "jev-1.13.0",
            "provider": "TypeSafe",
            "questions": list(_QUESTIONS.values()),
            "answers": _ANSWERS,
            "error": None,
            "input_tokens": 296,
            "output_tokens": 20,
            "total_cost": pytest.approx(0.5),
            "latency_seconds": pytest.approx(1.5),
        }
    ]


def test_list_decision_calls_orders_requests_and_reports_their_status(
    tmp_path: Path,
) -> None:
    _write_events(
        tmp_path,
        _DECISION_SESSION,
        *_decision_call_events(
            _DECISION_SESSION, "running", None, "2026-01-01T00:00:03+00:00"
        ),
        *_decision_call_events(
            _DECISION_SESSION, "failed", "failure", "2026-01-01T00:00:02+00:00"
        ),
        *_decision_call_events(
            _DECISION_SESSION, "answered", "response", "2026-01-01T00:00:01+00:00"
        ),
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    calls = queries.list_decision_calls(query.con, _DECISION_SESSION, _DECISION_NODE)
    missing = queries.list_decision_calls(query.con, _DECISION_SESSION, "other-node")

    assert [(c["decision_id"], c["status"]) for c in calls] == [
        ("answered", "success"),
        ("failed", "failure"),
        ("running", "running"),
    ]
    failed, running = calls[1], calls[2]
    assert failed["error"] == "DecisionProviderError: upstream timed out"
    assert failed["answers"] is None
    assert failed["model_name"] == "jev"
    assert running["answers"] is None and running["error"] is None
    assert running["questions"] == list(_QUESTIONS.values())
    assert missing == []


def test_node_detail_lists_decisions_on_the_decision_node_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_events(
        tmp_path,
        _DECISION_SESSION,
        *_decision_session_events(_DECISION_SESSION, with_llm=True),
    )
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)

    decision = client.get(
        f"/api/v2/sessions/{_DECISION_SESSION}/nodes/{_DECISION_NODE}"
    ).json()
    agent = client.get(
        f"/api/v2/sessions/{_DECISION_SESSION}/nodes/{_AGENT_NODE}"
    ).json()

    [call] = decision["decisions"]
    assert call["decision_id"] == "d1"
    assert call["status"] == "success"
    assert call["answers"] == {"is_urgent": {"probability": 0.93}}
    assert agent["decisions"] == []


_PLAIN_TOOL_NODE = "plain-tool-node"


def _agent_calling_a_decision_node_events(session_id: str) -> list[dict[str, object]]:
    """An agent that calls the decision node as a tool, which made one failed and
    one answered request, plus a plain tool at the root."""
    events: list[dict[str, object]] = [
        _event(
            "started",
            "session.started",
            session_id,
            {"session_id": session_id, "flow_name": "support"},
        ),
        *(
            _event(
                f"creation-{node_id}",
                "node.creation",
                session_id,
                {"node_id": node_id, "name": name, "node_type": node_type},
            )
            for node_id, name, node_type in (
                (_AGENT_NODE, "Support Agent", "Agent"),
                (_DECISION_NODE, "Triage Ticket", "Tool"),
                (_PLAIN_TOOL_NODE, "Lookup", "Tool"),
            )
        ),
        *(
            _event(
                f"{event_type}-decision",
                event_type,
                session_id,
                {
                    "parent_type": "node",
                    "parent_node_id": _DECISION_NODE,
                    "spatial_parent_type": "node",
                    "spatial_parent_node_id": _AGENT_NODE,
                },
            )
            for event_type in ("node.started", "node.invocation")
        ),
    ]
    events += _decision_call_events(
        session_id, "failed", "failure", "2026-01-01T00:00:01+00:00"
    )
    events += _decision_call_events(
        session_id, "answered", "response", "2026-01-01T00:00:02+00:00"
    )
    return events


def _flatten(tree: list[dict[str, object]]) -> list[dict[str, object]]:
    nodes = []
    for node in tree:
        nodes.append(node)
        nodes += _flatten(node["children"])  # type: ignore[arg-type]
    return nodes


def test_session_tree_flags_only_the_decision_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_events(
        tmp_path,
        _DECISION_SESSION,
        *_agent_calling_a_decision_node_events(_DECISION_SESSION),
    )
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)

    tree = client.get(f"/api/v2/sessions/{_DECISION_SESSION}").json()["tree"]
    nodes = _flatten(tree)

    assert sorted(n["node_id"] for n in nodes) == sorted(
        [_AGENT_NODE, _DECISION_NODE, _PLAIN_TOOL_NODE]
    )
    flags = {n["node_id"]: n["is_decision"] for n in nodes}
    assert flags == {
        _AGENT_NODE: False,
        _DECISION_NODE: True,
        _PLAIN_TOOL_NODE: False,
    }
    [agent] = [n for n in tree if n["node_id"] == _AGENT_NODE]
    assert [c["node_id"] for c in agent["children"]] == [_DECISION_NODE]


def test_node_detail_flags_only_the_decision_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_events(
        tmp_path,
        _DECISION_SESSION,
        *_agent_calling_a_decision_node_events(_DECISION_SESSION),
    )
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)

    def is_decision(node_id: str) -> bool:
        return client.get(
            f"/api/v2/sessions/{_DECISION_SESSION}/nodes/{node_id}"
        ).json()["is_decision"]

    assert is_decision(_DECISION_NODE) is True
    assert is_decision(_PLAIN_TOOL_NODE) is False
    assert is_decision(_AGENT_NODE) is False


_BLOCKED_SESSION = "33333333-4444-5555-6666-777777777777"


def test_node_blocked_by_its_own_middleware_nests_under_its_caller_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``@wrap_node`` guard on ``worker`` asks ``judge``, then raises before
    ``worker`` runs, so ``worker`` records only that it started and its failed
    destruction."""

    def node_event(
        event_type: str, node_id: str, spatial: dict[str, object], **payload: object
    ) -> dict[str, object]:
        return _event(
            f"{event_type}-{node_id}",
            event_type,
            _BLOCKED_SESSION,
            {"parent_type": "node", "parent_node_id": node_id, **spatial, **payload},
        )

    root = {"spatial_parent_type": "node", "spatial_parent_node_id": None}
    from_orchestrator = {
        "spatial_parent_type": "node",
        "spatial_parent_node_id": "orchestrator",
    }
    from_guard = {
        "spatial_parent_type": "node_and_middleware",
        "spatial_parent_node_id": "worker",
        "spatial_parent_middleware_invoke_id": "guard-call",
    }
    _write_events(
        tmp_path,
        _BLOCKED_SESSION,
        _event(
            "session.started",
            "session.started",
            _BLOCKED_SESSION,
            {"session_id": _BLOCKED_SESSION},
        ),
        *(
            _event(
                f"node.creation-{node_id}",
                "node.creation",
                _BLOCKED_SESSION,
                {"node_id": node_id, "name": node_id, "node_type": "Agent"},
            )
            for node_id in ("orchestrator", "worker", "judge")
        ),
        node_event("node.started", "orchestrator", root),
        node_event("node.started", "worker", from_orchestrator),
        node_event("node.started", "judge", from_guard),
        node_event("node.destruction", "judge", from_guard, status="success"),
        node_event("node.destruction", "worker", from_orchestrator, status="failure"),
        node_event("node.destruction", "orchestrator", root, status="failure"),
    )
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)

    tree = client.get(f"/api/v2/sessions/{_BLOCKED_SESSION}").json()["tree"]
    graph = client.get(f"/api/v2/sessions/{_BLOCKED_SESSION}/graph").json()
    edges = graph["edges"]

    [orchestrator] = tree
    [worker] = orchestrator["children"]
    [judge] = worker["children"]
    assert [orchestrator["node_id"], worker["node_id"], judge["node_id"]] == [
        "orchestrator",
        "worker",
        "judge",
    ]
    assert (orchestrator["failed"], worker["failed"], judge["failed"]) == (
        True,
        True,
        False,
    )
    assert {edge["target"]: edge["source"] for edge in edges} == {
        "orchestrator": None,
        "worker": "orchestrator",
        "judge": "worker",
    }
    entry_flags = {"orchestrator": True, "worker": False, "judge": False}
    assert {n["node_id"]: n["is_entry_point"] for n in _flatten(tree)} == entry_flags
    assert {n["id"]: n["is_entry_point"] for n in graph["nodes"]} == entry_flags


_ENTRY_SESSION = "44444444-5555-6666-7777-888888888888"


@pytest.mark.parametrize("entry_type", ["Tool", "Agent"])
def test_tree_and_graph_flag_the_same_entry_point(
    entry_type: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the entry point is flagged, whether a function node or an agent. A
    tree root is not one when its parent is a node the tree drops, nor when
    only its creation is recorded so far."""

    def creation(node_id: str, node_type: str) -> dict[str, object]:
        return _event(
            f"node.creation-{node_id}",
            "node.creation",
            _ENTRY_SESSION,
            {"node_id": node_id, "name": node_id, "node_type": node_type},
        )

    def started(node_id: str, parent: str | None) -> dict[str, object]:
        return _event(
            f"node.started-{node_id}",
            "node.started",
            _ENTRY_SESSION,
            {
                "parent_type": "node",
                "parent_node_id": node_id,
                "spatial_parent_type": "node",
                "spatial_parent_node_id": parent,
            },
        )

    _write_events(
        tmp_path,
        _ENTRY_SESSION,
        _event(
            "session.started",
            "session.started",
            _ENTRY_SESSION,
            {"session_id": _ENTRY_SESSION},
        ),
        creation("entry", entry_type),
        creation("helper", "Agent"),
        creation("router", "Other"),
        creation("routed", "Tool"),
        creation("not_started", "Tool"),
        started("entry", None),
        started("helper", "entry"),
        started("router", "entry"),
        started("routed", "router"),
    )
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)

    tree = client.get(f"/api/v2/sessions/{_ENTRY_SESSION}").json()["tree"]
    graph = client.get(f"/api/v2/sessions/{_ENTRY_SESSION}/graph").json()

    # routed and not_started are tree roots too, for the reasons above.
    assert sorted(n["node_id"] for n in tree) == ["entry", "not_started", "routed"]
    tree_flags = {n["node_id"]: n["is_entry_point"] for n in _flatten(tree)}
    assert tree_flags == {
        "entry": True,
        "helper": False,
        "routed": False,
        "not_started": False,
    }
    graph_flags = {n["id"]: n["is_entry_point"] for n in graph["nodes"]}
    assert graph_flags == {**tree_flags, "router": False}
    # not_started's edge has a null source too, but no caller was recorded.
    root_edges = {e["target"] for e in graph["edges"] if e["source"] is None}
    assert root_edges == {"entry", "not_started"}


_BLOCKED_ENTRY_SESSION = "55555555-6666-7777-8888-999999999999"


def test_entry_point_blocked_before_it_ran_is_still_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``@wrap_node`` guard on the entry point raises before it runs, so no
    ``node.invocation`` is emitted and only its ``node.destruction`` records the
    null parent."""
    _write_events(
        tmp_path,
        _BLOCKED_ENTRY_SESSION,
        _event(
            "session.started",
            "session.started",
            _BLOCKED_ENTRY_SESSION,
            {"session_id": _BLOCKED_ENTRY_SESSION},
        ),
        _event(
            "node.creation-guarded",
            "node.creation",
            _BLOCKED_ENTRY_SESSION,
            {"node_id": "guarded", "name": "guarded", "node_type": "Agent"},
        ),
        _event(
            "node.destruction-guarded",
            "node.destruction",
            _BLOCKED_ENTRY_SESSION,
            {
                "parent_type": "node",
                "parent_node_id": "guarded",
                "spatial_parent_type": "node",
                "spatial_parent_node_id": None,
                "status": "failure",
            },
        ),
    )
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)

    tree = client.get(f"/api/v2/sessions/{_BLOCKED_ENTRY_SESSION}").json()["tree"]
    graph = client.get(f"/api/v2/sessions/{_BLOCKED_ENTRY_SESSION}/graph").json()

    [guarded] = tree
    assert (guarded["node_id"], guarded["failed"], guarded["is_entry_point"]) == (
        "guarded",
        True,
        True,
    )
    [graph_node] = graph["nodes"]
    assert (graph_node["id"], graph_node["is_entry_point"]) == ("guarded", True)


_ERROR_SESSION = "66666666-6666-4666-8666-666666666666"


def _raised(name: str) -> dict[str, object]:
    return {
        "exception_name": name,
        "exception_message": f"{name} message",
        "traceback": f"{name} traceback",
    }


def _node_outcome(
    client: TestClient, tmp_path: Path, node_type: str, *outcome: dict[str, object]
) -> dict[str, object]:
    """Seed one node that ends with the ``outcome`` events, one second apart, and
    return its detail once the tree and the graph agree with its status and
    attempts. A ``node.invocation`` among them starts another attempt."""
    root = {
        "parent_type": "node",
        "parent_node_id": "node",
        "spatial_parent_type": "node",
        "spatial_parent_node_id": None,
    }
    attempt = 1
    seeded = []
    for event in outcome:
        if event["event_type"] == "node.invocation":
            attempt += 1
        seeded.append({**event, "invocation_id": f"attempt-{attempt}"})
    _write_events(
        tmp_path,
        _ERROR_SESSION,
        _event(
            "session.started",
            "session.started",
            _ERROR_SESSION,
            {"session_id": _ERROR_SESSION},
        ),
        _event(
            "node.creation",
            "node.creation",
            _ERROR_SESSION,
            {"node_id": "node", "name": "node", "node_type": node_type},
        ),
        _event(
            "node.invocation",
            "node.invocation",
            _ERROR_SESSION,
            {**root, "args": [], "kwargs": {}, "invocation_id": "attempt-1"},
        ),
        *(
            _event(
                f"outcome-{second}",
                str(event["event_type"]),
                _ERROR_SESSION,
                {**root, **{k: v for k, v in event.items() if k != "event_type"}},
                stamp=f"2026-01-01T00:00:0{second}+00:00",
            )
            for second, event in enumerate(seeded, start=1)
        ),
    )
    session_url = f"/api/v2/sessions/{_ERROR_SESSION}"
    detail = client.get(f"{session_url}/nodes/node").json()
    [tree_node] = client.get(session_url).json()["tree"]
    [graph_node] = client.get(f"{session_url}/graph").json()["nodes"]
    assert graph_node["status"] == detail["status"]
    assert tree_node["failed"] == (detail["status"] == "failure")
    assert (
        tree_node["attempt_count"]
        == graph_node["attempt_count"]
        == len(detail["attempts"])
    )
    return detail


@pytest.mark.parametrize("node_type", ["Agent", "Tool"])
@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        pytest.param(
            [
                {"event_type": "node.failure", **_raised("ValueError")},
                {
                    "event_type": "node.destruction",
                    "status": "failure",
                    **_raised("ValueError"),
                },
            ],
            "ValueError",
            id="raised",
        ),
        pytest.param(
            [
                {"event_type": "node.failure", **_raised("ValueError")},
                {
                    "event_type": "node.destruction",
                    "status": "failure",
                    **_raised("RuntimeError"),
                },
            ],
            "RuntimeError",
            id="middleware-changed-the-exception",
        ),
        pytest.param(
            [
                {
                    "event_type": "node.destruction",
                    "status": "failure",
                    **_raised("VerifierRejectedError"),
                },
            ],
            "VerifierRejectedError",
            id="stopped-before-it-ran",
        ),
        pytest.param(
            [
                {"event_type": "node.failure", **_raised("ValueError")},
                {"event_type": "node.failure", **_raised("KeyError")},
            ],
            "KeyError",
            id="cancelled-during-a-retry",
        ),
    ],
)
def test_failed_node_detail_has_the_exception_that_ended_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    node_type: str,
    outcome: list[dict[str, object]],
    expected: str,
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    detail = _node_outcome(TestClient(app), tmp_path, node_type, *outcome)

    assert detail["status"] == "failure"
    assert detail["error"] == {
        "name": expected,
        "message": f"{expected} message",
        "traceback": f"{expected} traceback",
    }
    assert detail["tool_output"] is None


def test_node_that_recovered_on_a_retry_is_a_success_without_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    detail = _node_outcome(
        TestClient(app),
        tmp_path,
        "Tool",
        {"event_type": "node.failure", **_raised("ValueError")},
        {"event_type": "node.response", "response": 19.99},
        {"event_type": "node.destruction", "status": "success", "response": 19.99},
    )

    assert (detail["status"], detail["error"]) == ("success", None)
    assert detail["tool_output"] == 19.99


def test_tool_that_returns_an_error_shaped_dict_has_no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    response = {"type": "InventoryStatus", "message": "X-42 is in stock"}

    detail = _node_outcome(
        TestClient(app),
        tmp_path,
        "Tool",
        {"event_type": "node.response", "response": response},
        {"event_type": "node.destruction", "status": "success", "response": response},
    )

    assert (detail["status"], detail["error"]) == ("success", None)
    assert detail["tool_output"] == response


def _attempts(
    detail: dict[str, object],
) -> list[tuple[str, str | None, float | None]]:
    """Each attempt as (status, exception name, seconds it ran or None)."""
    return [
        (
            a["status"],
            a["error"] and a["error"]["name"],
            a["ended_at"] and a["ended_at"] - a["started_at"],
        )
        for a in detail["attempts"]
    ]


def test_node_that_recovered_on_a_retry_lists_each_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    detail = _node_outcome(
        TestClient(app),
        tmp_path,
        "Tool",
        {"event_type": "node.failure", **_raised("SiteDown")},
        {"event_type": "node.invocation"},
        {"event_type": "node.failure", **_raised("SiteDown")},
        {"event_type": "node.invocation"},
        {"event_type": "node.response", "response": "In transit"},
        {
            "event_type": "node.destruction",
            "status": "success",
            "response": "In transit",
        },
    )

    assert (detail["status"], detail["error"]) == ("success", None)
    assert _attempts(detail) == [
        ("failure", "SiteDown", 1.0),
        ("failure", "SiteDown", 1.0),
        ("success", None, 1.0),
    ]
    assert detail["attempts"][0]["error"] == {
        "name": "SiteDown",
        "message": "SiteDown message",
        "traceback": None,
    }


def test_retries_that_run_out_keep_each_attempt_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Retry`` raises its own error over the last attempt's, so the attempts are
    the only place the exception the node's body raised still appears."""
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    detail = _node_outcome(
        TestClient(app),
        tmp_path,
        "Tool",
        {"event_type": "node.failure", **_raised("TimeoutError")},
        {"event_type": "node.invocation"},
        {"event_type": "node.failure", **_raised("TimeoutError")},
        {
            "event_type": "node.destruction",
            "status": "failure",
            **_raised("RetryError"),
        },
    )

    assert detail["error"]["name"] == "RetryError"
    assert _attempts(detail) == [
        ("failure", "TimeoutError", 1.0),
        ("failure", "TimeoutError", 1.0),
    ]


def test_attempts_that_timed_out_before_a_retry_are_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Timeout`` cancels the body, which then emits no outcome; the next
    invocation marks that attempt cancelled, with no end time."""
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    detail = _node_outcome(
        TestClient(app),
        tmp_path,
        "Tool",
        {"event_type": "node.invocation"},
        {"event_type": "node.invocation"},
        {"event_type": "node.response", "response": "In transit"},
        {
            "event_type": "node.destruction",
            "status": "success",
            "response": "In transit",
        },
    )

    assert detail["status"] == "success"
    assert _attempts(detail) == [
        ("cancelled", None, None),
        ("cancelled", None, None),
        ("success", None, 1.0),
    ]


def test_attempt_that_timed_out_with_no_retry_ends_with_the_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    detail = _node_outcome(
        TestClient(app),
        tmp_path,
        "Tool",
        {
            "event_type": "node.destruction",
            "status": "failure",
            **_raised("TimeoutError"),
        },
    )

    assert detail["error"]["name"] == "TimeoutError"
    assert _attempts(detail) == [("cancelled", None, None)]


def test_attempt_with_no_outcome_yet_is_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    detail = _node_outcome(
        TestClient(app),
        tmp_path,
        "Tool",
        {"event_type": "node.failure", **_raised("SiteDown")},
        {"event_type": "node.invocation"},
    )

    [first, second] = detail["attempts"]
    assert (first["status"], second["status"]) == ("failure", "running")
    assert (second["ended_at"], second["error"]) == (None, None)


def test_attempts_in_one_clock_tick_pair_by_invocation_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A coarse clock gives every event one timestamp, and the random event IDs
    then say nothing about order: these sort in reverse."""
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    root = {
        "parent_type": "node",
        "parent_node_id": "node",
        "spatial_parent_type": "node",
        "spatial_parent_node_id": None,
    }
    emitted = [
        ("node.invocation", {"invocation_id": "a", "args": [], "kwargs": {}}),
        ("node.failure", {"invocation_id": "a", **_raised("SiteDown")}),
        ("node.invocation", {"invocation_id": "b", "args": [], "kwargs": {}}),
        ("node.failure", {"invocation_id": "b", **_raised("SiteDown")}),
        ("node.invocation", {"invocation_id": "c", "args": [], "kwargs": {}}),
        ("node.response", {"invocation_id": "c", "response": "In transit"}),
        ("node.destruction", {"status": "success", "response": "In transit"}),
    ]
    _write_events(
        tmp_path,
        _ERROR_SESSION,
        _event(
            "session.started",
            "session.started",
            _ERROR_SESSION,
            {"session_id": _ERROR_SESSION},
        ),
        _event(
            "node.creation",
            "node.creation",
            _ERROR_SESSION,
            {"node_id": "node", "name": "node", "node_type": "Tool"},
        ),
        *(
            _event(
                f"e{len(emitted) - i}", event_type, _ERROR_SESSION, {**root, **payload}
            )
            for i, (event_type, payload) in enumerate(emitted)
        ),
    )

    detail = TestClient(app).get(f"/api/v2/sessions/{_ERROR_SESSION}/nodes/node").json()

    assert _attempts(detail) == [
        ("failure", "SiteDown", 0.0),
        ("failure", "SiteDown", 0.0),
        ("success", None, 0.0),
    ]


_COST_SESSION = "33333333-3333-4333-8333-333333333333"
_IDLE_SESSION = "44444444-4444-4444-8444-444444444444"


def _costed_session_events(
    session_id: str, costs: list[float | None], *, failed_calls: int = 0
) -> list[dict[str, object]]:
    """A session whose one Agent node got a response per entry in ``costs``."""
    template = _llm_session_events(session_id, _AGENT_NODE, "llm", total_cost=None)
    events = [e for e in template if e["event_type"] != "llm.response"]
    for i, cost in enumerate(costs):
        [response] = [
            e
            for e in _llm_session_events(session_id, _AGENT_NODE, "llm", cost)
            if e["event_type"] == "llm.response"
        ]
        events.append({**response, "event_id": f"response-{session_id}-{i}"})
    for i in range(failed_calls):
        [failure] = [
            e
            for e in _llm_failure_session_events(session_id, _AGENT_NODE, "llm")
            if e["event_type"] == "llm.failure"
        ]
        events.append({**failure, "event_id": f"failure-{session_id}-{i}"})
    return events


@pytest.mark.parametrize(
    ("costs", "failed_calls", "total_cost", "unpriced_calls"),
    [
        pytest.param([0.05, 0.01], 0, 0.06, 0, id="all-priced"),
        pytest.param([0.05, None], 0, 0.05, 1, id="partly-priced"),
        pytest.param([None, None], 0, None, 2, id="none-priced"),
        pytest.param([0.0], 0, 0.0, 0, id="free"),
        pytest.param([0.0, None], 0, None, 1, id="free-and-unpriced"),
        pytest.param([0.05], 1, 0.05, 0, id="priced-and-failed"),
        pytest.param([None], 1, None, 1, id="unpriced-and-failed"),
        pytest.param([], 1, 0.0, 0, id="only-failed"),
        pytest.param([], 0, 0.0, 0, id="no-calls"),
    ],
)
def test_every_summed_cost_reports_its_unpriced_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    costs: list[float | None],
    failed_calls: int,
    total_cost: float | None,
    unpriced_calls: int,
) -> None:
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    _write_events(
        tmp_path,
        _COST_SESSION,
        *_costed_session_events(_COST_SESSION, costs, failed_calls=failed_calls),
    )
    client = TestClient(app)
    session_url = f"/api/v2/sessions/{_COST_SESSION}"

    payloads = {
        "session row": client.get("/api/v2/sessions").json()["rows"][0],
        "session detail": client.get(session_url).json(),
        "graph node": client.get(f"{session_url}/graph").json()["nodes"][0],
        "node detail": client.get(f"{session_url}/nodes/{_AGENT_NODE}").json(),
        "session stats": client.get("/api/v2/sessions/stats").json(),
        "trace stats": client.get("/api/v2/llm-traces/stats").json(),
    }

    expected = (
        None if total_cost is None else pytest.approx(total_cost),
        unpriced_calls,
    )
    assert {
        name: (body["total_cost"], body["unpriced_calls"])
        for name, body in payloads.items()
    } == dict.fromkeys(payloads, expected)


def test_session_stats_stay_null_next_to_a_session_with_no_calls(
    tmp_path: Path,
) -> None:
    """The idle session's 0.0 must not turn an unknown total into $0.00."""
    for session_id, costs in ((_COST_SESSION, [None]), (_IDLE_SESSION, [])):
        _write_events(tmp_path, session_id, *_costed_session_events(session_id, costs))
    query = queries.get_query(tmp_path)
    assert query is not None

    stats = queries.get_session_stats(query.con)

    assert stats["total_runs"] == 2
    assert stats["total_cost"] is None
    assert stats["unpriced_calls"] == 1


def test_stats_are_zero_when_no_session_matches(tmp_path: Path) -> None:
    _write_events(
        tmp_path, _COST_SESSION, *_costed_session_events(_COST_SESSION, [0.05])
    )
    query = queries.get_query(tmp_path)
    assert query is not None

    for stats in (
        queries.get_session_stats(query.con, flow_names=["missing"]),
        queries.get_llm_trace_stats(query.con, flow_names=["missing"]),
    ):
        assert stats["total_cost"] == 0.0
        assert stats["unpriced_calls"] == 0


def test_unpriced_decisions_count_next_to_priced_llm_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _decision_session_events(_DECISION_SESSION, with_llm=True)
    for event in events:
        if event["event_type"] == "decision.response":
            event["payload"]["total_cost"] = None  # type: ignore[index]
    _write_events(tmp_path, _DECISION_SESSION, *events)
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)
    session_url = f"/api/v2/sessions/{_DECISION_SESSION}"

    session = client.get(session_url).json()
    decision_node = client.get(f"{session_url}/nodes/{_DECISION_NODE}").json()
    agent_node = client.get(f"{session_url}/nodes/{_AGENT_NODE}").json()

    assert (session["total_cost"], session["unpriced_calls"]) == (0.25, 1)
    assert (decision_node["total_cost"], decision_node["unpriced_calls"]) == (None, 1)
    assert (agent_node["total_cost"], agent_node["unpriced_calls"]) == (0.25, 0)


def test_responses_sharing_a_timestamp_give_one_row_per_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tied last responses must not duplicate the node, or the graph and the
    drawer can each pick a different one."""
    events = _costed_session_events(_COST_SESSION, [0.05, 0.01])
    responses = [e for e in events if e["event_type"] == "llm.response"]
    for response, model in zip(responses, ("model-a", "model-b"), strict=True):
        response["payload"] = {
            **response["payload"],  # type: ignore[dict-item]
            "reported_model_name": model,
            "output": {"role": "assistant", "content": f"from {model}"},
        }
    _write_events(tmp_path, _COST_SESSION, *events)
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    client = TestClient(app)
    session_url = f"/api/v2/sessions/{_COST_SESSION}"

    query = queries.get_query(tmp_path)
    assert query is not None
    rows = queries.list_llm_totals_by_node(query.con, _COST_SESSION)
    [graph_node] = client.get(f"{session_url}/graph").json()["nodes"]
    detail = client.get(f"{session_url}/nodes/{_AGENT_NODE}").json()

    assert len(rows) == 1
    assert rows[0]["total_cost"] == pytest.approx(0.06)
    assert graph_node["model_name"] == detail["model_name"] == "model-b"
    assert detail["output"]["content"] == "from model-b"


def test_model_fields_of_tied_responses_come_from_one_response(tmp_path: Path) -> None:
    """The last response reports no model name, so a query that picks each field
    on its own would pair the other response's model with this one's provider."""
    events = _costed_session_events(_COST_SESSION, [0.05, 0.01])
    responses = [e for e in events if e["event_type"] == "llm.response"]
    models = [("openai", "model-a", "model-a"), ("anthropic", "model-b", None)]
    for response, (provider, model, reported) in zip(responses, models, strict=True):
        response["payload"] = {
            **response["payload"],  # type: ignore[dict-item]
            "parent_llm_type_id": f"llm-{model}",
            "reported_model_name": reported,
        }
        events.append(
            _event(
                f"creation-{model}",
                "llm.creation",
                _COST_SESSION,
                {
                    "llm_id": f"llm-{model}",
                    "model_provider": provider,
                    "model_name": model,
                },
            )
        )
    _write_events(tmp_path, _COST_SESSION, *events)

    query = queries.get_query(tmp_path)
    assert query is not None
    [row] = queries.list_llm_totals_by_node(query.con, _COST_SESSION)

    assert (row["model_name"], row["model_provider"]) == ("model-b", "anthropic")


@pytest.mark.parametrize(
    ("order", "expected"),
    [("asc", [0.0, 0.01, 0.05, None]), ("desc", [0.05, 0.01, 0.0, None])],
)
def test_unpriced_traces_sort_last_by_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    order: str,
    expected: list[float | None],
) -> None:
    """An unknown cost is not $0.00; the failed call is, and sorts as such."""
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))
    _write_events(
        tmp_path,
        _COST_SESSION,
        *_costed_session_events(_COST_SESSION, [0.05, None, 0.01], failed_calls=1),
    )

    page = (
        TestClient(app)
        .get("/api/v2/llm-traces", params={"sort_by": "cost", "order": order})
        .json()
    )

    assert [row["total_cost"] for row in page["rows"]] == expected


@pytest.mark.parametrize("model", [GraphNode, NodeDetail])
def test_node_status_is_a_required_node_status(model: type) -> None:
    field = model.model_fields["status"]
    assert field.annotation is NodeStatus
    assert field.is_required()


def test_node_detail_for_an_unknown_node_is_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_events(
        tmp_path,
        _DECISION_SESSION,
        *_decision_session_events(_DECISION_SESSION, with_llm=True),
    )
    monkeypatch.setenv(EVENTS_DIR_ENV, str(tmp_path))

    response = TestClient(app).get(
        f"/api/v2/sessions/{_DECISION_SESSION}/nodes/no-such-node"
    )

    assert response.status_code == 404
