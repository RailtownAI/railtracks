"""Deferred-job events: the classes themselves and their registry columns."""

import pytest
from railtracks.events._base import NoSpatialParent
from railtracks.events.deferred import (
    DeferredCompleted,
    DeferredFailure,
    DeferredStarted,
)
from railtracks.events.registry import payload_columns


def _started() -> DeferredStarted:
    return DeferredStarted(
        session_id="sess-1", deferred_id="d-1", name="job", node_id="node-1"
    )


def _completed() -> DeferredCompleted:
    return DeferredCompleted(
        session_id="sess-1",
        deferred_id="d-1",
        name="job",
        node_id="node-1",
        duration_seconds=0.5,
    )


def _failed() -> DeferredFailure:
    return DeferredFailure(
        session_id="sess-1",
        deferred_id="d-1",
        name="job",
        node_id="node-1",
        exception_name="ValueError",
        exception_message="kaboom",
        duration_seconds=0.5,
    )


@pytest.mark.parametrize(
    "make, event_type",
    [
        (_started, "deferred.started"),
        (_completed, "deferred.completed"),
        (_failed, "deferred.failure"),
    ],
)
def test_event_type_strings(make, event_type):
    assert make().event_type() == event_type


@pytest.mark.parametrize("make", [_started, _completed, _failed])
def test_deferred_events_are_session_rooted(make):
    # a deferred job runs after its run closed: no scope chain exists to resolve from
    ev = make()
    assert ev._get_spatial_parent(None) == NoSpatialParent()

    ev.resolve_relationships(None)
    assert ev.spatial_parent == NoSpatialParent()
    ev.verify()


def _encoded(ev):
    ev.resolve_relationships(None)
    return ev.encode()


def test_encode_carries_every_payload_key():
    started = _encoded(_started())
    assert {
        "session_id",
        "deferred_id",
        "name",
        "node_id",
        "timestamp",
    } <= started.keys()
    assert started["node_id"] == "node-1"
    assert "duration_seconds" not in started

    assert _encoded(_completed())["duration_seconds"] == 0.5

    failed = _encoded(_failed())
    assert failed["exception_name"] == "ValueError"
    assert failed["exception_message"] == "kaboom"
    assert failed["duration_seconds"] == 0.5


def test_registry_exposes_the_deferred_columns():
    cols = payload_columns("deferred")
    assert {
        "deferred_id",
        "name",
        "node_id",
        "duration_seconds",
        "exception_name",
        "exception_message",
        "session_id",
    } <= cols.keys()


def test_node_id_is_none_when_deferred_outside_a_node():
    # e.g. from a payload_callback, which runs after the run's nodes have finished
    ev = DeferredStarted(
        session_id="sess-1", deferred_id="d-1", name="job", node_id=None
    )
    ev.resolve_relationships(None)
    ev.verify()
    assert ev.encode()["node_id"] is None
