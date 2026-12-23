"""Node event classes: event_type strings and parent-resolver dispatch."""

import pytest
from railtracks.context.scope_link import ScopeLink
from railtracks.context.session_context import ScopeEntry, ScopeKind
from railtracks.events._base import NodeParent, NodeSpatialParent, NoSpatialParent
from railtracks.events.node import (
    NodeCreation,
    NodeDestruction,
    NodeFailure,
    NodeInvocation,
    NodeResponse,
    failure_details,
)
from railtracks.events.session import format_error
from railtracks.exceptions import FatalError, NodeInvocationError


def chain(*entries: tuple[ScopeKind, str]) -> ScopeLink[ScopeEntry] | None:
    link: ScopeLink[ScopeEntry] | None = None
    for kind, id_ in entries:
        e = ScopeEntry(kind, id_)
        link = ScopeLink(value=e) if link is None else link.pushed(e)
    return link


def test_event_type_strings():
    assert (
        NodeCreation(node_id="1", name="Agent", node_type="agent").event_type()
        == "node.creation"
    )
    assert (
        NodeInvocation(invocation_id="i", args=(), kwargs={}).event_type()
        == "node.invocation"
    )
    assert NodeResponse(invocation_id="i", response="r").event_type() == "node.response"
    assert (
        NodeFailure(
            invocation_id="i", exception_name="boom", exception_message="boom"
        ).event_type()
        == "node.failure"
    )
    assert (
        NodeDestruction(
            response="r", duration_seconds=0.0, status="success"
        ).event_type()
        == "node.destruction"
    )


@pytest.mark.parametrize(
    ("error", "fatal"),
    [
        (FatalError("stop"), True),
        (NodeInvocationError("bad config", fatal=True), True),
        (NodeInvocationError("retry me"), False),
        (ValueError("bad"), False),
    ],
)
def test_node_failure_marks_exceptions_that_stop_the_run(error, fatal):
    event = NodeFailure.from_exception(error, invocation_id="i")

    assert event.fatal is fatal
    assert event.exception_name == type(error).__name__
    assert event.traceback.rstrip().endswith(
        f"{type(error).__name__}: {format_error(error)}"
    )


def test_failure_details_include_the_raising_frame():
    try:
        raise ValueError("bad")
    except ValueError as error:
        details = failure_details(error)

    assert details["exception_name"] == "ValueError"
    assert "test_failure_details_include_the_raising_frame" in details["traceback"]
    assert details["fatal"] is False


def test_failure_details_leave_out_colour_codes(monkeypatch):
    # a terminal, where RT errors colour their own text
    monkeypatch.setattr("railtracks.exceptions._base._stderr_is_terminal", lambda: True)
    error = NodeInvocationError("bad config", notes=["check the config"])
    assert "\033[" in str(error)

    details = failure_details(error)

    assert "\033[" not in details["exception_message"]
    assert "\033[" not in details["traceback"]
    assert "bad config" in details["exception_message"]


def test_failure_frames_cover_only_the_final_exception():
    def open_config():
        raise OSError("missing")

    try:
        try:
            open_config()
        except OSError as cause:
            raise ValueError("bad") from cause
    except ValueError as error:
        details = failure_details(error)

    assert details["frames"] == [
        {
            "file": __file__,
            "line": details["frames"][0]["line"],
            "function": "test_failure_frames_cover_only_the_final_exception",
            "source": 'raise ValueError("bad") from cause',
        }
    ]
    # the text keeps the whole chain
    assert "OSError: missing" in details["traceback"]


def test_successful_node_destruction_has_no_failure_fields():
    event = NodeDestruction(response="r", duration_seconds=0.0, status="success")

    assert event.exception_name is None
    assert event.traceback is None
    assert event.frames is None
    assert event.fatal is False


def test_runtime_node_event_resolves_self_and_enclosing_node():
    # node "1" running under the caller's body → self is "1", nested inside "caller"
    scope = chain(
        (ScopeKind.NODE, "caller"),
        (ScopeKind.NODE_BODY, "caller"),
        (ScopeKind.NODE, "1"),
    )
    ev = NodeInvocation(invocation_id="i", args=(), kwargs={})
    ev.resolve_relationships(scope)

    assert ev.parent == NodeParent(node_id="1")
    assert ev.spatial_parent == NodeSpatialParent(node_id="caller")
    ev.verify()


def test_node_creation_has_no_spatial_parent():
    # a creation event is emitted before the node enters its own scope
    ev = NodeCreation(node_id="1", name="Agent", node_type="agent")
    assert ev._get_spatial_parent(None) == NoSpatialParent()
    assert (
        ev._get_spatial_parent(chain((ScopeKind.NODE, "caller"))) == NoSpatialParent()
    )
