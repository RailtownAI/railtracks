from __future__ import annotations

from dataclasses import dataclass, field
from traceback import TracebackException
from typing import Any, Literal, TypedDict

from typing_extensions import Self

from railtracks.context.scope_link import ScopeLink
from railtracks.context.session_context import ScopeEntry
from railtracks.events._base import (
    CreationEventBase,
    FailureMixin,
    MiddlewareSpatialParent,
    NodeAndMiddlewareSpatialParent,
    NodeParent,
    NodeSpatialParent,
    ParentEventBase,
)
from railtracks.events._resolve import node_parent, node_spatial_parent
from railtracks.events.session import format_error, strip_ansi
from railtracks.exceptions._base import is_fatal


class Frame(TypedDict):
    """One frame of a failure's traceback."""

    file: str
    line: int | None
    function: str
    source: str


def failure_details(exc: BaseException) -> dict[str, Any]:
    """The failure fields node events carry for an exception.

    `traceback` is the full formatted text, chained exceptions included; `frames` holds
    only the frames of ``exc`` itself, outermost first. `fatal` marks an exception that
    stops the whole run on its own; a run started with `end_on_error` stops on any
    failure.

    Args:
        exc: The exception the node raised.

    Returns:
        ``exception_name``, ``exception_message``, ``traceback``, ``frames``, and
        ``fatal``.
    """
    trace = TracebackException.from_exception(exc)
    return {
        "exception_name": type(exc).__name__,
        "exception_message": format_error(exc),
        "traceback": strip_ansi("".join(trace.format())),
        "frames": [
            Frame(
                file=frame.filename,
                line=frame.lineno,
                function=frame.name,
                source=frame.line or "",
            )
            for frame in trace.stack
        ],
        "fatal": is_fatal(exc),
    }


@dataclass(kw_only=True)
class NodeEventBase(
    ParentEventBase[
        NodeSpatialParent | NodeAndMiddlewareSpatialParent | MiddlewareSpatialParent,
        NodeParent,
    ]
):
    def _get_spatial_parent(self, scope: ScopeLink[ScopeEntry] | None):
        return node_spatial_parent(scope)

    def _get_parent(self, scope: ScopeLink[ScopeEntry] | None):
        result = node_parent(scope)
        return result


@dataclass(kw_only=True)
class NodeCreation(CreationEventBase):
    """Node instantiated. Emitted before the node enters its own scope, so its parent
    resolves from the caller's ambient chain (no self-skip)."""

    node_id: str
    name: str
    node_type: str

    def event_type(self) -> str:
        return "node.creation"


@dataclass(kw_only=True)
class NodeStarted(NodeEventBase):
    """The node starting, outside its middleware, so it fires even when middleware stops it."""

    def event_type(self) -> str:
        return "node.started"


@dataclass(kw_only=True)
class NodeInvocation(NodeEventBase):
    """Entering the node body. `invocation_id` is new for each run of the body, and the
    `node.response` or `node.failure` that ends the run carries the same one."""

    invocation_id: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    def event_type(self) -> str:
        return "node.invocation"


@dataclass(kw_only=True)
class NodeFailure(NodeEventBase, FailureMixin):
    """One run of the node's body raised. This is inside the node's middleware, which
    may still retry or recover; `node.destruction` carries the final outcome."""

    invocation_id: str
    traceback: str = ""
    frames: list[Frame] = field(default_factory=list)
    fatal: bool = False

    @classmethod
    def from_exception(cls, exc: Exception, **kwargs) -> Self:
        return cls(**failure_details(exc), **kwargs)

    def event_type(self) -> str:
        return "node.failure"


@dataclass(kw_only=True)
class NodeResponse(NodeEventBase):
    """The node's own response (inside its middleware)."""

    invocation_id: str
    response: Any

    def event_type(self) -> str:
        return "node.response"


@dataclass(kw_only=True)
class NodeDestruction(NodeEventBase):
    """The node's final outcome, outside its middleware. The failure fields are set when
    `status` is `"failure"` and left None when it is `"success"`."""

    response: Any
    duration_seconds: float
    status: Literal["success", "failure"]
    exception_name: str | None = None
    exception_message: str | None = None
    traceback: str | None = None
    frames: list[Frame] | None = None
    fatal: bool = False

    def event_type(self) -> str:
        return "node.destruction"
