from __future__ import annotations

from dataclasses import dataclass

from ._base import FailureMixin
from .session import SessionEventFamilyBase


@dataclass(kw_only=True)
class DeferredEventBase(SessionEventFamilyBase):
    """A deferred job runs after its run has closed, so its events are session-rooted:
    there is no node or middleware scope left to resolve a parent from. ``node_id`` is the
    node that called ``rt.defer``, captured at that moment, or ``None`` when it was called
    outside any node, such as from a ``payload_callback``."""

    deferred_id: str
    name: str
    node_id: str | None


@dataclass(kw_only=True)
class DeferredStarted(DeferredEventBase):
    """A deferred job has been picked up by a worker."""

    def event_type(self) -> str:
        return "deferred.started"


@dataclass(kw_only=True)
class DeferredCompleted(DeferredEventBase):
    """A deferred job returned without raising."""

    duration_seconds: float

    def event_type(self) -> str:
        return "deferred.completed"


@dataclass(kw_only=True)
class DeferredFailure(DeferredEventBase, FailureMixin):
    """A deferred job raised. The exception is recorded here, never raised into the caller."""

    duration_seconds: float

    def event_type(self) -> str:
        return "deferred.failure"
