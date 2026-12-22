from __future__ import annotations

from railtracks._attempt import RunAttempt, accepts_work, current_request
from railtracks.context.central import get_attempt, get_current_scope
from railtracks.events._base import (
    SessionEventBase,
)
from railtracks.events.session import SessionCompleted
from railtracks.observability.publish import publish_event
from railtracks.observability_bridge._factory import make_session_event
from railtracks.utils.logging.create import get_rt_logger

logger = get_rt_logger(__name__)


async def emit(event: SessionEventBase) -> None:
    """Emit an event from the hot path, swallowing any failure.

    Observability must never break execution: if no session/observer is active, or
    resolution/publishing raises, we log at debug and carry on.
    """
    try:
        await pipe(event)
    except Exception:  # noqa: BLE001 - observability must not crash a node
        logger.exception(
            "observability: failed to emit %s", type(event).__name__, exc_info=True
        )


async def pipe(event: SessionEventBase) -> None:
    """Resolve the event's parent from the current scope chain, then publish it.

    Payload values are passed through as raw objects; the resolved `Parent`, the
    `datetime` timestamp, and node args/response are handed off untouched.
    """
    _publish(event)


def _publish(event: SessionEventBase) -> None:
    attempt = get_attempt()
    if attempt is None:
        _publish_resolved(event)
        return
    with attempt.lock:
        request = current_request.get()
        if attempt.sealed or (
            request is not None and not accepts_work(attempt, request)
        ):
            return
        event.attempt_id = attempt.id
        _publish_resolved(event)


def _publish_resolved(event: SessionEventBase) -> None:
    event.resolve_relationships(get_current_scope())
    event.verify()
    publish_event(make_session_event(event.event_type(), event.encode()))


def emit_terminal(event: SessionCompleted, attempt: RunAttempt) -> None:
    """Seal the attempt and emit its sole terminal record under the same fence."""
    with attempt.lock:
        if attempt.sealed:
            return
        attempt.sealed = True
        event.attempt_id = attempt.id
        try:
            _publish_resolved(event)
        except Exception:
            logger.exception(
                "observability: failed to emit the attempt's terminal event"
            )


def emit_nowait(event: SessionEventBase) -> None:
    """Resolve and emit a runtime event from the calling thread."""
    try:
        _publish(event)
    except Exception:
        logger.exception("observability: failed to emit %s", type(event).__name__)
