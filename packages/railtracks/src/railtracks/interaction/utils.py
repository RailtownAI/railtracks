"""Admission and lifecycle shared by rt.call and rt.astream."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import copy_context
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from railtracks._attempt import (
    OwnedRequest,
    RunAttempt,
    StoppedStatus,
    accepts_work,
    bind_request,
    current_attempt,
    current_request,
    stop_requests,
    wait_for_cleanup,
)
from railtracks.context.central import (
    activate_publisher,
    get_attempt,
    get_current_scope,
    get_local_config,
    get_parent_id,
    get_publisher,
    get_run_id,
    get_session_identity,
    safe_get_runner_context,
)
from railtracks.events.context import ContextCompletion, ContextCreation, emit_snapshot
from railtracks.events.send import emit, emit_terminal
from railtracks.events.session import (
    AttemptOutcome,
    SessionCompleted,
    SessionStarted,
    format_error,
)
from railtracks.exceptions import (
    ContextError,
    DecisionAuthenticationError,
    DecisionRateLimitError,
    DecisionTimeoutError,
    GlobalTimeOutError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from railtracks.exceptions._base import is_fatal
from railtracks.pubsub.messages import RequestCreation
from railtracks.pubsub.utils import output_mapping
from railtracks.utils.logging.create import get_rt_logger

if TYPE_CHECKING:
    from railtracks.nodes.nodes import Node

logger = get_rt_logger(__name__)


async def execute_request(
    node: type[Node],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    stream_queue: asyncio.Queue[Any] | None = None,
) -> Any:
    """Submit a request in the active attempt and await its recorded completion."""
    attempt = get_attempt()
    parent = current_request.get()
    if attempt is None or not accepts_work(attempt, parent):
        raise ContextError("Cannot submit a request after its invocation has stopped.")

    request = OwnedRequest(
        attempt=attempt,
        id=str(uuid4()),
        parent=parent,
        completion=asyncio.get_running_loop().create_future(),
    )
    attempt.pending[request.id] = request
    if parent is None:
        attempt.root = request

    try:
        await get_publisher().publish(
            RequestCreation(
                current_node_id=get_parent_id(),
                current_run_id=get_run_id(),
                current_scope=get_current_scope(),
                new_request_id=request.id,
                running_mode="async",
                new_node_type=node,
                args=args,
                kwargs=kwargs,
                stream_queue=stream_queue,
                execution=request,
            )
        )
        return output_mapping(await request.completion)
    except asyncio.CancelledError:
        if parent is not None and not attempt.closing:
            await _stop_subtree(request)
        raise


async def _stop_subtree(request: OwnedRequest) -> None:
    """Settle a cancelled nested reader and its descendants within the parent attempt."""
    request.stop()
    active = [
        candidate
        for candidate in request.attempt.pending.values()
        if candidate.is_within(request)
    ]

    async def stop() -> None:
        await stop_requests(active)

    # Fence before yielding to the cleanup task. Queued requests can be rejected
    # during this yield, but their nodes can no longer be admitted.
    for child in active:
        child.stop()
    await wait_for_cleanup(asyncio.create_task(stop()))


@asynccontextmanager
async def run_attempt(node: type[Node]) -> AsyncIterator[None]:
    """Open a root attempt and seal it before returning to the caller."""
    session = safe_get_runner_context().session_attempts
    if session.closed:
        raise ContextError("Cannot invoke a node after its session has closed.")
    identity = get_session_identity()
    config = get_local_config()
    attempt = RunAttempt(identity.session_id)
    try:
        # Start the session-wide bus outside the attempt's ambient context.
        with bind_request(None):
            await activate_publisher()
    except BaseException as error:
        attempt.error = error

    token = current_attempt.set(attempt)
    try:
        with bind_request(None):
            scope = copy_context()

            def on_session_close() -> None:
                scope.run(_close_leftover_attempt, attempt, config.end_on_error)

            session.active[attempt] = on_session_close
            try:
                await emit(
                    SessionStarted(
                        session_id=identity.session_id,
                        flow_name=identity.flow_name,
                        flow_id=identity.flow_id,
                        session_name=identity.session_name,
                        entry_point_name=node.name()
                        if hasattr(node, "name")
                        else "Unknown",
                        timeout=config.timeout,
                        end_on_error=config.end_on_error,
                        save_state=config.save_state,
                    )
                )
                emit_snapshot(ContextCreation)
                if attempt.error is not None:
                    raise attempt.error
                yield
            except BaseException as error:
                attempt.error = error
                raise
            finally:
                attempt.close_admission()
                primary_error = attempt.error
                cleanup = asyncio.create_task(_finalize(attempt, config.end_on_error))
                try:
                    cancelled = await wait_for_cleanup(cleanup, attempt=attempt)
                except Exception:
                    logger.exception(
                        "Railtracks could not finalize attempt %s.", attempt.id
                    )
                else:
                    if cancelled is not None and primary_error is None:
                        raise cancelled
    finally:
        session.active.pop(attempt, None)
        current_attempt.reset(token)


async def _finalize(attempt: RunAttempt, end_on_error: bool) -> None:
    if attempt.sealed:
        return
    statuses = await stop_requests(list(attempt.pending.values()))
    _seal(attempt, end_on_error, statuses)


def _close_leftover_attempt(attempt: RunAttempt, end_on_error: bool) -> None:
    if attempt.sealed:
        return
    attempt.close_admission()
    if attempt.error is None:
        attempt.error = asyncio.CancelledError("Railtracks session closed")
    statuses = []
    for request in list(attempt.pending.values()):
        request.stop()
        if (status := request.settle_stop()) is not None:
            statuses.append(status)
    _seal(attempt, end_on_error, statuses)


def _seal(
    attempt: RunAttempt, end_on_error: bool, statuses: list[StoppedStatus]
) -> None:
    if attempt.sealed:
        return
    if "abandoned" in statuses:
        logger.warning(
            "Railtracks attempt %s could not confirm that all work stopped. Unresolved work was recorded as abandoned.",
            attempt.id,
        )
    elif statuses and attempt.error is None:
        logger.warning(
            "Railtracks attempt %s cancelled outstanding work. Await child calls before returning.",
            attempt.id,
        )
    emit_snapshot(ContextCompletion)
    error = attempt.error
    attempt.root = None
    emit_terminal(
        SessionCompleted(
            session_id=attempt.session_id,
            status="success" if error is None else "failure",
            outcome=_outcome(error),
            error=_format_terminal_error(error),
            duration_seconds=time.perf_counter() - attempt.start_time,
            fatal=error is not None and (end_on_error or is_fatal(error)),
        ),
        attempt,
    )


def _format_terminal_error(error: BaseException | None) -> str | None:
    if error is None:
        return None
    try:
        return format_error(error)
    except Exception:
        return type(error).__name__


def _outcome(error: BaseException | None) -> AttemptOutcome:
    if error is None:
        return "success"
    if isinstance(error, GlobalTimeOutError):
        return "budget_exceeded"
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    if isinstance(
        error,
        (
            LLMAuthenticationError,
            LLMRateLimitError,
            LLMTimeoutError,
            DecisionAuthenticationError,
            DecisionRateLimitError,
            DecisionTimeoutError,
        ),
    ):
        return "infra_error"
    return "failure"
