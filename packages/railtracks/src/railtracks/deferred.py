"""Deferred work: run a callable after a flow returns, without delaying the caller.

``rt.defer`` queues a job while a run is in progress. The job is only handed to a
Railtracks-owned thread pool once the run's session has fully closed, and it runs in a
fresh, empty context: copying the run's context would revive the closed session. Pass
whatever the job needs as arguments. Each job reports ``deferred.started`` and
``deferred.completed`` or ``deferred.failed`` to the observability pipeline.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import inspect
import threading
import time
import uuid
from collections.abc import Awaitable, Callable

from railtracks.context.central import get_session_id, is_context_active
from railtracks.events.deferred import (
    DeferredCompleted,
    DeferredEventBase,
    DeferredFailed,
    DeferredStarted,
)
from railtracks.events.session import format_error
from railtracks.exceptions import ContextError
from railtracks.observability import SCOPE_SESSION, Event, publish_event
from railtracks.utils.logging.create import get_rt_logger

logger = get_rt_logger(__name__)

_MAX_WORKERS = 4

_Job = tuple[Callable[..., object], tuple[object, ...], dict[str, object]]

_lock = threading.Lock()
_executor: concurrent.futures.ThreadPoolExecutor | None = None
# session id -> jobs deferred during the run that the executor has not been given yet
_queued: dict[str, list[_Job]] = {}
# flow id -> futures of jobs that were handed to the executor and have not finished
_pending: dict[str | None, set[concurrent.futures.Future[None]]] = {}
_in_job: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rt_in_deferred_job", default=False
)


def defer(fn: Callable[..., object], /, *args: object, **kwargs: object) -> None:
    """Run ``fn(*args, **kwargs)`` after the current run has returned its result.

    The job starts once the run, successful or not, has finished, so it never delays the
    caller of ``invoke`` or ``ainvoke``. It runs in a worker thread without the run's
    context, so ``rt.context`` is unavailable inside it: pass values as arguments. A
    coroutine function is run to completion on its own event loop. A job that raises does
    not affect the run: the failure is logged and recorded as a ``deferred.failed`` event.

    It must be called while the run is in progress. A task that outlives the run and calls
    it later is rejected, since the run's jobs have already been released.

    Args:
        fn: The callable to run later, sync or async.
        *args: Positional arguments for ``fn``.
        **kwargs: Keyword arguments for ``fn``.

    Raises:
        TypeError: If ``fn`` is not callable.
        ContextError: If called outside a run, or after the run has finished.
    """
    if not callable(fn):
        raise TypeError(f"rt.defer expects a callable, got {fn!r}")
    session_id = get_session_id()
    if session_id is None or not is_context_active():
        raise ContextError(
            message="rt.defer was called after its run finished.",
            notes=[
                "A job can only be deferred while its run is in progress, from inside a node, a tool or middleware.",
                "Call rt.defer before the node returns, not from a task that outlives the run.",
            ],
        )
    with _lock:
        _queued.setdefault(session_id, []).append((fn, args, kwargs))


def drain(flow_id: str | None, timeout: float | None = None) -> bool:
    """Block until the deferred jobs of a flow that were already released have finished.

    Args:
        flow_id: The flow whose jobs to wait for.
        timeout: Maximum seconds to wait, or ``None`` to wait for as long as it takes.

    Returns:
        ``True`` if no job of the flow is left running, ``False`` if the timeout expired first.

    Raises:
        RuntimeError: If called from inside a deferred job, which would wait on itself.
    """
    if _in_job.get():
        raise RuntimeError("drain cannot be called from inside a deferred job")
    with _lock:
        futures = set(_pending.get(flow_id, ()))
    _, not_done = concurrent.futures.wait(futures, timeout=timeout)
    return not not_done


def _release(session_id: str, flow_id: str | None) -> None:
    """Hand a closed session's queued jobs to the executor. Called from ``Session.__exit__``."""
    with _lock:
        jobs = _queued.pop(session_id, [])
    for fn, args, kwargs in jobs:
        try:
            # A fresh empty context: the job must not inherit, and so revive, the closed run.
            future = _get_executor().submit(
                contextvars.Context().run, _run_job, fn, args, kwargs, session_id
            )
        except RuntimeError as e:
            logger.warning(
                "Deferred job %s was dropped, the executor is shut down: %r",
                _name_of(fn),
                e,
            )
            continue
        with _lock:
            _pending.setdefault(flow_id, set()).add(future)
        future.add_done_callback(lambda f, key=flow_id: _forget(key, f))


def _forget(flow_id: str | None, future: concurrent.futures.Future[None]) -> None:
    with _lock:
        bucket = _pending.get(flow_id)
        if bucket is not None:
            bucket.discard(future)
            if not bucket:
                del _pending[flow_id]


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            _executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=_MAX_WORKERS, thread_name_prefix="rt-deferred"
            )
        return _executor


def _name_of(fn: Callable[..., object]) -> str:
    return getattr(fn, "__qualname__", None) or repr(fn)


def _run_job(
    fn: Callable[..., object],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    session_id: str,
) -> None:
    deferred_id = str(uuid.uuid4())
    name = _name_of(fn)
    _in_job.set(True)
    _publish(DeferredStarted(session_id=session_id, deferred_id=deferred_id, name=name))
    start = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            asyncio.run(_await(result))
    except Exception as e:  # noqa: BLE001 - recorded as an event, never raised into the caller
        logger.warning("Deferred job %s failed: %r", name, e)
        _publish(
            DeferredFailed(
                session_id=session_id,
                deferred_id=deferred_id,
                name=name,
                exception_name=type(e).__name__,
                exception_message=format_error(e),
                duration_seconds=time.perf_counter() - start,
            )
        )
        return
    _publish(
        DeferredCompleted(
            session_id=session_id,
            deferred_id=deferred_id,
            name=name,
            duration_seconds=time.perf_counter() - start,
        )
    )


async def _await(awaitable: Awaitable[object]) -> object:
    return await awaitable


def _publish(event: DeferredEventBase) -> None:
    """Publish a session-rooted event for a run that has already closed.

    ``emit`` resolves the session from the ambient context, which a deferred job does not
    have, so the event is addressed to the session id captured when the job was deferred.
    """
    try:
        event.resolve_relationships(None)
        event.verify()
        publish_event(
            Event(
                event_type=event.event_type(),
                scope_type=SCOPE_SESSION,
                scope_id=event.session_id,
                payload=event.encode(),
            )
        )
    except Exception:  # noqa: BLE001 - observability must not crash a job
        logger.exception("observability: failed to emit %s", type(event).__name__)
