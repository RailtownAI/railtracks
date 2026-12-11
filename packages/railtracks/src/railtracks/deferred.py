"""Deferred work: run a callable after a flow returns, without delaying the caller.

``rt.defer`` queues a job while a run is in progress. The job is only handed to a
Railtracks-owned thread pool once the run's session has fully closed, and it runs in a
fresh, empty context: copying the run's context would revive the closed session. Pass
whatever the job needs as arguments. Each job reports ``deferred.started`` and then
``deferred.completed`` or ``deferred.failure`` to the observability pipeline.

The pool is process-wide and configured by environment variables read when it first starts:
``RAILTRACKS_DEFERRED_MAX_WORKERS`` (threads, default 4), ``RAILTRACKS_DEFERRED_MAX_PENDING``
(jobs released but not finished, default 1000; a job past that is dropped and reported as a
``deferred.failure``) and ``RAILTRACKS_DEFERRED_EXIT_TIMEOUT`` (seconds to wait for unfinished
jobs when the process exits, default 30, 0 to not wait). Workers are daemon threads, so a
job that outlives the exit timeout is abandoned instead of blocking the exit.
"""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import functools
import inspect
import math
import os
import queue
import threading
import time
import uuid
import warnings
from collections.abc import Awaitable, Callable
from typing import ParamSpec, TypeVar

from railtracks.context.central import (
    get_parent_id,
    get_session_id,
    is_context_active,
    safe_get_runner_context,
)
from railtracks.events.deferred import (
    DeferredCompleted,
    DeferredEventBase,
    DeferredFailure,
    DeferredStarted,
)
from railtracks.events.session import format_error
from railtracks.exceptions import ContextError
from railtracks.observability import SCOPE_SESSION, Event, publish_event
from railtracks.utils.logging.create import get_rt_logger

logger = get_rt_logger(__name__)

_P = ParamSpec("_P")
_N = TypeVar("_N", int, float)

MAX_WORKERS_ENV = "RAILTRACKS_DEFERRED_MAX_WORKERS"
MAX_PENDING_ENV = "RAILTRACKS_DEFERRED_MAX_PENDING"
EXIT_TIMEOUT_ENV = "RAILTRACKS_DEFERRED_EXIT_TIMEOUT"

_DEFAULT_MAX_WORKERS = 4
_DEFAULT_MAX_PENDING = 1000
_DEFAULT_EXIT_TIMEOUT = 30.0

# fn, args, kwargs, id of the node that deferred it
_Job = tuple[Callable[..., object], tuple[object, ...], dict[str, object], str | None]
# fn, args, kwargs, id of the node that deferred it, session id
_Item = tuple[
    Callable[..., object], tuple[object, ...], dict[str, object], str | None, str
]

_lock = threading.Lock()
_pool: _Pool | None = None
# session id -> jobs deferred during the run that the pool has not been given yet
_queued: dict[str, list[_Job]] = {}
_in_job: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rt_in_deferred_job", default=False
)


class _Pool:
    """Daemon worker threads fed by a bounded queue, with a count of unfinished jobs to drain on."""

    def __init__(self, max_workers: int, max_pending: int, exit_timeout: float):
        self.max_workers = max_workers
        self.max_pending = max_pending
        self.exit_timeout = exit_timeout
        self._items: queue.Queue[_Item | None] = queue.Queue(maxsize=max_pending)
        self._cond = threading.Condition()
        self._outstanding = 0
        self._workers: list[threading.Thread] = []

    @property
    def outstanding(self) -> int:
        with self._cond:
            return self._outstanding

    def submit(self, item: _Item) -> bool:
        """Queue a job, or return ``False`` without blocking if ``max_pending`` jobs are unfinished."""
        with self._cond:
            if self._outstanding >= self.max_pending:
                return False
            self._outstanding += 1
            self._workers = [t for t in self._workers if t.is_alive()]
            if len(self._workers) < min(self.max_workers, self._outstanding):
                worker = threading.Thread(
                    target=self._work, name="rt-deferred", daemon=True
                )
                self._workers.append(worker)
                worker.start()
        self._items.put_nowait(item)
        return True

    def drain(self, timeout: float | None) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self._outstanding == 0, timeout)

    def stop(self) -> None:
        """Let idle workers exit. Call only once drained."""
        for _ in self._workers:
            self._items.put_nowait(None)

    def _work(self) -> None:
        while (item := self._items.get()) is not None:
            fn, args, kwargs, node_id, session_id = item
            try:
                # A fresh empty context: the job must not inherit, and so revive, the closed run.
                contextvars.Context().run(
                    _run_job, fn, args, kwargs, node_id, session_id
                )
            except (KeyboardInterrupt, SystemExit):
                pass  # already recorded by _run_job; a worker thread must outlive a job that exits
            finally:
                with self._cond:
                    self._outstanding -= 1
                    self._cond.notify_all()


def defer(fn: Callable[_P, object], /, *args: _P.args, **kwargs: _P.kwargs) -> None:
    """Run ``fn(*args, **kwargs)`` after the current run has returned its result.

    The job starts once the run, successful or not, has finished, so it never delays the
    caller of ``invoke`` or ``ainvoke``. It runs in a worker thread without the run's
    context, so ``rt.context`` is unavailable inside it: pass values as arguments. A
    coroutine function is run to completion on its own event loop. A job that raises does
    not affect the run: the failure is logged and recorded as a ``deferred.failure`` event.

    It must be called while the run is in progress. A task that outlives the run and calls
    it later is rejected, since the run's jobs have already been released.

    Args:
        fn: The callable to run later, sync or async.
        *args: Positional arguments for ``fn``.
        **kwargs: Keyword arguments for ``fn``.

    Raises:
        TypeError: If ``fn`` is not callable.
        ContextError: If called outside a run, before a run has started, or after the run has finished.
    """
    if not callable(fn):
        raise TypeError(f"rt.defer expects a callable, got {fn!r}")
    # Checked under the lock that ``_release`` takes, so a job can never be queued after its
    # session's jobs were released: ``Session`` stops the publisher before it releases them.
    with _lock:
        session_id = get_session_id()
        if session_id is None or not is_context_active():
            raise _inactive_run_error()
        # The caller's node, read now: the job runs later without the run's context.
        node_id = get_parent_id()
        _queued.setdefault(session_id, []).append((fn, args, kwargs, node_id))


def _inactive_run_error() -> ContextError:
    """Tell a call made before any run started apart from one made after the run finished.

    ``Publisher.start`` sets ``pub_loop`` and nothing ever resets it, so a publisher whose
    ``pub_loop`` is still ``None`` has never started: the session exists but no run began.
    """
    publisher = safe_get_runner_context().session_context.publisher
    if publisher is None or publisher.pub_loop is None:
        return ContextError(
            message="rt.defer was called with no run in progress.",
            notes=[
                "Inside a `with rt.Session():` block, the run starts when a flow or node is invoked.",
                "Call rt.defer from a node, a tool or middleware, not from the session body itself.",
            ],
        )
    return ContextError(
        message="rt.defer was called after its run finished.",
        notes=[
            "A job can only be deferred while its run is in progress, from inside a node, a tool or middleware.",
            "Call rt.defer before the node returns, not from a task that outlives the run.",
        ],
    )


def drain(timeout: float | None = None) -> bool:
    """Block until every deferred job that was already released has finished.

    Jobs of runs that are still in progress are not waited for.

    Args:
        timeout: Maximum seconds to wait, or ``None`` to wait for as long as it takes.

    Returns:
        ``True`` if no released job is left unfinished, ``False`` if the timeout expired first.

    Raises:
        RuntimeError: If called from inside a deferred job, which would wait on itself.
    """
    if _in_job.get():
        raise RuntimeError("drain cannot be called from inside a deferred job")
    pool = _pool
    return True if pool is None else pool.drain(timeout)


def _release(session_id: str) -> None:
    """Hand a closed session's queued jobs to the pool. Called from ``Session.__exit__``."""
    with _lock:
        jobs = _queued.pop(session_id, [])
    if not jobs:
        return
    pool = _get_pool()
    for fn, args, kwargs, node_id in jobs:
        if not pool.submit((fn, args, kwargs, node_id, session_id)):
            _reject_full(pool, fn, node_id, session_id)


def _reject_full(
    pool: _Pool, fn: Callable[..., object], node_id: str | None, session_id: str
) -> None:
    name = _name_of(fn)
    message = (
        f"The deferred queue is full: {pool.max_pending} jobs are unfinished, "
        f"so job {name} was dropped. Raise {MAX_PENDING_ENV} to allow more."
    )
    logger.warning(message)
    _publish(
        DeferredFailure(
            session_id=session_id,
            deferred_id=str(uuid.uuid4()),
            name=name,
            node_id=node_id,
            exception_name="DeferredQueueFull",
            exception_message=message,
            duration_seconds=0.0,
        )
    )


def _get_pool() -> _Pool:
    global _pool
    with _lock:
        if _pool is None:
            _pool = _Pool(
                _env_number(
                    MAX_WORKERS_ENV, _DEFAULT_MAX_WORKERS, int, "an integer >= 1", 1
                ),
                _env_number(
                    MAX_PENDING_ENV, _DEFAULT_MAX_PENDING, int, "an integer >= 1", 1
                ),
                _env_number(
                    EXIT_TIMEOUT_ENV,
                    _DEFAULT_EXIT_TIMEOUT,
                    float,
                    "a number of seconds >= 0",
                    0,
                ),
            )
            atexit.register(_drain_at_exit)
        return _pool


def _env_number(
    name: str, default: _N, cast: Callable[[str], _N], expected: str, minimum: _N
) -> _N:
    """Read ``name`` as a number at least ``minimum``, warning and using ``default`` if it is not."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        value = None
    if value is None or not math.isfinite(value) or value < minimum:
        warnings.warn(
            f"{name}={raw!r} is not {expected}; using {default}.", stacklevel=2
        )
        return default
    return value


def _drain_at_exit() -> None:
    """Give unfinished jobs ``exit_timeout`` seconds, then abandon them.

    ``atexit`` runs hooks last-in-first-out, so this runs before the observer shuts down and
    the events of jobs that finish while it waits are still written.
    """
    pool = _pool
    if pool is not None and not pool.drain(pool.exit_timeout):
        logger.warning(
            "Abandoning %d deferred job(s) still unfinished after the %ss exit timeout. Raise %s to wait longer.",
            pool.outstanding,
            pool.exit_timeout,
            EXIT_TIMEOUT_ENV,
        )


def _reset() -> None:
    """Forget the pool and any queued jobs so the next release reads the environment again. For test isolation only."""
    global _pool
    with _lock:
        pool, _pool = _pool, None
        _queued.clear()
    atexit.unregister(_drain_at_exit)
    if pool is not None:
        pool.stop()


def _name_of(fn: Callable[..., object]) -> str:
    """A name for event payloads and logs, never ``repr(fn)``, which would leak bound arguments."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    return (
        getattr(fn, "__qualname__", None)
        or getattr(fn, "__name__", None)
        or type(fn).__name__
    )


def _run_job(
    fn: Callable[..., object],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    node_id: str | None,
    session_id: str,
) -> None:
    deferred_id = str(uuid.uuid4())
    name = _name_of(fn)
    _in_job.set(True)
    _publish(
        DeferredStarted(
            session_id=session_id, deferred_id=deferred_id, name=name, node_id=node_id
        )
    )
    start = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            asyncio.run(_await(result))
    except BaseException as e:  # noqa: BLE001 - recorded as an event so a cancelled job never vanishes
        logger.warning("Deferred job %s failed: %r", name, e)
        _publish(
            DeferredFailure(
                session_id=session_id,
                deferred_id=deferred_id,
                name=name,
                node_id=node_id,
                exception_name=type(e).__name__,
                exception_message=format_error(e),
                duration_seconds=time.perf_counter() - start,
            )
        )
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return
    _publish(
        DeferredCompleted(
            session_id=session_id,
            deferred_id=deferred_id,
            name=name,
            node_id=node_id,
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
