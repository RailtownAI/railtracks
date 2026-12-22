"""Execution ownership and fencing for one root invocation."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from functools import partial
from threading import RLock
from typing import TYPE_CHECKING, Literal, ParamSpec, TypeVar
from uuid import uuid4

from railtracks.exceptions import ContextError

if TYPE_CHECKING:
    from railtracks.pubsub.messages import RequestCompletionMessage

_SHUTDOWN_GRACE_SECONDS = 0.1
_P = ParamSpec("_P")
_T = TypeVar("_T")

StoppedStatus = Literal["cancelled", "abandoned"]


@dataclass(eq=False)
class RunAttempt:
    session_id: str
    id: str = field(default_factory=lambda: str(uuid4()))
    start_time: float = field(default_factory=time.perf_counter)
    lock: RLock = field(default_factory=RLock)
    closing: bool = False
    sealed: bool = False
    error: BaseException | None = None
    fatal_error: Exception | None = None
    root: OwnedRequest | None = None
    pending: dict[str, OwnedRequest] = field(default_factory=dict)

    def close_admission(self) -> None:
        with self.lock:
            self.closing = True


@dataclass
class SessionAttempts:
    """Roots currently using the resources owned by an explicit or implicit Session."""

    closed: bool = False
    active: dict[RunAttempt, Callable[[], None]] = field(default_factory=dict)

    def close(self) -> None:
        self.closed = True
        for stop in list(self.active.values()):
            stop()
        self.active.clear()


@dataclass(eq=False)
class OwnedRequest:
    attempt: RunAttempt
    id: str
    completion: asyncio.Future[RequestCompletionMessage]
    parent: OwnedRequest | None
    task: asyncio.Task[None] | None = None
    record_stop: Callable[[StoppedStatus], None] | None = None
    record_outcome: Callable[[], None] | None = None
    response_settled: bool = False
    start_time: float = field(default_factory=time.perf_counter)
    stopping: bool = False
    workers: dict[asyncio.Future[object], Worker] = field(default_factory=dict)

    def is_within(self, ancestor: OwnedRequest) -> bool:
        request = self
        while request is not None:
            if request is ancestor:
                return True
            request = request.parent
        return False

    def stop(self) -> None:
        """Fence this request before asking its task to stop."""
        with self.attempt.lock:
            if self.stopping:
                return
            self.stopping = True
        if self.task is not None and not self.task.done():
            self.task.cancel()

    def finish(self) -> None:
        self.attempt.pending.pop(self.id, None)
        self.record_stop = None
        self.record_outcome = None
        self.task = None

    def settle_stop(self) -> StoppedStatus | None:
        """Record a stopped request, or discard a submission that was never admitted."""
        status = None
        if self.record_stop is not None:
            running_task = self.task is not None and not self.task.done()
            if running_task or self.running_workers():
                status = "abandoned"
            elif not self.response_settled:
                status = "cancelled"
            if running_task:
                _abandoned_tasks.add(self.task)
                self.task.add_done_callback(_abandoned_tasks.discard)
            if status is not None:
                self.record_stop(status)
            elif self.record_outcome is not None:
                self.record_outcome()
        self.finish()
        self.completion.cancel()
        return status

    def running_workers(self) -> list[asyncio.Future[object]]:
        with self.attempt.lock:
            return [future for future, worker in self.workers.items() if worker.running]


@dataclass
class Worker:
    running: bool = False


_abandoned_tasks: set[asyncio.Task[None]] = set()

current_attempt: ContextVar[RunAttempt | None] = ContextVar(
    "railtracks_attempt", default=None
)
current_request: ContextVar[OwnedRequest | None] = ContextVar(
    "railtracks_request", default=None
)


@contextmanager
def bind_request(request: OwnedRequest | None) -> Iterator[None]:
    token = current_request.set(request)
    try:
        yield
    finally:
        current_request.reset(token)


def accepts_work(attempt: RunAttempt, request: OwnedRequest | None) -> bool:
    if attempt.closing:
        return False
    while request is not None:
        if request.stopping:
            return False
        request = request.parent
    return True


@contextmanager
def context_write(attempt: RunAttempt | None) -> Iterator[None]:
    if attempt is None:
        yield
        return
    with attempt.lock:
        if not accepts_work(attempt, current_request.get()):
            raise ContextError("Cannot write context after the invocation has stopped.")
        yield


async def stop_requests(requests: list[OwnedRequest]) -> list[StoppedStatus]:
    """Stop the selected requests concurrently and record every admitted disposition."""
    for request in requests:
        request.stop()

    tasks = {request.task for request in requests if request.task is not None}
    workers = {worker for request in requests for worker in request.running_workers()}
    if tasks or workers:
        await asyncio.wait(tasks | workers, timeout=_SHUTDOWN_GRACE_SECONDS)

    return [
        status for request in requests if (status := request.settle_stop()) is not None
    ]


async def wait_for_cleanup(
    task: asyncio.Task[None], *, attempt: RunAttempt | None = None
) -> asyncio.CancelledError | None:
    """Wait for a cleanup task even if the waiter is cancelled again."""
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            if cancelled is None:
                cancelled = error
            if attempt is not None and not attempt.sealed and attempt.error is None:
                attempt.error = error
    task.result()
    return cancelled


def _retrieve_exception(future: asyncio.Future[object]) -> None:
    if not future.cancelled():
        future.exception()


async def run_in_worker(
    fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
) -> _T:
    """Keep track of an executor call after cancellation of its asyncio awaiter."""
    request = current_request.get()
    if request is None:
        return await asyncio.to_thread(fn, *args, **kwargs)

    attempt = request.attempt
    loop = asyncio.get_running_loop()
    context = copy_context()
    worker = Worker()

    def invoke() -> _T:
        with attempt.lock:
            if not accepts_work(attempt, request):
                raise asyncio.CancelledError()
            worker.running = True
        try:
            return context.run(partial(fn, *args, **kwargs))
        finally:
            with attempt.lock:
                worker.running = False

    if not accepts_work(attempt, request):
        raise asyncio.CancelledError()
    future = loop.run_in_executor(None, invoke)
    request.workers[future] = worker
    future.add_done_callback(request.workers.pop)
    future.add_done_callback(_retrieve_exception)
    return await asyncio.shield(future)
