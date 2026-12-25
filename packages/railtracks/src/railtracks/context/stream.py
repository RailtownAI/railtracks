"""Track the requests belonging to one streamed invocation, including its tools."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator


class StreamTasks:
    """Own a stream's execution tasks across the shared request publisher."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[object]] = set()
        self.cancelled = False

    def track(self, task: asyncio.Task[object]) -> None:
        # A request may already have been queued when the reader closed the stream.
        if self.cancelled:
            task.cancel()
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def cancel(self) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        for task in self._tasks:
            task.cancel("Stream cancelled")

    async def wait_closed(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)


current_stream: ContextVar[StreamTasks | None] = ContextVar(
    "current_stream", default=None
)


def check_stream_open() -> None:
    """A provider or tool may catch cancellation and still return a value."""
    tasks = current_stream.get()
    if tasks is not None and tasks.cancelled:
        raise asyncio.CancelledError("Stream cancelled")


@contextmanager
def bind_stream(tasks: StreamTasks | None) -> Iterator[None]:
    """Pass ownership across the publisher without propagating the frame's chunk queue."""
    token = current_stream.set(tasks)
    try:
        yield
    finally:
        current_stream.reset(token)
