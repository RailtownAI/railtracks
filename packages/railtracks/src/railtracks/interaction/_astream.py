from __future__ import annotations

import asyncio
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Generator,
    Generic,
    ParamSpec,
    TypeVar,
)
from uuid import uuid4

from railtracks.context.central import (
    activate_publisher,
    get_local_config,
    get_publisher,
    is_context_active,
    is_context_present,
)
from railtracks.context.stream import StreamTasks, bind_stream, current_stream
from railtracks.exceptions import GlobalTimeOutError, NodeCreationError
from railtracks.pubsub.messages import RequestCompletionMessage
from railtracks.pubsub.utils import output_mapping
from railtracks.utils.logging import get_rt_logger

from .utils import (
    begin_top_level,
    end_top_level,
    request_creation,
    top_level_message_filter,
)

if TYPE_CHECKING:
    from railtracks._session import Session
    from railtracks.nodes.nodes import Node

_P = ParamSpec("_P")
_TOutput = TypeVar("_TOutput")

logger = get_rt_logger(__name__)

# sentinel used to mark "no result yet" (None is a valid node result)
_UNSET = object()

# strong references to running drivers, so an abandoned stream's run isn't garbage-collected
_drivers: set[asyncio.Task[None]] = set()


class Stream(Generic[_TOutput], AsyncIterator[Any]):
    """
    The handle returned by `rt.astream(...)`.

    Async-iterate a `Stream` to receive the chunks emitted during the run (`str` tokens,
    plus a `MediaChunk` for each piece of audio or image output), then read the node's
    final return value from `.result`. The final result may
    differ from the concatenation of the chunks (e.g. when output guardrails correct the
    buffered response).

    A `Stream` is also awaitable: `await stream` runs it to completion (discarding unread
    chunks) and returns the final result, which is useful when you break out of iteration
    early but still want the result. A plain `break` leaves the run going.

    Use `async with rt.astream(...) as stream` to stop an unfinished run on exit, or
    call `await stream.aclose()`. Cancelling a reader waiting for a chunk also closes
    the stream. Cancellation inside the loop body requires the context manager or an
    explicit close. A synchronous tool already executing may finish in its thread.

    If the node raises, the exception propagates out of the `async for` loop (or the
    `await`), exactly like `rt.call`.

    Iterate (and await) a `Stream` from a single task. The run honors the session's
    `timeout` as a wall-clock limit.
    """

    def __init__(
        self,
        node: type[Node[_P, _TOutput]],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        on_start: Callable[[], None] | None = None,
        on_close: Callable[[], None] | None = None,
    ):
        """
        Creates a new (not yet started) streamed invocation. Prefer `rt.astream(...)` over
        constructing this directly.

        Args:
            node: The node type to invoke.
            args: The positional arguments to pass to the node.
            kwargs: The keyword arguments to pass to the node.
            on_start: Called once, inside the task that drives the run, before the run is
                launched.
            on_close: Called once, inside the same task, when the run finishes, errors,
                times out, or is cancelled.
        """
        self._node = node
        self._args = args
        self._kwargs = kwargs

        # identifies this run so the completion subscriber can match its terminal message
        self._request_id = str(uuid4())

        self._queue: asyncio.Queue[tuple[str, Any]] | None = None
        self._driver: asyncio.Task[None] | None = None
        self._tasks = StreamTasks()
        self._finished = False
        self._result: Any = _UNSET
        self._error: BaseException | None = None
        self._sub_id: str | None = None
        self._timeout: float | None = None
        # set when this stream is the top-level request, not a call from inside a node
        self._top_level_start: float | None = None
        # run-context hooks supplied by the caller (session setup/teardown lives there,
        # not in the Stream. see rt.astream)
        self._on_start = on_start
        self._on_close = on_close
        self._closed = False

    # ------------------------------------------------------------------ lifecycle

    async def __aenter__(self) -> Stream[_TOutput]:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop an unfinished run and wait for teardown. Repeated closes are safe.

        A cancelled stream yields no more chunks and raises `asyncio.CancelledError`
        on result access. A completed run keeps its result or exception.
        """
        self._finished = True
        driver = self._driver
        if not self._closed and not self._tasks.cancelled:
            self._error = asyncio.CancelledError("Stream cancelled")
            self._tasks.cancel()
            if driver is not None:
                driver.cancel("Stream cancelled")
        if driver is not None:
            # Concurrent close callers must not cancel teardown a second time.
            await asyncio.shield(asyncio.gather(driver, return_exceptions=True))
            self._queue = None

    def _launch(self) -> asyncio.Queue[tuple[str, Any]]:
        """Starts the task that drives the run on first iteration; returns the queue the
        reader takes chunks from."""
        if self._queue is None:
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            self._queue = queue
            driver = asyncio.create_task(self._drive(), name="rt.astream driver")
            _drivers.add(driver)
            driver.add_done_callback(_drivers.discard)

            def wake_reader(task: asyncio.Task[None]) -> None:
                # A parent can cancel the driver before _drive runs its error handler.
                if task.cancelled() and self._error is None and self._result is _UNSET:
                    self._error = asyncio.CancelledError("Stream cancelled")
                    self._finished = True
                queue.put_nowait(("done", None))

            driver.add_done_callback(wake_reader)
            self._driver = driver
            parent = current_stream.get()
            if parent is not None:
                parent.track(driver)
        return self._queue

    async def _drive(self) -> None:
        """Run the node in a separate task so its session stays out of the reader's context."""
        assert self._queue is not None
        try:
            done = await self._start()
            # the session's publisher loop ends when the session closes, after which the
            # run's completion can never arrive (e.g. a stream abandoned inside a node)
            publisher_loop = get_publisher().pub_loop
            assert publisher_loop is not None
            finished, _ = await asyncio.wait(
                {done, publisher_loop},
                timeout=self._timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if done not in finished:
                if publisher_loop in finished:
                    raise RuntimeError(
                        "The session closed before the stream's run finished."
                    )
                assert self._timeout is not None
                raise GlobalTimeOutError(timeout=self._timeout)
            self._result = output_mapping(done.result())
        except BaseException as e:
            self._error = e
            self._tasks.cancel()
            if isinstance(e, asyncio.CancelledError):
                raise
        finally:
            try:
                await self._cleanup()
            except Exception:
                logger.exception("Failed to close the stream's run cleanly.")

    async def _start(self) -> asyncio.Future[RequestCompletionMessage]:
        """Subscribes for the run's completion, then publishes the entry request with its
        chunk queue attached. Returns the future the completion message lands on."""
        assert self._queue is not None

        # let the caller set up the run context (e.g. open a session); the Stream stays
        # out of session lifecycle entirely.
        if self._on_start is not None:
            self._on_start()

        if not is_context_active():
            self._top_level_start = await begin_top_level(self._node)
        await activate_publisher()
        publisher = get_publisher()

        # a fatal failure ends the whole run, so even a stream inside a node stops on one;
        # otherwise it would wait for a completion the closed session can't deliver
        is_done = top_level_message_filter(self._request_id)
        done: asyncio.Future[RequestCompletionMessage] = (
            asyncio.get_running_loop().create_future()
        )

        def _subscriber(message: RequestCompletionMessage) -> None:
            if is_done(message) and not done.done():
                done.set_result(message)

        # subscribe BEFORE publishing the request so the completion can't be missed
        self._sub_id = publisher.subscribe(_subscriber, name="astream subscriber")

        self._timeout = get_local_config().timeout

        # token chunks are written onto the queue directly by the streamed frame's LLM node
        # (via the frame-local queue carried in its context)
        with bind_stream(self._tasks):
            request = request_creation(
                self._request_id, self._node, self._args, self._kwargs, self._queue
            )
        await publisher.publish(request)
        return done

    async def _cleanup(self) -> None:
        """Ends a top-level run, then hands teardown of the run context back to the
        caller."""
        if self._sub_id is not None:
            try:
                get_publisher().unsubscribe(self._sub_id)
            except Exception:
                # the publisher may already be gone (e.g. session shut down); nothing to do.
                logger.debug("Failed to unsubscribe astream subscriber.", exc_info=True)
            self._sub_id = None

        # tear down whatever on_start set up (e.g. a session); run at most once.
        if not self._closed:
            self._closed = True
            try:
                if self._tasks.cancelled:
                    await self._tasks.wait_closed()
                if self._top_level_start is not None:
                    await end_top_level(self._top_level_start, self._error)
            finally:
                if self._on_close is not None:
                    self._on_close()

    # ------------------------------------------------------------------ iteration

    def __aiter__(self) -> Stream[_TOutput]:
        return self

    async def __anext__(self) -> Any:
        """Returns the next chunk, or raises `StopAsyncIteration` once the run finishes
        (resolving `.result`), or the node's error / `GlobalTimeOutError`."""
        if self._finished:
            raise StopAsyncIteration

        queue = self._launch()
        try:
            kind, payload = await queue.get()
        except asyncio.CancelledError:
            await self.aclose()
            raise

        if self._finished:
            raise StopAsyncIteration
        if kind == "chunk":
            return payload

        self._finished = True
        if self._error is not None:
            raise self._error
        raise StopAsyncIteration

    # ------------------------------------------------------------------ result access

    @property
    def result(self) -> _TOutput:
        """
        The node's final return value.

        Only available once the stream has been fully consumed (or awaited).

        Returns:
            _TOutput: The value the node returned (e.g. a `StringResponse` for agents).

        Raises:
            RuntimeError: If the stream has not finished yet.
            BaseException: The node's own exception, if the run failed.
        """
        if self._error is not None:
            raise self._error
        if self._result is _UNSET:
            raise RuntimeError(
                "The stream has not finished yet. Iterate it to completion (or use "
                "`final = await stream`) before accessing `.result`."
            )
        return self._result

    async def _drain(self) -> _TOutput:
        """Consumes the rest of the stream (discarding unread chunks) and returns the result."""
        async for _ in self:
            pass
        return self.result

    def __await__(self) -> Generator[Any, None, _TOutput]:
        """Awaiting a Stream consumes it to completion and returns the final result."""
        return self._drain().__await__()


def astream(
    node_: type[Node[_P, _TOutput]],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> Stream[_TOutput]:
    """
    Invoke an agent node with streaming enabled and return a `Stream` over its emitted chunks.

    Async-iterate the returned `Stream` for token chunks and read `.result` for the final
    return value, or `await` it directly when you only want the result. Streaming is
    frame-local: only the node invoked here streams its LLM responses; nested `rt.call`
    children run buffered. Use `async with rt.astream(...) as stream` to cancel an
    unfinished run on exit, or call `await stream.aclose()` explicitly.

    Args:
        node_: The agent node class to invoke (built with `rt.agent_node(...)`). Only agent
            nodes are accepted; a `@function_node` / tool node has no token stream to
            surface, so use `rt.call` for those.
        *args: The positional arguments to pass to the node.
        **kwargs: The keyword arguments to pass to the node.

    Returns:
        Stream[_TOutput]: An async iterator over the chunks, with the final result available
            via `.result` (or by awaiting the stream).

    Raises:
        NodeCreationError: If `node_` is not an agent node.
    """
    # local import to prevent circular import issues (mirrors rt.call)
    from railtracks.nodes.nodes import Node

    # rt.astream streams an agent's LLM tokens, so it only accepts agent nodes built with
    # rt.agent_node(...). Validate the input up front: anything that is not an agent `Node`
    # subclass (a @function_node / tool node, or a raw value) has no token stream to surface,
    # so it is rejected here rather than unpacked use rt.call instead.
    is_agent_node = (
        isinstance(node_, type) and issubclass(node_, Node) and node_.type() == "Agent"
    )
    if not is_agent_node:
        name = getattr(node_, "__name__", None) or repr(node_)
        raise NodeCreationError(
            message=f"rt.astream only supports agent nodes, but {name!r} is not one.",
            notes=[
                "Pass an agent built with rt.agent_node(...) to rt.astream(...).",
                "To run a function/tool node, use rt.call(...) instead.",
            ],
        )
    node = node_

    # Session lifecycle is owned here, not by the Stream handle. When called outside any
    # session we open one and hold it in this closure; the Stream calls `_close` back once
    # it finishes (see Stream.on_start / on_close), so the session's open/close logic lives
    # with astream rather than inside the returned object.
    session: Session | None = None

    def _open() -> None:
        nonlocal session
        if not is_context_present():
            from railtracks import Session  # lazy import to avoid a circular import

            session = Session(_internal_creation=True)

    def _close() -> None:
        nonlocal session
        if session is not None:
            session.__exit__(None, None, None)
            session = None

    return Stream(node, args, kwargs, on_start=_open, on_close=_close)
