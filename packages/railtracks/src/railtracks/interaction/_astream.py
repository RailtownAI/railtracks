from __future__ import annotations

import asyncio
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

from railtracks._attempt import current_request, wait_for_cleanup
from railtracks.context.central import get_attempt, get_local_config, is_context_present
from railtracks.exceptions import GlobalTimeOutError, NodeCreationError
from railtracks.utils.logging import get_rt_logger

from .utils import execute_request, run_attempt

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
    early but still want the result. Breaking leaves the stream running within its attempt.

    The run is driven by a task the `Stream` owns, so it opens and closes its session
    whatever the reader does: a stream that is broken out of and never read again still
    finishes and closes its run if it owns the attempt. Cancelling the reader while it
    waits for the next chunk stops the invocation and waits for bounded cleanup, as
    cancelling `await rt.call(...)` does. Work whose exit cannot be confirmed is recorded as
    abandoned. A cancellation landing elsewhere in the
    `async for` body never reaches the stream, so the run finishes normally.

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

        self._queue: asyncio.Queue[tuple[str, Any]] | None = None
        self._driver: asyncio.Task[None] | None = None
        self._finished = False
        self._result: Any = _UNSET
        self._error: BaseException | None = None
        # run-context hooks supplied by the caller (session setup/teardown lives there,
        # not in the Stream. see rt.astream)
        self._on_start = on_start
        self._on_close = on_close

    # ------------------------------------------------------------------ lifecycle

    def _launch(self) -> asyncio.Queue[tuple[str, Any]]:
        """Starts the task that drives the run on first iteration; returns the queue the
        reader takes chunks from."""
        if self._queue is None:
            self._queue = asyncio.Queue()
            driver = asyncio.create_task(self._drive(), name="rt.astream driver")
            _drivers.add(driver)
            driver.add_done_callback(_drivers.discard)
            self._driver = driver
        return self._queue

    async def _drive(self) -> None:
        """Runs the node to completion and closes the run, then puts the terminal
        ("done", None) marker on the queue. Runs in its own task, so the session it opens
        never lands in the reader's context."""
        assert self._queue is not None
        try:
            if self._on_start is not None:
                self._on_start()
            if get_attempt() is None:
                async with run_attempt(self._node):
                    self._result = await self._execute()
            else:
                self._result = await self._execute()
        except BaseException as error:
            self._error = error
            if isinstance(error, asyncio.CancelledError):
                raise
        finally:
            try:
                if self._on_close is not None:
                    self._on_close()
            except Exception:
                logger.exception("Failed to close the stream's session.")
            finally:
                self._queue.put_nowait(("done", None))

    async def _execute(self) -> _TOutput:
        timeout = get_local_config().timeout
        budget = asyncio.timeout(timeout)
        try:
            async with budget:
                return await execute_request(
                    self._node, self._args, self._kwargs, self._queue
                )
        except asyncio.TimeoutError as error:
            if not budget.expired():
                raise
            raise GlobalTimeOutError(timeout=timeout) from error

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
            # the reader was cancelled (e.g. a client disconnected), so the run is too;
            # wait for the run to close before the cancellation reaches the caller
            assert self._driver is not None
            self._driver.cancel()
            self._finished = True
            try:
                await wait_for_cleanup(self._driver)
            except asyncio.CancelledError:
                pass
            request = current_request.get()
            attempt = get_attempt()
            if (
                request is not None
                and request.stopping
                and attempt is not None
                and attempt.fatal_error is not None
            ):
                self._error = attempt.fatal_error
                raise self._error
            raise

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
    children run buffered.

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
