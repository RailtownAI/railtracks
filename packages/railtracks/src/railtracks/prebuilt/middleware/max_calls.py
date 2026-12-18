from __future__ import annotations

import threading
import uuid
import weakref
from dataclasses import dataclass
from typing import Any

from typing_extensions import Never

from railtracks.context.central import is_context_present, safe_get_runner_context
from railtracks.middleware.core import Middleware


@dataclass(eq=False)  # hashable by identity, for the WeakSet
class _CallCount:
    calls: int = 0

    def encode(self) -> dict[str, int]:
        """The count as context snapshots record it."""
        return {"calls": self.calls}


class MaxCalls(Middleware[Any, Any, Never]):
    """Fail the wrapped call once it has been invoked ``max_calls`` times.

    Slot-agnostic: works both as node middleware (``middleware=``) and as model
    middleware (``model_middleware=``) — it only counts invocations of ``call``
    and never inspects the arguments::

        import railtracks as rt
        from railtracks.prebuilt import middleware

        rt.agent_node(
            "Agent",
            llm=rt.llm.OpenAILLM(model_name="gpt-6-luna"),
            middleware=[middleware.MaxCalls(5)],  # cap calls to the whole node
            model_middleware=[middleware.MaxCalls(5)],  # cap raw model calls
        )

    The count is kept in ``rt.context`` under a key unique to this instance, so it
    starts from zero in every session, concurrent ones included. A single
    ``MaxCalls`` instance shared across nodes within the same session enforces a
    combined budget, while a fresh instance per node gives each its own limit. A
    bare top-level ``rt.call`` is its own run, so hold several calls under one
    budget by running them inside a ``Flow``.

    Outside a run, :attr:`call_count` reads the count of the run that last made a
    call, so a finished run's spend stays readable. :meth:`reset` resets that
    count, or the active session's inside a run; :meth:`reset_all` resets every
    session still running too.

    Args:
        max_calls: Number of calls allowed before the limit is enforced.
        custom_message: Message to raise once the limit is exceeded. Defaults
            to ``"Maximum number of calls exceeded"``.

    Raises:
        MaxCallsExceededError: Once ``call`` has already been invoked
            ``max_calls`` times.
    """

    def __init__(
        self,
        max_calls: int,
        custom_message: str | None = None,
    ):
        self._max_calls = max_calls
        self._custom_message = custom_message
        # one key per instance, so two budgets never share a count
        self._context_key = f"max_calls_{uuid.uuid4().hex[:8]}"
        # calls made outside any run count here
        self._unscoped = _CallCount()
        # what call_count reads outside a run: the count of the run that last called
        self._last = self._unscoped
        # every count still in use; a finished session's drops out on its own
        self._counts: weakref.WeakSet[_CallCount] = weakref.WeakSet([self._unscoped])
        # flows on separate threads can share this instance
        self._counts_lock = threading.Lock()
        super().__init__(self._middleware_fn)

    @property
    def max_calls(self) -> int:
        """The maximum number of calls allowed before raising."""
        return self._max_calls

    def _run_count(self) -> _CallCount | None:
        """The active session's count, or ``None`` if it hasn't made a call yet."""
        # the store directly, so counting records no context get/put events
        store = safe_get_runner_context().external_context
        try:
            return store.get(self._context_key)
        except KeyError:
            return None

    def _start_run_count(self) -> _CallCount:
        """The active session's count, created on its first call."""
        store = safe_get_runner_context().external_context
        try:
            return store.get(self._context_key)
        except KeyError:
            count = _CallCount()
            store.put(self._context_key, count)
            with self._counts_lock:
                self._counts.add(count)
            return count

    def _count(self) -> _CallCount | None:
        """The active session's count, or outside a run, the most recent run's."""
        if is_context_present():
            return self._run_count()
        return self._last

    @property
    def call_count(self) -> int:
        """Calls in the active session, or outside a run, in the most recent one."""
        count = self._count()
        return 0 if count is None else count.calls

    def reset(self) -> None:
        """Reset the counter that :attr:`call_count` reads."""
        count = self._count()
        if count is not None:
            count.calls = 0

    def reset_all(self) -> None:
        """Reset every counter: each session still running, and calls made outside a run."""
        with self._counts_lock:
            counts = list(self._counts)
        for count in counts:
            count.calls = 0

    async def _middleware_fn(self, call, *args, **kwargs):
        # a call outside any run must not spend a finished run's budget
        count = self._start_run_count() if is_context_present() else self._unscoped
        self._last = count
        # Read-modify-write is safe under one event loop: no await between them.
        if count.calls >= self._max_calls:
            if self._custom_message:
                raise MaxCallsExceededError(self._custom_message)
            raise MaxCallsExceededError("Maximum number of calls exceeded")
        count.calls += 1
        return await call(*args, **kwargs)


class MaxCallsExceededError(Exception):
    """Raised when a :class:`MaxCalls`-wrapped call is invoked past its limit."""
