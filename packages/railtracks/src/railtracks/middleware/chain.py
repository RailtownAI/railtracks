from __future__ import annotations

import copy
from typing import (
    Any,
    Awaitable,
    Callable,
    Generic,
    Iterable,
    ParamSpec,
    TypeVar,
)

from railtracks.events.middleware import (
    MiddlewareFailureEvent,
    MiddlewareInvocationEvent,
    MiddlewareResponseEvent,
)
from railtracks.events.send import emit
from railtracks.middleware.core import Middleware
from railtracks.scope_manager import ScopeManager, null_scope_manager

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _scoped(
    m: Middleware[_P, _R],
    inner: Callable[_P, Awaitable[_R]],
    get_scope_manager: Callable[[], ScopeManager],
):
    middleware_type_id = m.type_id

    async def scoped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        # we need to ensure that the middleware creation event is sent
        await m.start_creation_task()

        # per call, so concurrent runs of this layer can't see each other's exceptions
        from_inner: list[Exception] = []

        async def tracked_inner(*a: _P.args, **kw: _P.kwargs) -> _R:
            try:
                return await inner(*a, **kw)
            except Exception as e:
                from_inner.append(e)
                raise

        wrapped = m.wrap(tracked_inner)

        with get_scope_manager().enter_middleware(
            middleware_type_id,
        ):
            invocation_event = MiddlewareInvocationEvent(args=args, kwargs=kwargs)

            await emit(invocation_event)
            try:
                result = await wrapped(*args, **kwargs)

            except Exception as e:
                event = MiddlewareFailureEvent.from_exception(
                    e, raised_here=not any(e is seen for seen in from_inner)
                )
                await emit(event)
                raise e

            event = MiddlewareResponseEvent(
                response=result,
            )
            await emit(event)

            return result

    return scoped


class MiddlewareChain(Generic[_P, _R]):
    def __init__(
        self,
        middleware: Iterable[Middleware[_P, _R]] | None = None,
        get_scope_manager: Callable[[], ScopeManager] = null_scope_manager,
    ) -> None:
        self._middleware: list[Middleware[_P, _R]] = (
            list(middleware) if middleware is not None else []
        )
        self.get_scope_manager = get_scope_manager

    def __deepcopy__(self, memo: dict[int, Any]) -> MiddlewareChain[_P, _R]:
        """Shallow-copy the middleware list so stateful middleware instances
        (e.g. ``MaxCalls``, ``Lock``) are preserved by reference across
        ``Node.safe_copy()``.  Other attributes are still deep-copied."""
        cls = type(self)
        result = cls.__new__(cls)
        memo[id(self)] = result
        result._middleware = list(self._middleware)  # shallow copy
        result.get_scope_manager = copy.deepcopy(self.get_scope_manager, memo)
        return result

    def add_middleware(self, m: Middleware[_P, _R]) -> None:
        """Append a user outer middleware (outermost band). Runs around the whole call."""
        self._middleware.append(m)

    @property
    def middleware(self) -> list[Middleware[_P, _R]]:
        """User-layer outer middleware (excludes system-registered layers)."""
        return list(self._middleware)

    async def run(
        self,
        core: Callable[_P, Awaitable[_R]],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _R:
        func = core
        for m in reversed(self._middleware):
            func = _scoped(m, func, self.get_scope_manager)

        return await func(*args, **kwargs)

    def __repr__(self) -> str:
        return f"MiddlewareChain(middleware={self._middleware!r}, "
