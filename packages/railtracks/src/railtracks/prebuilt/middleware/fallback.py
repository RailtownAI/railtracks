from __future__ import annotations

import inspect
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Iterator, ParamSpec, TypeVar

from railtracks.built_nodes.function.base import RTFunction
from railtracks.context.central import (
    get_current_scope,
    get_local_config,
    get_stream_queue,
    is_context_present,
    restore_scope,
)
from railtracks.context.scope_link import ScopeLink
from railtracks.context.session_context import ScopeEntry, ScopeKind
from railtracks.exceptions import GlobalTimeOutError, LLMError
from railtracks.exceptions._base import is_fatal
from railtracks.guardrails.core.errors import GuardrailBlockedError
from railtracks.guardrails.core.interfaces import BaseGuardrail
from railtracks.interaction._call import call as call_node
from railtracks.middleware.core import Middleware
from railtracks.middleware.verdict import VerifierRejectedError
from railtracks.nodes.nodes import Node
from railtracks.prebuilt.middleware.max_calls import MaxCallsExceededError

_P = ParamSpec("_P")
_R = TypeVar("_R")

_STOP_ERRORS = (
    MaxCallsExceededError,
    TimeoutError,
    GlobalTimeOutError,
    GuardrailBlockedError,
    VerifierRejectedError,
)


def _must_stop(error: BaseException) -> bool:
    # The agent translates model middleware exceptions to LLMError with an
    # explicit cause. A broad on= must never turn a control decision into work.
    seen: set[int] = set()
    while id(error) not in seen:
        seen.add(id(error))
        if (
            not isinstance(error, Exception)
            or is_fatal(error)
            or isinstance(error, _STOP_ERRORS)
        ):
            return True
        if error.__cause__ is None:
            return False
        error = error.__cause__
    return True


@dataclass(frozen=True)
class _FallbackScope(ScopeLink[ScopeEntry]):
    """The dispatching middleware frame, shared only by its backup requests."""

    tried: set[type[Node]] = field(default_factory=set, compare=False)


@contextmanager
def _attempts(scope: ScopeLink[ScopeEntry] | None) -> Iterator[set[type[Node]]]:
    if scope is None:
        yield set()
        return

    # A normal child call inside a node body starts a new fallback chain.
    link: ScopeLink[ScopeEntry] | None = scope
    while link is not None and link.value.kind is not ScopeKind.NODE_BODY:
        if isinstance(link, _FallbackScope):
            yield link.tried
            return
        link = link.parent

    # rt.call passes the current scope to the child task. Keep the same
    # middleware identity for events, and restore the caller even on cancellation.
    dispatch = _FallbackScope(scope.value, scope.parent)
    with restore_scope(dispatch, run_id=None):
        yield dispatch.tried


class Fallback(Middleware[_P, _R]):
    """Try backup nodes in order after a recoverable node failure.

    Attach to a node's `middleware`. Backups receive the original arguments
    through `rt.call` and must accept the same input and return the same type.
    Each attempt starts fresh and may repeat tools that already ran.

    Args:
        backups: One or more concrete nodes or decorated functions.
        on: Exception types eligible for fallback. Defaults to `(LLMError,)`.
            Budgets, local deadlines, rejections and fatal errors always stop.
    """

    def __init__(
        self,
        *backups: type[Node[_P, _R]] | RTFunction[_P, _R],
        on: tuple[type[Exception], ...] = (LLMError,),
    ):
        if not backups:
            raise ValueError("Fallback requires at least one backup node")
        if (
            not isinstance(on, tuple)
            or not on
            or not all(
                isinstance(exc, type) and issubclass(exc, Exception) for exc in on
            )
        ):
            raise TypeError("on must be a non-empty tuple of Exception subclasses")
        self._on = on
        self._backups: list[type[Node[_P, _R]]] = []
        for backup in backups:
            node = backup.node_type if isinstance(backup, RTFunction) else backup
            if (
                not isinstance(node, type)
                or not issubclass(node, Node)
                or inspect.isabstract(node)
            ):
                raise TypeError(f"Expected a concrete backup node, got {backup!r}")
            self._backups.append(node)
        super().__init__(self._middleware_fn)

    async def _middleware_fn(
        self, call: Callable[_P, Awaitable[_R]], *args: _P.args, **kwargs: _P.kwargs
    ) -> _R:
        scope = get_current_scope() if is_context_present() else None
        frame = (
            scope.find(lambda e: e.kind in (ScopeKind.NODE, ScopeKind.LLM))
            if scope
            else None
        )
        if frame and frame.kind is ScopeKind.LLM:
            raise TypeError("Fallback belongs in middleware, not model_middleware")
        primary = frame.node_type if frame else None
        # A nested rt.call does not stream. Strict sessions terminate on the
        # first failed child, before the caller can choose another backup.
        if is_context_present() and (
            get_stream_queue() is not None or get_local_config().end_on_error
        ):
            return await call(*args, **kwargs)

        try:
            return await call(*args, **kwargs)
        except self._on as error:
            if _must_stop(error):
                raise
            last_error = error

        with _attempts(scope) as tried:
            for node in self._candidates(primary, tried, last_error):
                try:
                    return await call_node(node, *args, **kwargs)
                except self._on as error:
                    if _must_stop(error):
                        raise
                    last_error = error
        raise last_error

    def _candidates(
        self, primary: type[Node] | None, tried: set[type[Node]], error: Exception
    ) -> Iterator[type[Node[_P, _R]]]:
        guards: list[BaseGuardrail] = []
        if primary is not None:
            tried.add(primary)
            layers = primary._user_middleware
            # Inner verifiers would miss backup results and input rewrites.
            if self in layers and layers[-1] is not self:
                raise ValueError(
                    "Place Fallback last in the node middleware list"
                ) from error
            guards = [
                m
                for m in primary._user_model_middleware
                if isinstance(m, BaseGuardrail)
            ]
        for node in self._backups:
            if node in tried:
                continue
            tried.add(node)
            if any(guard not in node._user_model_middleware for guard in guards):
                raise ValueError(
                    "Fallback backups must share the primary's model guardrails"
                ) from error
            yield node
