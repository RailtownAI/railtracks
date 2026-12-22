"""Executor adapter set by the runtime while an LLM runs inside a node."""

import asyncio
from collections.abc import Callable, Coroutine
from contextvars import ContextVar
from typing import ParamSpec, Protocol, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")


class _WorkerRunner(Protocol):
    def __call__(
        self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> Coroutine[object, object, _T]: ...


worker_runner: ContextVar[_WorkerRunner] = ContextVar(
    "railtracks_model_worker_runner", default=asyncio.to_thread
)


async def run_in_worker(
    fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
) -> _T:
    return await worker_runner.get()(fn, *args, **kwargs)
