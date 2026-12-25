"""Process-wide workers for blocking model calls, shared across event loops."""

import asyncio
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")

_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


def _reset_after_fork() -> None:
    # The child inherits the executor and lock, but none of its worker threads.
    global _pool, _pool_lock
    _pool = None
    _pool_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _model_pool() -> ThreadPoolExecutor:
    global _pool
    # Two synchronous Flow.invoke calls can start on different threads.
    with _pool_lock:
        if _pool is None:
            value = os.getenv("RAILTRACKS_MODEL_CALL_WORKERS", "64")
            try:
                workers = int(value)
                if workers < 1:
                    raise ValueError
            except ValueError:
                raise ValueError(
                    f"RAILTRACKS_MODEL_CALL_WORKERS must be a positive integer, got {value!r}"
                ) from None
            _pool = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="railtracks-model"
            )
        return _pool


def submit_model_call(
    func: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
) -> asyncio.Future[_T]:
    """Submit blocking work with the caller's session and tracing context."""
    loop = asyncio.get_running_loop()
    call = partial(func, *args, **kwargs)
    return loop.run_in_executor(_model_pool(), copy_context().run, call)
