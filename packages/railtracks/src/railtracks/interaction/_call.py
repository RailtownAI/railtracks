from __future__ import annotations

import asyncio
from typing import (
    TYPE_CHECKING,
    ParamSpec,
    TypeVar,
    overload,
)

from railtracks.context.central import get_attempt, get_local_config, is_context_present
from railtracks.exceptions import GlobalTimeOutError
from railtracks.nodes.utils import extract_node_from_function

from .utils import execute_request, run_attempt

if TYPE_CHECKING:
    from railtracks.built_nodes.function.base import RTFunction
    from railtracks.nodes.nodes import Node

_P = ParamSpec("_P")
_TOutput = TypeVar("_TOutput")


@overload
async def call(
    node_: type[Node[_P, _TOutput]],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _TOutput: ...


@overload
async def call(
    node_: RTFunction[_P, _TOutput],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _TOutput: ...


async def call(
    node_: type[Node[_P, _TOutput]] | RTFunction[_P, _TOutput],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _TOutput:
    """
    Call a node from within a node inside the framework. This will return a coroutine that you can interact with
    in whatever way using async/await logic.

    Usage:
    ```python
    # for sequential operation
    result = await call(NodeA, "hello world", 42)

    # for parallel operation
    tasks = [call(NodeA, "hello world", i) for i in range(10)]
    results = await asyncio.gather(*tasks)
    ```

    Args:
        node: The node type you would like to create. This could be a function decorated with `@function_node`, a function, or a Node instance.
        *args: The arguments to pass to the node
        **kwargs: The keyword arguments to pass to the node
    """
    node: type[Node[_P, _TOutput]]

    if hasattr(node_, "node_type"):
        # local import to prevent circular import issues (note it is a purely type checking import)
        from railtracks.built_nodes.function.base import RTFunction

        assert isinstance(node_, RTFunction)
        node = extract_node_from_function(node_)
    else:
        node = node_

    # if the context is none then we will need to create a wrapper for the state object to work with.
    if not is_context_present():
        # we have to use lazy import here to prevent a circular import issue. This is a must have unfortunately.
        from railtracks import Session

        with Session(_internal_creation=True):
            result = await _start(node, args=args, kwargs=kwargs)
            return result

    if get_attempt() is None:
        return await _start(node, args=args, kwargs=kwargs)

    return await execute_request(node, args=args, kwargs=kwargs)


async def _start(
    node: type[Node[_P, _TOutput]],
    args,
    kwargs,
) -> _TOutput:
    async with run_attempt(node):
        timeout = get_local_config().timeout
        if timeout is not None and timeout <= 0:
            raise GlobalTimeOutError(timeout=timeout)
        budget = asyncio.timeout(timeout)
        try:
            async with budget:
                return await execute_request(node, args=args, kwargs=kwargs)
        except asyncio.TimeoutError as error:
            if not budget.expired():
                raise
            raise GlobalTimeOutError(timeout=timeout) from error
