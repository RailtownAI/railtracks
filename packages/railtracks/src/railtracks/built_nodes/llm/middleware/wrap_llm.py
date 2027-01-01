import functools
from typing import Awaitable, Callable, overload

from pydantic import BaseModel

from railtracks.events.middleware import (
    MiddlewareModelFailureEvent,
    MiddlewareModelInvocationEvent,
    MiddlewareModelResponseEvent,
)
from railtracks.events.send import emit
from railtracks.llm.history import MessageHistory
from railtracks.llm.middleware import ModelMiddleware, ModelOnlyMiddleware
from railtracks.llm.response import Response
from railtracks.llm.tools.tool import Tool

from ..._types import LLMCall


@overload
def wrap_llm(
    fn: Callable[
        [LLMCall, MessageHistory, type[BaseModel] | None, list[Tool] | None],
        Awaitable[Response],
    ],
    /,
    *,
    name: str | None = None,
) -> ModelMiddleware: ...


@overload
def wrap_llm(
    *, name: str | None = None
) -> Callable[
    [
        Callable[
            [LLMCall, MessageHistory, type[BaseModel] | None, list[Tool] | None],
            Awaitable[Response],
        ]
    ],
    ModelMiddleware,
]: ...


def wrap_llm(
    fn: Callable[
        [LLMCall, MessageHistory, type[BaseModel] | None, list[Tool] | None],
        Awaitable[Response],
    ]
    | None = None,
    /,
    *,
    name: str | None = None,
) -> (
    ModelMiddleware
    | Callable[
        [
            Callable[
                [LLMCall, MessageHistory, type[BaseModel] | None, list[Tool] | None],
                Awaitable[Response],
            ]
        ],
        ModelMiddleware,
    ]
):
    """
    A special decorator to create a middleware wrapper that wraps every call to an llm

    Example usage:
    ```python
    @wrap_llm
    async def my_middleware(llm_call, message_history, schema, tools):
        # do something with the inputs
        response = await llm_call(message_history, schema, tools)
        # do something with the response
        return response
    ```

    To change the model's options for this request only, pass them to ``llm_call``:
    ```python
    await llm_call(message_history, schema, tools, options={"tool_choice": "required"})
    ```
    They replace the options the model was created with (``None`` removes one) and those set by
    earlier middleware, which ``llm_call.options`` holds.
    """

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapped(
            llm_call: LLMCall,
            message_history: MessageHistory,
            schema: type[BaseModel] | None,
            tools: list[Tool] | None,
        ):
            invocation_event = MiddlewareModelInvocationEvent(
                message_history=message_history,
                schema=schema,
                tools=tools,
            )
            await emit(invocation_event)

            try:
                response = await fn(llm_call, message_history, schema, tools)
            except Exception as e:
                failure_event = MiddlewareModelFailureEvent.from_exception(e)
                await emit(failure_event)
                raise e

            response_event = MiddlewareModelResponseEvent(
                response=response,
            )
            await emit(response_event)

            return response

        return ModelOnlyMiddleware(wrapped, name=name)

    if fn is None:
        return decorator
    return decorator(fn)
