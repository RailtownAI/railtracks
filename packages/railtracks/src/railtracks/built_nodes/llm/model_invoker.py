from __future__ import annotations

import asyncio
from contextlib import aclosing
from copy import deepcopy
from typing import Any, AsyncIterator, Awaitable, Callable

from pydantic import BaseModel

from railtracks.built_nodes._types import ModelSource
from railtracks.built_nodes.llm.middleware.wrap_llm import wrap_llm
from railtracks.context.central import claim_llm_registration, get_stream_queue
from railtracks.context.stream import check_stream_open
from railtracks.events.llm import (
    LLMCreationEvent,
    LLMFailureEvent,
    LLMInvocationEvent,
    LLMResponseEvent,
)
from railtracks.events.send import emit
from railtracks.exceptions.errors import LLMError
from railtracks.llm.history import MessageHistory
from railtracks.llm.middleware import ModelMiddleware
from railtracks.llm.model import ModelBase
from railtracks.llm.response import MediaChunk, Response, StreamItem
from railtracks.llm.tools.tool import Tool
from railtracks.middleware.chain import MiddlewareChain
from railtracks.scope_manager import ScopeManager, null_scope_manager
from railtracks.utils.logging import get_rt_logger

logger = get_rt_logger(__name__)


def _stream_queue_if_enabled(
    model: ModelBase, tools: list[Tool] | None
) -> asyncio.Queue[Any] | None:
    """
    Frame-level streaming decision for a single model call.

    Streaming is requested at the call site (`rt.astream`), which sets a per-call queue on the
    entry frame's context. This returns that queue only when streaming is genuinely available
    for this call, otherwise None (the call runs buffered). A tool-calling request against a
    model that cannot stream tool calls falls back to a buffered call (with a warning) instead
    of erroring.
    """
    queue = get_stream_queue()
    if queue is None:
        return None
    if (
        tools is not None
        and len(tools) > 0
        and not model.supports_streamed_tool_calling()
    ):
        logger.warning(
            "Streaming is not supported by %s (%s) for tool calling; falling back to a "
            "buffered response.",
            model.model_name(),
            model.model_provider(),
        )
        return None
    return queue


async def _drain_to_queue(
    model_stream: AsyncIterator[StreamItem],
    queue: asyncio.Queue[Any],
    messages: MessageHistory | None = None,
) -> Response:
    """
    Consumes a model stream, forwarding each chunk (`str` text or a `MediaChunk`) onto the
    astream queue and returning the terminal `Response`.

    Mirrors the buffered call's fail-fast contract: if the stream ends without producing a
    `Response`, or yields an item of another type, an `LLMError` is raised rather than
    returning a partial result. `messages` is
    attached to that error so the streaming failure carries the same context as a buffered one.
    """
    final: Response | None = None
    async for item in model_stream:
        # A provider can yield a final delta after catching cancellation.
        check_stream_open()
        if isinstance(item, Response):
            final = item
        elif isinstance(item, (str, MediaChunk)):
            queue.put_nowait(("chunk", item))
        else:
            raise LLMError(
                reason=f"The stream yielded a {type(item).__name__}; expected str, "
                "MediaChunk or a final Response.",
                message_history=messages,
            )

    if final is None:
        raise LLMError(
            reason="The stream did not yield a final Response object.",
            message_history=messages,
        )

    return final


@wrap_llm
async def _llm_observe(
    call: Callable[
        [MessageHistory, type[BaseModel] | None, list[Tool] | None],
        Awaitable[Response],
    ],
    message_history: MessageHistory,
    schema: type[BaseModel] | None,
    tools: list[Tool] | None,
) -> Response:
    prev_message_history = deepcopy(message_history)
    invocation_event = LLMInvocationEvent(
        message_input=prev_message_history,
    )
    await emit(invocation_event)
    try:
        response: Response = await call(message_history, schema, tools)
    except Exception as e:
        event = LLMFailureEvent.from_exception(e, message_input=prev_message_history)
        await emit(event)
        raise e

    event = LLMResponseEvent(
        message_input=prev_message_history,
        output=response.message,
        reported_model_name=response.message_info.model_name,
        input_tokens=response.message_info.input_tokens,
        output_tokens=response.message_info.output_tokens,
        total_cost=response.message_info.total_cost,
        system_fingerprint=response.message_info.system_fingerprint,
        latency=response.message_info.latency,
        finish_reason=response.message_info.finish_reason,
    )
    await emit(event)
    return response


class ModelInvoker:
    """
    Coordinates a single LLM model call through a :class:`MiddlewareChain`.

    The middleware operates around the *raw* model call, once per model
    round-trip (i.e. inside the tool-calling loop). The core callable takes
    ``(messages, schema, tools)`` and returns a :class:`Response`. Middleware wraps
    symmetrically (an earlier list entry is outer: it runs first going in and last
    coming out), so a ``@pre_llm``/``@wrap_llm`` layer earlier in the list
    sees/transforms the request before one placed later, and sees the final
    ``Response`` after it on the way back out.

    Accepts a bare list of :class:`Middleware`. The caller's list is copied, so it is
    never mutated, but the middleware instances in it are shared: a ``MaxCalls``
    budget or ``Lock`` keeps its state across every invoker built from it.
    """

    def __init__(
        self,
        model: ModelSource,
        middleware: list[ModelMiddleware] | None = None,
        get_scope_manager: Callable[[], ScopeManager] = null_scope_manager,
    ):
        self._get_model = model if callable(model) else lambda: model
        self._middleware = MiddlewareChain(
            middleware or [], get_scope_manager=get_scope_manager
        )
        self.get_scope_manager = get_scope_manager
        self._model: ModelBase | None = None

    @classmethod
    def create_with_llm_observe(
        cls,
        model: ModelSource,
        middleware: list[ModelMiddleware] | None = None,
        get_scope_manager: Callable[[], ScopeManager] = null_scope_manager,
    ) -> ModelInvoker:
        """
        Creates a new :class:`ModelInvoker` with the given model and middleware, inserting the obersvation middleware as the last element run.
        """
        unwrapped_middleware = list(middleware) if middleware is not None else []
        return cls(
            model,
            [*unwrapped_middleware, _llm_observe],
            get_scope_manager=get_scope_manager,
        )

    async def invoke(
        self,
        messages: MessageHistory,
        *,
        schema: type[BaseModel] | None = None,
        tools: list[Tool] | None = None,
    ) -> Response:
        model = self._get_model()

        # invoke runs once per round trip, so announce once per session, not every call
        if claim_llm_registration(model.id):
            await emit(
                LLMCreationEvent(
                    llm_id=model.id,
                    model_name=model.model_name(),
                    model_provider=model.model_provider(),
                )
            )

        async def _core_llm_call(
            messages: MessageHistory,
            schema: type[BaseModel] | None,
            tools: list[Tool] | None,
        ) -> Response:
            # Streaming path: consume the model stream here, forwarding each chunk directly to
            # the rt.astream handle's per-call queue, and back
            # through the middleware chain.
            check_stream_open()
            stream_queue = _stream_queue_if_enabled(model, tools)
            if stream_queue is not None:
                if tools is not None and len(tools) > 0:
                    model_stream = model.astream_chat_with_tools(messages, tools=tools)
                elif schema is not None:
                    model_stream = model.astream_structured(messages, schema=schema)
                else:
                    model_stream = model.astream_chat(messages)

                # _drain_to_queue returns the complete Response (or raises LLMError if the
                # stream never produced one), mirroring the buffered branch below.
                async with aclosing(model_stream):
                    return await _drain_to_queue(model_stream, stream_queue, messages)

            if tools is not None and len(tools) > 0:
                return await asyncio.to_thread(
                    model.chat_with_tools, messages, tools=tools
                )
            elif schema is not None:
                return await asyncio.to_thread(
                    model.structured, messages, schema=schema
                )
            else:
                return await asyncio.to_thread(model.chat, messages)

        with self.get_scope_manager().enter_llm_call(model.id):
            return await self._middleware.run(_core_llm_call, messages, schema, tools)
