import asyncio
from collections.abc import Sequence
from copy import deepcopy
from typing import (
    Callable,
    Literal,
    Protocol,
    TypeVar,
    Union,
    cast,
)

from pydantic import BaseModel

from railtracks.built_nodes._types import ModelSource
from railtracks.built_nodes.llm.model_invoker import ModelInvoker
from railtracks.built_nodes.llm.response import StringResponse, StructuredResponse
from railtracks.exceptions.errors import (
    LLMAuthenticationError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    NodeInvocationError,
)
from railtracks.interaction._call import call
from railtracks.llm._exceptions import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from railtracks.llm.content import ToolCall
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import (
    AssistantMessage,
    Attachment,
    Message,
    SystemMessage,
    ToolMessage,
    UserMessage,
    UserPart,
    is_part_sequence,
)
from railtracks.llm.middleware import ModelMiddleware, ToolResultObserver
from railtracks.llm.models._litellm_wrapper import classify_provider_error
from railtracks.llm.response import INCOMPLETE_FINISH_REASONS, Response
from railtracks.llm.tools.parameters._base import Parameter
from railtracks.llm.tools.tool import Tool, ToolCreationError
from railtracks.nodes.nodes import Node
from railtracks.utils.logging.create import get_rt_logger
from railtracks.validation.node_invocation.validation import check_message_history

_TStructured = TypeVar("_TStructured", bound=BaseModel)
logger = get_rt_logger(__name__)

UserInput = Union[
    str, MessageHistory, UserMessage, Sequence[Union[Message, str, Attachment]]
]
"""What an agent accepts: text, a message, a history, a list of messages, or a list of
text and attachments. A list may not mix messages with text or attachments."""


class StringLLMInvoke(Protocol):
    async def __call__(
        self: Node,
        user_input: UserInput,
    ) -> StringResponse: ...


# Ordered most-specific first.
_PROVIDER_TO_NODE_ERROR: tuple[tuple[type[ProviderError], type[LLMError]], ...] = (
    (ProviderTimeoutError, LLMTimeoutError),
    (ProviderRateLimitError, LLMRateLimitError),
    (ProviderAuthenticationError, LLMAuthenticationError),
)


def _node_error_for(exc: BaseException) -> type[LLMError]:
    """The `LLMError` subclass matching a failed model call, else `LLMError`.

    Accepts a raw provider exception as well as a `ProviderError`, so paths that reach
    the boundary without passing through `_call_provider` -- a failure part way through
    a stream, most of all -- still classify.

    `classify_provider_error` looks through a `RetryError`, so an exhausted retry of
    timeouts surfaces as `LLMTimeoutError` whether or not retries were configured.
    """
    provider_type = classify_provider_error(exc) or type(exc)
    for candidate, node_type in _PROVIDER_TO_NODE_ERROR:
        if issubclass(provider_type, candidate):
            return node_type
    return LLMError


class StructuredLLMInvoke(Protocol[_TStructured]):
    async def __call__(
        self: Node,
        user_input: UserInput,
    ) -> StructuredResponse[_TStructured]: ...


class LLMCallProtocol(Protocol):
    async def __call__(
        self,
        messages: MessageHistory,
        *,
        schema: type[BaseModel] | None = None,
        tools: list[Tool] | None = None,
    ) -> Response: ...


def llm_invoke_factory(
    model_source: ModelSource,
    system_message: SystemMessage | None,
    *,
    tool_nodes: list[type[Node]] | None = None,
    schema: type[_TStructured] | None = None,
):
    tools = [x.tool_info() for x in tool_nodes] if tool_nodes else None

    async def llm_invoke(
        self: Node,
        user_input: UserInput,
    ):
        model_invoker = ModelInvoker.create_with_llm_observe(
            model_source,
            self._user_model_middleware,
            get_scope_manager=lambda: self._scope_manager,
        )
        conversation = create_message_history(user_input)
        wire = _wire_history(system_message, conversation)
        check_message_history(wire)

        while True:
            try:
                returned_mess = await model_invoker.invoke(
                    wire, schema=schema, tools=tools
                )
            # The single translation point between the `llm` package's errors and the
            # node-terminating ones users catch. `ProviderError` and `ToolCreationError`
            # are disjoint roots, so these clauses cannot shadow each other.
            except NodeInvocationError:
                # Already classified; wrapping again would drop `message_history`.
                raise
            except ToolCreationError as e:
                # `e.args[0]`, not `str(e)`: the latter is already rendered with colour
                # and its own "Tips to debug" block, which the new error would render a
                # second time around a prematurely reset colour code.
                raise NodeInvocationError(
                    message=e.args[0] if e.args else str(e),
                    notes=e.notes,
                    fatal=True,
                ) from e
            except ProviderError as e:
                # Carry `reason` across rather than repr()-ing, which would nest ANSI
                # escapes inside the new message.
                raise _node_error_for(e)(
                    reason=getattr(e, "reason", None) or str(e),
                    message_history=getattr(e, "message_history", None) or wire,
                    notes=getattr(e, "notes", None),
                ) from e
            except Exception as e:
                # Classified too: a provider exception can reach here without passing
                # through `_call_provider`, so a mid-stream timeout stays catchable as
                # `LLMTimeoutError` rather than flattening to a bare `LLMError`.
                raise _node_error_for(e)(
                    reason=f"Exception during model invoke: {repr(e)}",
                    message_history=wire,
                ) from e

            path = process_message(returned_mess, schema, message_history=wire)

            # Rebuild a fresh assistant message rather than appending the response's own,
            # so history stays isolated from the Response that `post_llm` middleware may
            # still mutate; `copy_metadata_from` carries the reasoning/provider metadata
            # the rebuild would otherwise drop. `run_tools` isolates the same way.
            if path == "Content":
                conversation.append(
                    AssistantMessage(returned_mess.message.content).copy_metadata_from(
                        returned_mess.message
                    )
                )
                return prepare_string_response(
                    conversation, finish_reason=returned_mess.finish_reason
                )
            elif path == "Structured":
                conversation.append(
                    AssistantMessage(returned_mess.message.content).copy_metadata_from(
                        returned_mess.message
                    )
                )
                assert schema is not None
                return prepare_structured_response(
                    conversation, schema, finish_reason=returned_mess.finish_reason
                )
            elif path == "Tool":
                await run_tools(
                    returned_mess,
                    conversation,
                    tool_nodes or [],
                    model_middleware=self._user_model_middleware,
                )
                wire = _wire_history(system_message, conversation)
                continue

    return llm_invoke


async def run_tools(
    response: Response,
    message_history: MessageHistory,
    tool_nodes: list[type[Node]],
    *,
    model_middleware: list[ModelMiddleware] | None = None,
):
    assert len(tool_nodes) > 0, "No tool nodes provided to run_tools"
    # `deepcopy` so history never shares mutable argument dicts with the Response that
    # `post_llm` middleware may still mutate; `copy_metadata_from` carries the
    # reasoning/provider metadata the rebuild would otherwise drop -- signed thinking
    # blocks (which Anthropic requires echoed back) included.
    hist_msg = AssistantMessage(deepcopy(response.message.content)).copy_metadata_from(
        response.message
    )

    message_history.append(hist_msg)

    tool_messages = (
        await invoke_tools(
            hist_msg.tool_calls, tool_nodes, model_middleware=model_middleware
        )
        if model_middleware
        else await invoke_tools(hist_msg.tool_calls, tool_nodes)
    )

    message_history.extend(tool_messages)


async def invoke_tools(
    tool_calls: list[ToolCall],
    tool_nodes: list[type[Node]],
    *,
    model_middleware: list[ModelMiddleware] | None = None,
):
    executions = await asyncio.gather(
        *(
            invoke_tool_and_observe(tool_call, tool_nodes, model_middleware)
            for tool_call in tool_calls
        ),
        return_exceptions=True,
    )
    stringified_results = [
        execution[1]
        if isinstance(execution, tuple)
        else f"There was an error during tool execution: {repr(execution)}"
        for execution in executions
    ]

    tool_messages: list[ToolMessage] = []

    for tool_call, result in zip(tool_calls, stringified_results):
        tool_messages.append(
            ToolMessage(
                result,
                tool_call_id=tool_call.identifier,
                name=tool_call.name,
            )
        )

    return tool_messages


async def invoke_tool_and_observe(
    tool_call: ToolCall,
    tool_nodes: list[type[Node]],
    model_middleware: list[ModelMiddleware] | None,
) -> tuple[dict[str, object], str]:
    """Notify result observers as each parallel tool finishes.

    ``asyncio.gather`` preserves input order in its results, so messages remain
    in the model's call order even when observers run in completion order.
    """
    observers = [
        middleware
        for middleware in model_middleware or []
        if isinstance(middleware, ToolResultObserver)
    ]
    try:
        prepared, result = await invoke_tool_with_arguments(tool_call, tool_nodes)
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 - keep tool failures in their result message
        prepared, result = {}, error

    result_text = (
        str(result)
        if not isinstance(result, Exception)
        else f"There was an error during tool execution: {repr(result)}"
    )
    for observer in observers:
        try:
            await observer.after_tool_call(tool_call, prepared, result_text)
        except Exception as error:  # noqa: BLE001 - labels must not fail tool execution
            logger.warning("Tool result observer failed: %r", error)
    return prepared, result_text


async def invoke_tool(tool_call: ToolCall, tool_nodes: list[type[Node]]):
    ToolNode = get_node_from_name(tool_call.name, tool_nodes)  # noqa: N806

    prepared_args = ToolNode.prepare_args(**tool_call.arguments)

    return await call(ToolNode, **prepared_args)


async def invoke_tool_with_arguments(
    tool_call: ToolCall, tool_nodes: list[type[Node]]
) -> tuple[dict[str, object], object]:
    """Run a tool and retain the arguments it prepared for optional observers."""
    ToolNode = get_node_from_name(tool_call.name, tool_nodes)  # noqa: N806
    arguments = ToolNode.prepare_args(**tool_call.arguments)
    try:
        result = await call(ToolNode, **arguments)
    except Exception as error:
        return arguments, error
    return arguments, result


def get_node_from_name(tool_name: str, tool_nodes: list[type[Node]]) -> type[Node]:
    candidate_list = [x for x in tool_nodes if x.tool_info().name == tool_name]

    if len(candidate_list) == 0:
        raise RuntimeError(
            f"LLM called tool '{tool_name}' which was not found in the provided tool nodes {[x.tool_info().name for x in tool_nodes]}",
        )
    assert len(candidate_list) == 1, (
        f"Multiple tool nodes found with name '{tool_name}'. This should not happen, please ensure all tool nodes have unique names. Offending nodes: {candidate_list}"
    )

    return candidate_list[0]


def llm_prepare_called_as_tool_factory(
    params: list[Parameter],
) -> Callable[..., MessageHistory]:
    """
    Build the function that turns a tool call's arguments into an agent's input.

    Args:
        params: The parameters the agent declares as a tool.

    Returns:
        A function taking the tool call's arguments as keyword arguments.
    """

    def prepare_called_as_tool(**kwargs: object) -> MessageHistory:
        """
        Format a tool call's arguments into a single instruction message.

        Optional parameters the caller left out are skipped, and arguments that match no
        parameter are ignored.

        Args:
            **kwargs: The tool call's arguments, by parameter name.

        Returns:
            A message history holding one UserMessage with the formatted arguments.

        Raises:
            TypeError: If a required parameter is missing from the arguments.
        """
        missing = [p.name for p in params if p.required and p.name not in kwargs]
        if missing:
            raise TypeError(f"Missing required tool argument(s): {missing}")

        provided = [p for p in params if p.name in kwargs]
        if not provided:
            return MessageHistory(
                [
                    UserMessage(
                        "You are being called as a tool without any parameters.\n\n"
                        "Please execute your function."
                    )
                ]
            )

        instruction_parts = [
            "You are being called as a tool with the following parameters:",
            "",
        ]

        for param in provided:
            value = kwargs[param.name]
            # Format the parameter appropriately based on its type
            if param.param_type == "array" and isinstance(value, list):
                formatted_value = ", ".join(str(v) for v in value)
                instruction_parts.append(f"• {param.name}: {formatted_value}")
            elif param.param_type == "object" and isinstance(value, dict):
                # For objects, show key-value pairs
                formatted_value = "; ".join(f"{k}={v}" for k, v in value.items())
                instruction_parts.append(f"• {param.name}: {formatted_value}")
            else:
                instruction_parts.append(f"• {param.name}: {value}")

        instruction_parts.extend(
            ["", "Please execute your function based on these parameters."]
        )

        # Create a single UserMessage with the complete instruction
        return MessageHistory([UserMessage("\n".join(instruction_parts))])

    return prepare_called_as_tool


def process_message(
    response: Response,
    schema: type[_TStructured] | None,
    *,
    message_history: MessageHistory,
) -> Literal["Tool", "Content", "Structured"]:
    """Classify a model response as a tool-call turn, plain text, or structured output.

    Args:
        response: The response returned by the model.
        schema: The expected structured-output model, or `None` for plain text.
        message_history: The history sent to the model, attached to any `LLMError`.

    Raises:
        LLMError: If the response is none of the three, e.g. it has no content.
    """
    tool_calls = response.message.tool_calls
    content = response.message.content

    if len(tool_calls) > 0:
        return "Tool"
    elif content and isinstance(content, list):
        return "Content"
    elif schema is not None and isinstance(content, schema):
        return "Structured"
    elif not content:
        cause = INCOMPLETE_FINISH_REASONS.get(response.finish_reason or "")
        if cause is not None:
            reason = (
                f"The model returned no text content: the reply {cause} "
                f"(finish_reason={response.finish_reason!r})."
            )
        else:
            reason = (
                "The model returned no text content. This can happen when the model "
                "answers with only audio or images, which are not supported."
            )
    else:
        expected = "text" if schema is None else f"text or {schema.__name__}"
        reason = (
            f"The model returned {type(content).__name__} content; expected {expected}."
        )
    raise LLMError(reason=reason, message_history=message_history)


def _wire_history(
    system_message: SystemMessage | None, conversation: MessageHistory
) -> MessageHistory:
    """Build the history to send to the model: the agent's system message, then the conversation.

    The agent's system message is configuration rather than conversation, so it lives only here
    and never in the conversation the caller gets back. It is copied on every build because the
    node-level message is shared across invocations while prompt injection fills templates in
    place.

    Args:
        system_message: The agent node's configured system message, if it has one.
        conversation: The messages exchanged so far, owned by the caller.

    Returns:
        A new history; neither argument is modified.
    """
    if system_message is None:
        return MessageHistory(conversation)

    return MessageHistory([deepcopy(system_message), *conversation])


def create_message_history(
    user_input: UserInput,
) -> MessageHistory:
    """Turn an agent's input into the message history to send.

    Args:
        user_input: A history, a message, text, a list of messages, or a list of text
            and attachments, which becomes one `UserMessage`.

    Returns:
        A copy of the input as a `MessageHistory`.

    Raises:
        ValueError: If `user_input` is none of these, or a list mixes messages with
            text or attachments.
    """
    message_history: MessageHistory
    if isinstance(user_input, MessageHistory):
        message_history = user_input
    elif isinstance(user_input, UserMessage):
        message_history = MessageHistory([user_input])
    elif isinstance(user_input, str):
        message_history = MessageHistory([UserMessage(user_input)])
    elif is_part_sequence(user_input):
        items: list[object] = list(user_input)
        if all(isinstance(msg, Message) for msg in items):
            message_history = MessageHistory(cast(list[Message], items))
        elif all(isinstance(part, (str, Attachment)) for part in items):
            message_history = MessageHistory([UserMessage(cast(list[UserPart], items))])
        else:
            raise ValueError(
                "A list input must hold only Messages, or only text and Attachments."
            )
    else:
        raise ValueError(
            "Invalid input type for user_input. Must be MessageHistory, UserMessage, str, "
            "a list of Messages, or a list of text and Attachments."
        )

    return deepcopy(message_history)


def prepare_structured_response(
    message_history: MessageHistory,
    schema: type[_TStructured],
    *,
    finish_reason: str | None = None,
) -> StructuredResponse[_TStructured]:
    last_message = message_history[-1]

    content = last_message.content

    assert isinstance(content, schema), (
        "Content of the last message must be a dict to be converted into a structured response"
    )

    return StructuredResponse(
        content=content, message_history=message_history, finish_reason=finish_reason
    )


def prepare_string_response(
    message_history: MessageHistory,
    *,
    finish_reason: str | None = None,
) -> StringResponse:
    last_message = message_history[-1]

    content = last_message.content

    assert isinstance(content, list), (
        "Content of the last message must be text and attachments to be returned as is"
    )

    # A final reply carries no tool calls: the tool loop only ends on a turn without them.
    return StringResponse(
        content=cast(list[UserPart], content),
        message_history=message_history,
        finish_reason=finish_reason,
    )
