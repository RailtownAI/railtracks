"""How an agent presents itself, and reads its input, when another agent calls it as a tool."""

import functools
from typing import Callable

from railtracks.exceptions.errors import NodeCreationError
from railtracks.exceptions.messages.exception_messages import (
    ExceptionMessageKey,
    get_message,
    get_notes,
)
from railtracks.llm import MessageHistory, Parameter, SystemMessage, Tool
from railtracks.llm.tools.tool import to_tool_name
from railtracks.validation.node_creation.validation import (
    _check_duplicate_param_names,
    _check_manifest_description,
    _check_tool_params_and_details,
)

from .llm_helpers import llm_prepare_called_as_tool_factory

REQUEST_PARAMETER_NAME = "request"
REQUEST_PARAMETER_DESCRIPTION = (
    "The task for this agent, in plain language. Include every detail it needs, "
    "because it cannot see your conversation."
)
DEFAULT_DESCRIPTION_TEMPLATE = (
    'Hands a task to the sub-agent "{agent_name}" and returns its final reply. '
    "The sub-agent follows these instructions:\n{instructions}"
)

AgentToolArguments = dict[str, str | MessageHistory]


def agent_tool_info(
    agent_name: str,
    system_message: SystemMessage | None,
    tool_details: str | None,
    tool_params: list[Parameter] | None,
) -> Callable[[str], Tool]:
    """
    Build an agent's `tool_info`, which is what a calling agent sees of it.

    A manifest's description and parameters are used as given. Without a manifest, the
    description is built from the agent's name and system message. When there are no
    parameters, the tool takes a single required string, `request`.

    Args:
        agent_name: The name of the agent, used in errors raised here.
        system_message: The agent's configured system message, if it has one.
        tool_details: The manifest's description, or None when the agent has no manifest.
        tool_params: The manifest's parameters, if any.

    Returns:
        A callable taking the name the agent goes by and returning its tool, so a
        renamed agent (see `Node._with_name`) is named and described under its new
        name. When the agent has neither a manifest nor a system message, the callable
        raises NodeCreationError instead, so the agent only fails once it is used as a
        tool.

    Raises:
        NodeCreationError: If the manifest's description is blank, or its parameters are
            invalid.
    """
    _check_tool_params_and_details(tool_params, tool_details)

    instructions = system_message.text if system_message is not None else ""
    if tool_details is not None:
        _check_manifest_description(tool_details, agent_name)
    elif not instructions.strip():
        return _raise_missing_description

    _check_duplicate_param_names(tool_params or [])
    parameters = tool_params or [request_parameter()]

    @functools.cache
    def tool_for(name: str) -> Tool:
        detail = (
            tool_details
            if tool_details is not None
            else _default_description(name, instructions)
        )
        return Tool(name=to_tool_name(name), detail=detail, parameters=parameters)

    return tool_for


def agent_tool_arguments(
    tool_params: list[Parameter] | None,
) -> Callable[..., AgentToolArguments]:
    """
    Build an agent's `prepare_args`, which turns a tool call into the agent's input.

    Args:
        tool_params: The manifest's parameters, if any.

    Returns:
        A callable taking the tool call's arguments. With no manifest parameters, it passes
        `request` through as the agent's user input. Otherwise it formats the arguments into
        a single instruction message.
    """
    if not tool_params:
        return _prepare_request

    prepare_history = llm_prepare_called_as_tool_factory(tool_params)
    return lambda **kwargs: {"user_input": prepare_history(**kwargs)}


def request_parameter() -> Parameter:
    """
    Build the parameter an agent takes as a tool when its manifest declares none.

    Returns:
        A new required string parameter named `request`.
    """
    return Parameter(
        name=REQUEST_PARAMETER_NAME,
        description=REQUEST_PARAMETER_DESCRIPTION,
        param_type="string",
    )


def _prepare_request(**kwargs: object) -> AgentToolArguments:
    """
    Pass a tool call's `request` argument to the agent as its user input.

    Args:
        **kwargs: The arguments of the tool call.

    Returns:
        The agent's invocation arguments.

    Raises:
        TypeError: If the tool call has no `request` argument.
    """
    if REQUEST_PARAMETER_NAME not in kwargs:
        raise TypeError(f"Missing required tool argument: '{REQUEST_PARAMETER_NAME}'.")
    return {"user_input": str(kwargs[REQUEST_PARAMETER_NAME])}


def _default_description(agent_name: str, instructions: str) -> str:
    """
    Describe an agent to a calling agent using its system message.

    Args:
        agent_name: The name of the agent.
        instructions: The text of the agent's system message.

    Returns:
        The description.
    """
    return DEFAULT_DESCRIPTION_TEMPLATE.format(
        agent_name=agent_name, instructions=instructions
    )


def _raise_missing_description(agent_name: str) -> Tool:
    """
    Fail the `tool_info` of an agent that has nothing to describe it with.

    Args:
        agent_name: The name of the agent.

    Raises:
        NodeCreationError: Always, explaining how to make the agent usable as a tool.
    """
    raise NodeCreationError(
        get_message(ExceptionMessageKey.AGENT_TOOL_DESCRIPTION_MISSING_MSG).format(
            agent_name=agent_name
        ),
        notes=get_notes(ExceptionMessageKey.AGENT_TOOL_DESCRIPTION_MISSING_NOTES),
    )
