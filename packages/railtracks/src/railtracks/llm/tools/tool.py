"""
Tool class for representing function-based tools.

This module contains the Tool class which represents a callable tool with
parameters and descriptions.
"""

import inspect
import re
import warnings
from collections.abc import Iterable as ABCIterable
from typing import Any, Callable, Dict, Iterable, List, Type

from pydantic import BaseModel
from typing_extensions import Self

from .._exceptions import _ColoredError
from ._annotations import contains_enum
from .docstring_parser import (
    count_parameter_sections,
    extract_main_description,
    find_unparsed_rest_param_fields,
    parse_docstring_args,
)
from .parameter_handlers import (
    DefaultParameterHandler,
    LiteralParameterHandler,
    ParameterHandler,
    PydanticModelHandler,
    SequenceParameterHandler,
    UnionParameterHandler,
)
from .parameters import Parameter
from .schema_parser import inline_local_refs, parse_json_schema_to_parameter
from .typing_utils import resolve_type_hints

# OpenAI and Anthropic both require tool names to match ^[a-zA-Z0-9_-]{1,64}$.
_TOOL_NAME_INVALID_CHARS = re.compile(r"[^a-zA-Z0-9_-]")
_TOOL_NAME_MAX_LENGTH = 64


def to_tool_name(name: str) -> str:
    """
    Convert a display name into a name providers accept for a tool.

    Every character other than an ASCII letter, a digit, `_` or `-` becomes `_`, and the
    result is cut to 64 characters, so `"Weather Bot 2.0"` becomes `"Weather_Bot_2_0"`.

    Args:
        name: The name to convert, such as an agent's name or a function's name.

    Returns:
        The provider-safe tool name.
    """
    return _TOOL_NAME_INVALID_CHARS.sub("_", name)[:_TOOL_NAME_MAX_LENGTH]


def _validate_tool_params(parameters: Any, param_type: type) -> Any:
    """Validate the shape of ``parameters`` before a Tool is built from it.

    Lives in this module rather than in ``railtracks.validation`` so the ``llm``
    package never imports upward: errors it raises on Tool's behalf must be
    ToolCreationError, defined right here, not the outer package's NodeCreationError.

    Returns the (possibly materialized) parameters for the caller to store. A
    single-pass iterable (e.g. a generator) must be materialized here, before
    validation consumes it, or the caller is left with an exhausted iterator.
    """
    if parameters is None:
        return None

    if isinstance(parameters, dict):
        if not parameters:
            return parameters
        if parameters.get("type") != "object":
            raise ToolCreationError(
                message="A 'type' key set to 'object' must be provided in the JSON schema for Tool parameters.",
                notes=[
                    "If you are having issues with passing in a JSON schema, try providing a list of Parameter objects instead."
                ],
            )
        if "properties" not in parameters:
            raise ToolCreationError(
                message="A 'properties' key must be provided in the JSON schema for Tool parameters.",
                notes=[
                    "Add a 'properties' entry, even an empty one, describing the tool's parameters."
                ],
            )
        return parameters

    if isinstance(parameters, ABCIterable) and not isinstance(parameters, (str, bytes)):
        parameters = list(parameters)
        if not all(isinstance(x, param_type) for x in parameters):
            raise ToolCreationError(
                message="Parameters must be an iterable of Parameter objects, a dict, or None.",
                notes=[
                    "If the tool expects no parameters, use None or pass in an empty list instead."
                ],
            )
        return parameters

    raise ToolCreationError(
        message="Tool parameters must be an iterable of Parameter objects (e.g. a list, set, or tuple), a dict, or None.",
        notes=[
            "If the tool expects no parameters, use None.",
            "If you are having issues with passing in a JSON schema, try providing a list of Parameter objects instead.",
            "You can make a Tool object from a custom function. \nEg.-\ndef my_function():\n    ...\nsample_tool = rc.llm.Tool.from_function(my_function)",
        ],
    )


class Tool:
    """
    A quasi-immutable class designed to represent a single Tool object.
    You pass in key details (name, description, and required parameters).
    """

    def __init__(
        self,
        name: str,
        detail: str,
        parameters: Iterable[Parameter] | Dict[str, Any] | None = None,
    ):
        """
        Creates a new Tool instance.

        Args:
            name: The name of the tool.
            detail: A detailed description of the tool.
            parameters: Parameters attached to this tool; a set or list of Parameter objects, or a dict.
        """
        if isinstance(parameters, dict) and parameters:
            # A recursive model's schema has only a $ref and $defs at the root, so the
            # reference has to be resolved before the shape of the schema is checked.
            parameters = inline_local_refs(parameters)

        parameters = _validate_tool_params(parameters, Parameter)

        if (
            isinstance(parameters, dict) and len(parameters) > 0
        ):  # if parameters is a JSON-output_schema, convert into Parameter objects
            props = parameters["properties"]
            required_fields = list(parameters.get("required", []))
            if not props and required_fields:
                raise ToolCreationError(
                    f"Tool {name!r}: schema declares required fields "
                    f"{required_fields} but has no 'properties' block.",
                    notes=[
                        "Add a 'properties' entry describing each required field.",
                        "A schema with no parameters should omit 'required' entirely.",
                    ],
                )
            param_objs: List[Parameter] = []
            for param_name, prop in props.items():
                try:
                    param_objs.append(
                        parse_json_schema_to_parameter(
                            param_name, prop, param_name in required_fields
                        )
                    )
                except ValueError as e:
                    raise ToolCreationError(
                        f"Tool {name!r}: failed to parse schema for parameter "
                        f"'{param_name}': {e!r}",
                        notes=[
                            "Check that the parameter's 'type' is a valid JSON schema type."
                        ],
                    ) from e
            parameters = param_objs

        self._name = name
        self._detail = detail
        self._parameters = parameters

    @property
    def name(self) -> str:
        """Get the name of the tool."""
        return self._name

    @property
    def detail(self) -> str:
        """Returns the detailed description for this tool."""
        return self._detail

    @property
    def parameters(self) -> List[Parameter] | None:
        """Gets the parameters attached to this tool (if any)."""
        return self._parameters

    def __str__(self) -> str:
        """String representation of the tool."""
        if self._parameters:
            params_str = "{" + ", ".join(str(p) for p in self._parameters) + "}"
        return f"Tool(name={self._name}, detail={self._detail}, parameters={params_str if self._parameters else 'None'})"

    def encode(self):
        return {
            "name": self._name,
            "detail": self._detail,
            "parameters": self._parameters,
        }

    @classmethod
    def from_function(
        cls,
        func: Callable[..., Any],
        /,
        *,
        name: str | None = None,
        details: str | None = None,
        params: Type[BaseModel] | Dict[str, Any] | List[Parameter] | None = None,
    ) -> Self:
        """
        Creates a Tool from a Python callable.
        Uses the function's docstring and type annotations to extract details and parameter info.

        KEY NOTE: No checking is done to ensure that the inserted params match the function signature

        Args:
            func: The function to create a tool from.
            name: Optional name for the tool. If not provided, uses the function's name. Either
                is passed through `to_tool_name` so providers accept it.
            details: Optional detailed description for the tool. If not provided, extracts from the function's docstring.
            params: Optional parameters for the tool. If not provided, infers from the function's signature and docstring.

        Returns:
            A Tool instance representing the function.
        """
        # TODO: add set verification to ensure that the params match the function signature
        # Check if the function is a method in a class
        in_class = bool(func.__qualname__ and "." in func.__qualname__)

        # Parse the docstring to get parameter descriptions
        arg_descriptions = parse_docstring_args(func.__doc__ or "")

        try:
            # Get the function signature
            signature = inspect.signature(func)
        except ValueError:
            raise ToolCreationError(
                message="Cannot convert kwargs for builtin functions.",
                notes=[
                    "Please use a cutom made function.",
                    "Eg.- \ndef my_custom_function(a: int, b: str):\n    pass",
                ],
            )

        function_name = to_tool_name(name if name is not None else func.__name__)

        docstring = func.__doc__.strip() if func.__doc__ else ""

        if params is not None:
            parameters = params
        else:
            resolved_types = resolve_type_hints(func, signature)

            # Check for multiple parameter sections (warning)
            # Only need to do this if we need to.
            if count_parameter_sections(docstring) > 1:
                warnings.warn(
                    "Multiple parameter sections found in the docstring. Only one "
                    "is used, in priority order: Google, NumPy, reST."
                )
            unparsed_fields = find_unparsed_rest_param_fields(docstring)
            if unparsed_fields:
                warnings.warn(
                    f"Could not parse reST parameter fields {unparsed_fields!r} in the "
                    f"docstring of '{function_name}'; their descriptions are ignored."
                )
            # Create parameter handlers
            handlers: List[ParameterHandler] = [
                PydanticModelHandler(),
                SequenceParameterHandler(),
                UnionParameterHandler(),
                LiteralParameterHandler(),
                DefaultParameterHandler(),
            ]

            parameters: List[Parameter] = []

            for param in signature.parameters.values():
                # Skip 'self' parameter for class methods
                if in_class and (param.name == "self" or param.name == "cls"):
                    continue

                description = arg_descriptions.get(param.name, "")

                # Check if the parameter is required
                required = param.default == inspect.Parameter.empty

                annotation = (
                    resolved_types.get(param.name, param.annotation)
                    if isinstance(param.annotation, str)
                    else param.annotation
                )
                handler = next(h for h in handlers if h.can_handle(annotation))

                try:
                    param_obj = handler.create_parameter(
                        param.name, annotation, description, required
                    )
                except ValueError as e:
                    notes = []
                    if contains_enum(annotation):
                        notes.append("Describe enum values with Literal[...].")
                    raise ToolCreationError(
                        f"Tool {function_name!r}: invalid annotation for parameter "
                        f"{param.name!r}: {e!r}",
                        notes=notes,
                    ) from e

                parameters.append(param_obj)

        if details is not None:
            main_description = details
        else:
            main_description = extract_main_description(docstring)

        tool_info = Tool(
            name=function_name,
            detail=main_description,
            parameters=parameters,
        )
        return tool_info

    @classmethod
    def from_mcp(cls, tool) -> Self:
        """
        Creates a Tool from an MCP tool object.

        Args:
            tool: The MCP tool to create a Tool from.

        Returns:
            A Tool instance representing the MCP tool.
        """
        input_schema = getattr(tool, "inputSchema", None)
        if not isinstance(input_schema, dict) or input_schema.get("type") != "object":
            raise ToolCreationError(
                message="The inputSchema for an MCP Tool must be 'object'. ",
                notes=[
                    "If an MCP tool has a different output_schema, create a GitHub issue and support will be added."
                ],
            )

        input_schema = inline_local_refs(input_schema)
        properties = input_schema.get("properties", {})
        try:
            if not isinstance(properties, dict):
                raise TypeError("schema properties must be a dictionary")
            required_fields = set(input_schema.get("required", []))
        except (TypeError, ValueError) as e:
            raise ToolCreationError(
                f"Tool {tool.name!r}: invalid input schema: {e!r}"
            ) from e
        param_objs: list[Parameter] = []
        for name, prop in properties.items():
            required = name in required_fields
            try:
                param_objs.append(parse_json_schema_to_parameter(name, prop, required))
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                raise ToolCreationError(
                    f"Tool {tool.name!r}: failed to parse schema for parameter "
                    f"'{name}': {e!r}",
                    notes=[
                        "Check that the parameter's 'type' is a valid JSON schema type."
                    ],
                ) from e

        return cls(name=tool.name, detail=tool.description, parameters=param_objs)


class ToolCreationError(_ColoredError, Exception):
    """Exception raised when a tool cannot be created.

    A separate root from `ProviderError`: a malformed tool is a bug in the caller's
    code, not a runtime failure of a provider, and it ends the run.
    """

    def __init__(self, message, notes=None):
        super().__init__(message)
        self.notes = notes or []

    def __str__(self):
        base = super().__str__()
        if self.notes:
            notes_str = (
                "\n"
                + self._color("Tips to debug:\n", self.GREEN)
                + "\n".join(self._color(f"- {note}", self.GREEN) for note in self.notes)
            )
            return f"\n{self._color(base, self.RED)}{notes_str}"
        return self._color(base, self.RED)
