"""Internal validation of tool parameter annotations."""

from enum import Enum
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel

from .parameters import ObjectParameter, Parameter, ParameterType
from .schema_parser import parse_model_properties


def contains_enum(annotation: Any) -> bool:
    """Identify enum classes within an annotation."""
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return True
    if get_origin(annotation) is Literal:
        return False
    return any(contains_enum(arg) for arg in get_args(annotation))


def model_parameter(
    model: type[BaseModel], name: str, description: str | None, required: bool
) -> ObjectParameter:
    """Build an object parameter from a Pydantic model."""
    schema = model.model_json_schema()
    return ObjectParameter(
        name=name,
        properties=parse_model_properties(schema),
        description=description,
        required=required,
        additional_properties=schema.get("additionalProperties", False),
        default=schema.get("default"),
    )


def enum_parameter(
    enum_type: type[Enum], name: str, description: str | None, required: bool
) -> Parameter:
    """Describe an enum using its JSON-compatible member values."""
    values = [member.value for member in enum_type]
    if not values:
        raise ValueError(f"Enum {enum_type!r} has no values")
    types = list(
        dict.fromkeys(
            ParameterType.from_python_type(type(v), strict=True).value for v in values
        )
    )
    if any(t in ("array", "object") for t in types):
        raise ValueError(f"Enum {enum_type!r} has non-scalar values")
    return Parameter(
        name=name,
        param_type=types[0] if len(types) == 1 else types,
        description=description,
        required=required,
        enum=values,
    )


def literal_parameter(
    annotation: Any, name: str, description: str | None, required: bool
) -> Parameter:
    """Build an enum-style parameter from a ``Literal[...]`` annotation."""
    args = get_args(annotation)
    choices = []
    types_set: set[str] = set()
    for x in args:
        if isinstance(x, Enum):
            x = x.value
        choices.append(x)
        if isinstance(x, bool):
            types_set.add("boolean")
        elif isinstance(x, int):
            types_set.add("integer")
        elif isinstance(x, float):
            types_set.add("number")
        elif x is None:
            types_set.add("null")
        elif isinstance(x, str):
            types_set.add("string")

    if not types_set:
        param_type = "string"
    elif len(types_set) == 1:
        param_type = types_set.pop()
    else:
        param_type = sorted(types_set)

    return Parameter(
        name=name,
        param_type=param_type,
        description=description,
        required=required,
        enum=choices if choices else None,
    )


def validate_nested_types(annotation: Any) -> None:
    """Reject unsupported concrete types within a tool annotation."""
    if annotation is Any or annotation is type(None):
        return
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        enum_parameter(annotation, "", None, True)
        return
    origin = get_origin(annotation)
    if origin is Literal:
        return
    if origin is not None:
        for arg in get_args(annotation):
            if arg is not Ellipsis:
                validate_nested_types(arg)
    elif isinstance(annotation, type):
        ParameterType.from_python_type(annotation, strict=True)
