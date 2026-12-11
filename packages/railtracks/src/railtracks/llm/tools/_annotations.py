"""Internal validation of tool parameter annotations."""

from enum import Enum
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel

from .parameters import ObjectParameter, ParameterType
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


def validate_nested_types(annotation: Any) -> None:
    """Reject unsupported concrete types within a tool annotation."""
    if annotation is Any or annotation is type(None):
        return
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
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
