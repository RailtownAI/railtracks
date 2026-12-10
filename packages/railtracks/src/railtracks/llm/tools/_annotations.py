"""Internal validation of tool parameter annotations."""

from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel

from .parameters import ParameterType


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
