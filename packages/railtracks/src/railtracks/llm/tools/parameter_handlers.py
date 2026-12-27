import inspect
import types
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, List, Literal, Optional, Set, Tuple, Union, get_origin

from pydantic import BaseModel

from ._annotations import enum_parameter, model_parameter, validate_nested_types
from .docstring_parser import param_from_python_type
from .parameters import (
    ArrayParameter,
    ObjectParameter,
    Parameter,
    ParameterType,
    UnionParameter,
)
from .schema_parser import parse_model_properties


class ParameterHandler(ABC):
    """Base abstract class for parameter handlers."""

    @abstractmethod
    def can_handle(self, param_annotation: Any) -> bool:
        pass

    @abstractmethod
    def create_parameter(
        self,
        param_name: str,
        param_annotation: Any,
        description: Optional[str],
        required: bool,
    ) -> Parameter:
        pass


class UnionParameterHandler(ParameterHandler):
    """Handler for Union parameters. Since Optional[x] = Union[x, None]."""

    def can_handle(self, param_annotation: Any) -> bool:
        # Check for typing.Union or Python 3.10+ union (e.g. str | int)
        if (
            hasattr(param_annotation, "__origin__")
            and param_annotation.__origin__ is Union
        ):
            return True
        if isinstance(param_annotation, types.UnionType):
            return True
        return False

    def create_parameter(
        self,
        param_name: str,
        param_annotation: Any,
        description: Optional[str],
        required: bool,
    ) -> Parameter:
        union_args = getattr(param_annotation, "__args__", [])
        options = []
        is_optional = False
        for t in union_args:
            if t is type(None):
                is_optional = True
            else:
                # Recursively parse each option as a Parameter instance
                option_param = param_from_python_type(t)
                options.append(option_param)

        # If no options parsed (e.g. all None?), fallback to DefaultParameter 'none'
        if not options:
            options.append(
                Parameter(
                    name=param_name,
                    param_type="none",
                    description=description,
                    required=required,
                )
            )

        return UnionParameter(
            name=param_name,
            options=options,
            description=description,
            required=required and not is_optional,
        )


class LiteralParameterHandler(ParameterHandler):
    """Handler for Literal parameters."""

    def can_handle(self, param_annotation: Any) -> bool:
        if get_origin(param_annotation) is not Literal:
            return False

        args = getattr(param_annotation, "__args__", [])
        return all(isinstance(x, (str, int, float, bool)) or x is None for x in args)

    def create_parameter(
        self,
        param_name: str,
        param_annotation: Any,
        description: Optional[str],
        required: bool,
    ) -> Parameter:
        args = getattr(param_annotation, "__args__", [])

        # Determine the base type of the literal arguments
        types_set: Set[str] = set()
        for x in args:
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
            name=param_name,
            param_type=param_type,
            description=description,
            required=required,
            enum=list(args) if args else None,
        )


class PydanticModelHandler(ParameterHandler):
    """Handler for Pydantic model parameters."""

    def can_handle(self, param_annotation: Any) -> bool:
        return inspect.isclass(param_annotation) and issubclass(
            param_annotation, BaseModel
        )

    def create_parameter(
        self,
        param_name: str,
        param_annotation: Any,
        description: Optional[str],
        required: bool,
    ) -> Parameter:
        return model_parameter(param_annotation, param_name, description, required)


class SequenceParameterHandler(ParameterHandler):
    """Handler for sequence parameters (lists and tuples)."""

    def can_handle(self, param_annotation: Any) -> bool:
        if hasattr(param_annotation, "__origin__"):
            return param_annotation.__origin__ in (list, tuple)
        return param_annotation in (list, tuple, List, tuple)

    def create_parameter(
        self,
        param_name: str,
        param_annotation: Any,
        description: Optional[str],
        required: bool,
    ) -> Parameter:
        is_tuple = False
        if hasattr(param_annotation, "__origin__"):
            is_tuple = param_annotation.__origin__ is tuple
        else:
            is_tuple = param_annotation in (tuple, Tuple)

        sequence_args = getattr(param_annotation, "__args__", [])

        if is_tuple:
            if len(sequence_args) == 2 and sequence_args[1] is Ellipsis:
                # Tuple[X, ...] is a homogeneous array of any length, same as List[X]
                is_tuple, sequence_args = False, sequence_args[:1]
            elif not sequence_args or sequence_args == ((),):
                # bare `tuple` or `Tuple[()]`: no element types, same as bare `list`
                is_tuple, sequence_args = False, ()

        if is_tuple:
            return self._fixed_tuple_parameter(
                param_name, sequence_args, description, required
            )
        else:
            # For lists, single element type
            if sequence_args:
                element_type = sequence_args[0]

                # If element type is a Pydantic model:
                if inspect.isclass(element_type) and issubclass(
                    element_type, BaseModel
                ):
                    schema = element_type.model_json_schema()
                    inner_params = parse_model_properties(schema)

                    return ArrayParameter(
                        name=param_name,
                        items=ObjectParameter(
                            name=f"{param_name}_item",
                            properties=inner_params,
                            description=f"Item of type {element_type.__name__}",
                            required=True,
                        ),
                        description=description,
                        required=required,
                        max_items=None,
                        additional_properties=False,
                    )
                else:
                    # Nested sequences recurse; primitives and other types map directly
                    if self._has_element_types(element_type):
                        item_param = self.create_parameter(
                            f"{param_name}_item", element_type, description, True
                        )
                    else:
                        item_param = param_from_python_type(
                            element_type, f"{param_name}_item", description, True
                        )
                    return ArrayParameter(
                        name=param_name,
                        items=item_param,
                        description=description,
                        required=required,
                        max_items=None,
                        additional_properties=False,
                    )
            else:
                # No specified element type, generic array
                return ArrayParameter(
                    name=param_name,
                    items=Parameter(
                        name=param_name + "_item",
                        param_type=ParameterType.STRING.value,
                        description=description,
                        required=True,
                    ),
                    description=description,
                    required=required,
                    max_items=None,
                    additional_properties=False,
                )

    def _has_element_types(self, annotation: Any) -> bool:
        # a bare `list`/`tuple` element stays a plain array rather than recursing
        # into the untyped fallback, which would pin its items to strings
        return self.can_handle(annotation) and bool(getattr(annotation, "__args__", ()))

    def _fixed_tuple_parameter(
        self,
        param_name: str,
        element_types: Tuple[Any, ...],
        description: Optional[str],
        required: bool,
    ) -> Parameter:
        """Array schema for a fixed-length tuple: length is pinned, and where the
        member types differ each position is constrained through ``prefixItems``."""
        elements = [
            self._tuple_element_parameter(t, f"{param_name}_item_{idx}")
            for idx, t in enumerate(element_types)
        ]
        distinct: List[Parameter] = []
        for element in elements:
            if all(
                element.to_json_schema() != seen.to_json_schema() for seen in distinct
            ):
                distinct.append(element)

        if len(distinct) == 1:
            items, prefix_items = distinct[0], None
        else:
            items = UnionParameter(name=f"{param_name}_item", options=distinct)
            prefix_items = elements

        return ArrayParameter(
            name=param_name,
            items=items,
            description=description,
            required=required,
            min_items=len(elements),
            max_items=len(elements),
            prefix_items=prefix_items,
            additional_properties=False,
        )

    def _tuple_element_parameter(self, element_type: Any, name: str) -> Parameter:
        """Parameter for one tuple position; nested sequences and models recurse."""
        if self._has_element_types(element_type):
            return self.create_parameter(name, element_type, None, True)
        if PydanticModelHandler().can_handle(element_type):
            return PydanticModelHandler().create_parameter(
                name, element_type, None, True
            )
        return param_from_python_type(element_type, name, None, True)


class DefaultParameterHandler(ParameterHandler):
    """Default handler for primitive types and unknown types."""

    def can_handle(self, param_annotation: Any) -> bool:
        return True  # fallback always true

    def create_parameter(
        self,
        param_name: str,
        param_annotation: Any,
        description: Optional[str],
        required: bool,
    ) -> Parameter:
        if isinstance(param_annotation, Parameter):
            return param_annotation  # pass-through if already a Parameter

        if isinstance(param_annotation, type) and issubclass(param_annotation, Enum):
            return enum_parameter(param_annotation, param_name, description, required)

        if param_annotation is not inspect.Parameter.empty:
            validate_nested_types(param_annotation)
        if (
            param_annotation is Any
            or param_annotation is inspect.Parameter.empty
            or not isinstance(param_annotation, type)
        ):
            param_type = ParameterType.OBJECT
        else:
            param_type = ParameterType.from_python_type(param_annotation, strict=True)
        return Parameter(
            name=param_name,
            param_type=param_type,
            description=description,
            required=required,
        )
