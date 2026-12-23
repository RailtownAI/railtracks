import inspect
import types
from enum import Enum
from typing import Any, Callable, Dict, List, Tuple, Type, Union, get_args, get_origin

from pydantic import BaseModel

from .tools._annotations import contains_enum
from .tools.typing_utils import resolve_type_hints


class TypeMapper:
    """
    A simple type that will provide functionality to convert a dictionary representation of kwargs into the appropriate
    types based on the function signature

    Use the method `convert_kwargs_to_appropriate_types` to convert the kwargs dictionary.
    """

    def __init__(self, function: Callable):
        try:
            self.sig = inspect.signature(function)
        except ValueError:
            raise RuntimeError(
                "Cannot convert kwargs for builtin functions. "
                "Please use a custom function."
            )
        self._resolved_types = resolve_type_hints(
            function, self.sig, warn_on_error=False
        )

    def convert_kwargs_to_appropriate_types(self, **kwargs) -> Dict[str, Any]:
        """Convert kwargs to appropriate types based on function signature.

        Named parameters are converted using their type annotation. If the
        signature also accepts ``**kwargs`` (VAR_KEYWORD), any extra kwargs that
        don't match a named parameter are forwarded unconverted -- there is no
        annotation to coerce against, and dropping them would silently lose
        arguments (e.g. MCP-derived tool nodes, whose real parameter names come
        from a dynamic schema rather than the wrapper function's signature).
        """
        converted_kwargs = {}
        sig = self.sig

        named_params = {
            name: param
            for name, param in sig.parameters.items()
            if param.kind
            not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        }
        accepts_var_keyword = any(
            param.kind is inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )

        # Process all named parameters from the function signature
        for param_name, param in named_params.items():
            # If the parameter is in kwargs, convert it
            if param_name in kwargs:
                annotation = param.annotation
                resolved = self._resolved_types.get(param_name)
                if isinstance(annotation, str) and contains_enum(resolved):
                    annotation = resolved
                converted_kwargs[param_name] = self._convert_value(
                    kwargs[param_name], annotation, param_name
                )

        # Forward anything else unconverted when the function accepts **kwargs
        if accepts_var_keyword:
            for key, value in kwargs.items():
                if key not in named_params:
                    converted_kwargs[key] = value

        return converted_kwargs

    @classmethod
    def _convert_value(
        cls, value: Any, target_type: Any, param_name: str = "unknown"
    ) -> Any:
        """
        Convert a value to the target type based on type annotation.

        Args:
            value: The value to convert
            target_type: The target type annotation
            param_name: The name of the parameter (for error reporting)

        Returns:
            The converted value
        """
        # If the value is None or the target_type is one of Any or inspect._empty, return as is since there is nothing to convert to
        if value is None or target_type is Any or target_type is inspect._empty:
            return value

        # Handle Pydantic models
        if inspect.isclass(target_type) and issubclass(target_type, BaseModel):
            return cls._convert_to_pydantic_model(value, target_type)

        # Get the origin type (for generics like List, Dict, etc.)
        origin = get_origin(target_type)
        args = get_args(target_type)

        if origin in (Union, types.UnionType):
            return cls._convert_enum_union(value, args)

        # Handle dictionary types - raise UnsupportedParameterException
        if origin in (dict, Dict):
            param_type = str(target_type)
            raise RuntimeError(param_name, param_type)

        # Handle sequence types (lists and tuples) consistently
        if origin in (list, tuple):
            return cls._convert_to_sequence(value, origin, args)

        # For primitive types, try direct conversion
        try:
            # Only attempt conversion for basic types, not for complex types
            if inspect.isclass(target_type) and not hasattr(target_type, "__origin__"):
                return target_type(value)
        except (TypeError, ValueError):
            return value

        # If conversion fails or isn't applicable, return the original value
        return value

    @staticmethod
    def _convert_enum_union(value: Any, args: tuple) -> Any:
        """Convert an enum union member when its value matches."""
        for arg in args:
            if inspect.isclass(arg) and issubclass(arg, Enum):
                try:
                    return arg(value)
                except (ValueError, TypeError):
                    continue
        return value

    @classmethod
    def _convert_to_pydantic_model(
        cls, value: Any, model_class: Type[BaseModel]
    ) -> Any:
        """Convert a value to a Pydantic model."""
        if isinstance(value, dict):
            return model_class(**value)
        raise RuntimeError(str(value), str(type(value)))

    @classmethod
    def _convert_to_sequence(
        cls, value: Any, target_type: Type, type_args: Tuple[Type, ...]
    ) -> Union[List[Any], Tuple[Any, ...]]:
        """
        Convert a value to a sequence (list or tuple) with the expected element types.

        Args:
            value: The value to convert
            target_type: The target sequence type (list or tuple)
            type_args: The type arguments for the sequence elements

        Returns:
            The converted sequence
        """
        # If it's any kind of sequence (list or tuple), process each element
        if isinstance(value, (list, tuple)):
            # Convert each element to the appropriate type
            result = [
                cls._convert_element(item, type_args, i) for i, item in enumerate(value)
            ]
            # Return as the target type (list or tuple)
            return tuple(result) if target_type is tuple else result

        # For any non-sequence type, wrap in a sequence with a single element
        result = [cls._convert_element(value, type_args, 0)]
        return tuple(result) if target_type is tuple else result

    @classmethod
    def _convert_element(
        cls, value: Any, type_args: Tuple[Type, ...], index: int
    ) -> Any:
        """
        Convert a sequence element to the expected type.

        Args:
            value: The value to convert
            type_args: The type arguments for the sequence elements
            index: The index of the element in the sequence

        Returns:
            The converted element
        """
        # Determine the appropriate type for this element
        if not type_args:
            # No type information available, return as is
            return value
        elif index < len(type_args):
            # For tuples with heterogeneous types, use the type at the corresponding index
            element_type = type_args[index]
        else:
            # For lists or when index exceeds available types, use the first type
            # (Lists typically have a single type argument that applies to all elements)
            element_type = type_args[0]

        # Convert the value to the determined type
        return cls._convert_value(value, element_type)
