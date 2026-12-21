import functools
import inspect

import pytest
from railtracks.built_nodes.function.base import (
    CallableAsyncRTFunction,
    CallableSyncRTFunction,
)
from railtracks.built_nodes.function.node import (
    _function_preserving_metadata,
    _partial_with_resolved_metadata,
    function_node,
)
from railtracks.exceptions import NodeCreationError
from railtracks.llm.tools.tool import ToolCreationError


def test_runtime_node_allows_unsupported_annotation_until_used_as_tool():
    def entry(payload: bytes):
        return payload

    node = function_node(entry)
    assert node(b"hello") == b"hello"
    with pytest.raises(ToolCreationError, match="payload.*bytes"):
        node.node_type.tool_info()


class _SimpleCalc:
    """Minimal class used to produce bound methods for testing."""

    def __init__(self, offset: int = 0):
        self.offset = offset

    def add(self, x: int) -> int:
        """Add two numbers and apply offset."""
        return x + self.offset

    async def async_add(self, x: int) -> int:
        """Async variant."""
        return x + self.offset


@pytest.mark.asyncio
async def async_func(x):
    return x


def test_function_node_sync(mock_function, mock_manifest):
    node = function_node(mock_function, name="TestFunc", manifest=mock_manifest)
    assert hasattr(node, "node_type")
    assert node.__name__ == mock_function.__name__


@pytest.mark.asyncio
async def test_function_node_async():
    node = function_node(async_func, name="AsyncFunc")
    assert hasattr(node, "node_type")
    # __name__ may not be present on the returned mock, so skip strict check


def test_function_node_with_manifest(mock_function, mock_manifest):
    node = function_node(mock_function, name="TestFunc", manifest=mock_manifest)
    assert hasattr(node, "node_type")


def test_function_node_rejects_positional_only_builtin():
    import math

    with pytest.raises(NodeCreationError, match="positional-only"):
        function_node(math.ceil, name="CeilFunc")


def test_function_node_rejects_positional_only_function():
    def f(x: int, /) -> int:
        return x

    with pytest.raises(NodeCreationError, match="positional-only"):
        function_node(f)


def test_function_node_rejects_builtin_with_introspectable_signature(monkeypatch):
    # on 3.13+ time.sleep reports `(object, /)`; simulate that on older versions
    import time

    monkeypatch.setattr(
        "railtracks.built_nodes.function.node.inspect.signature",
        lambda func: inspect.Signature(
            [inspect.Parameter("object", inspect.Parameter.POSITIONAL_ONLY)]
        ),
    )
    with pytest.raises(NodeCreationError, match="positional-only"):
        function_node(time.sleep)


def test_function_node_with_stray_node_type_attribute_is_rebuilt(mock_function):
    f = mock_function
    setattr(f, "node_type", "AlreadyNodeType")
    node = function_node(f, name="TestFunc")
    assert isinstance(node, CallableSyncRTFunction)
    assert isinstance(node.node_type, type)


def test_function_node_reconversion_is_a_noop_returns_same_object(mock_function):
    node = function_node(mock_function, name="TestFunc")
    again = function_node(node)
    assert again is node


def test_function_node_async_reconversion_is_a_noop_returns_same_object():
    async def my_async_fn(x: int) -> int:
        return x

    node = function_node(my_async_fn)
    again = function_node(node)
    assert again is node


def test_function_node_preserves_name_and_doc():
    def my_fn(x: int) -> int:
        """My docstring."""
        return x

    node = function_node(my_fn)
    assert node.__name__ == "my_fn"
    assert node.__doc__ == "My docstring."


@pytest.mark.asyncio
async def test_function_node_async_preserves_name_and_doc():
    async def my_async_fn(x: int) -> int:
        """My async docstring."""
        return x

    node = function_node(my_async_fn)
    assert isinstance(node, CallableAsyncRTFunction)
    assert node.__name__ == "my_async_fn"
    assert node.__doc__ == "My async docstring."


def test_function_node_invalid_type():
    class NotAFunction:
        pass

    with pytest.raises(Exception):
        function_node(NotAFunction())


def test_function_preserving_metadata():
    def f(x):
        return x + 1

    wrapped = _function_preserving_metadata(f)
    assert wrapped.__name__ == f.__name__
    assert wrapped(2) == 3


# --- Bound method tests ---


def test_function_node_sync_bound_method_preserves_name():
    calc = _SimpleCalc()
    node = function_node(calc.add)
    assert node.__name__ == "add"


def test_function_node_sync_bound_method_remains_callable():
    calc = _SimpleCalc(offset=10)
    node = function_node(calc.add)
    assert node(1) == 11


def test_function_node_sync_bound_method_with_manifest(mock_manifest):
    calc = _SimpleCalc()
    node = function_node(calc.add, manifest=mock_manifest)
    assert hasattr(node, "node_type")


@pytest.mark.asyncio
async def test_function_node_accepts_async_bound_method():
    """An async bound method passes `inspect.iscoroutinefunction` (there's no
    `inspect.isfunction`-style gate on that branch), so it's still accepted."""

    class Foo:
        async def method(self, x: int) -> int:
            return x + 1

    node = function_node(Foo().method)
    assert isinstance(node, CallableAsyncRTFunction)


# ---------------------------------------------------------------------------
# Bound methods test
# ---------------------------------------------------------------------------
class _Calculator:
    def add(self, a: int, b: int) -> int:
        """Add two numbers.

        Args:
            a: first addend
            b: second addend
        """
        return a + b

    async def amultiply(self, a: int, b: int) -> int:
        """Multiply two numbers asynchronously.

        Args:
            a: first factor
            b: second factor
        """
        return a * b


def test_function_node_sync_bound_method():
    calc = _Calculator()
    node = function_node(calc.add)
    assert isinstance(node, CallableSyncRTFunction)
    # bound methods already carry the correct metadata
    assert node.__name__ == "add"
    assert node.__doc__.startswith("Add two numbers.")
    tool_info = node.node_type.tool_info()
    assert tool_info.name == "add"
    assert tool_info.detail == "Add two numbers."
    # `self` must not leak into the tool parameters
    assert sorted(p.name for p in tool_info.parameters) == ["a", "b"]


def test_function_node_async_bound_method():
    calc = _Calculator()
    node = function_node(calc.amultiply)
    assert isinstance(node, CallableAsyncRTFunction)
    assert node.__name__ == "amultiply"
    tool_info = node.node_type.tool_info()
    assert sorted(p.name for p in tool_info.parameters) == ["a", "b"]


@pytest.mark.asyncio
async def test_function_node_bound_method_executes():
    import railtracks as rt

    calc = _Calculator()
    add_node = function_node(calc.add)
    amul_node = function_node(calc.amultiply)
    assert await rt.call(add_node, 2, 3) == 5
    assert await rt.call(amul_node, 2, 4) == 8


# ---------------------------------------------------------------------------
# functools.partial
# ---------------------------------------------------------------------------
def _greet(greeting: str, name: str) -> str:
    """Greet someone.

    Args:
        greeting: the greeting word
        name: who to greet
    """
    return f"{greeting}, {name}!"


async def _apower(base: int, exp: int) -> int:
    """Raise base to exp.

    Args:
        base: the base
        exp: the exponent
    """
    return base**exp


def test_partial_with_resolved_metadata_sources_from_underlying():
    partial = functools.partial(_greet, "Hello")
    resolved = _partial_with_resolved_metadata(partial)
    # metadata comes from the wrapped callable, not the boilerplate partial
    assert resolved.__name__ == "_greet"
    assert resolved.__qualname__ == _greet.__qualname__
    assert resolved.__doc__ == _greet.__doc__
    # the original partial is left untouched
    assert not hasattr(partial, "__name__")
    # the reduced signature is preserved (greeting already bound)
    assert resolved("World") == "Hello, World!"


def test_partial_with_resolved_metadata_unwraps_nested_partials():
    nested = functools.partial(functools.partial(_greet, "Hi"), name="There")
    resolved = _partial_with_resolved_metadata(nested)
    assert resolved.__name__ == "_greet"
    assert resolved.__doc__ == _greet.__doc__


def test_function_node_sync_partial():
    partial = functools.partial(_greet, "Hello")
    node = function_node(partial)
    assert isinstance(node, CallableSyncRTFunction)
    assert node.__name__ == "_greet"
    tool_info = node.node_type.tool_info()
    assert tool_info.name == "_greet"
    assert tool_info.detail == "Greet someone."
    # `greeting` is already bound, so only `name` remains as a tool parameter
    assert [p.name for p in tool_info.parameters] == ["name"]


def test_function_node_async_partial():
    partial = functools.partial(_apower, exp=2)
    node = function_node(partial)
    assert isinstance(node, CallableAsyncRTFunction)
    assert node.__name__ == "_apower"
    tool_info = node.node_type.tool_info()
    assert tool_info.detail == "Raise base to exp."


@pytest.mark.asyncio
async def test_function_node_partial_executes():
    import railtracks as rt

    greet_node = function_node(functools.partial(_greet, "Hello"))
    power_node = function_node(functools.partial(_apower, exp=2))
    assert await rt.call(greet_node, name="World") == "Hello, World!"
    assert await rt.call(power_node, base=3) == 9


# ---------------------------------------------------------------------------
# `name=` override propagates to the LLM-facing tool name (issues #1 & #2)
# ---------------------------------------------------------------------------
def test_function_node_name_override_sets_tool_name():
    def square(x: int) -> int:
        """Square a number.

        Args:
            x: the number
        """
        return x * x

    node = function_node(square, name="my_custom_name")
    # the override must reach the tool the LLM sees, not just the node id
    assert node.node_type.tool_info().name == "my_custom_name"


def test_function_node_name_override_defaults_to_function_name():
    def square(x: int) -> int:
        """Square a number.

        Args:
            x: the number
        """
        return x * x

    node = function_node(square)
    assert node.node_type.tool_info().name == "square"


def test_partials_of_same_parent_get_distinct_tool_names():
    from railtracks.built_nodes.llm.llm_helpers import get_node_from_name

    sq = function_node(functools.partial(_apower, exp=2), name="square")
    cb = function_node(functools.partial(_apower, exp=3), name="cube")

    # without the name override both would collapse to "_apower" and collide
    assert sq.node_type.tool_info().name == "square"
    assert cb.node_type.tool_info().name == "cube"

    nodes = [sq.node_type, cb.node_type]
    assert get_node_from_name("square", nodes) is sq.node_type
    assert get_node_from_name("cube", nodes) is cb.node_type


def test_get_node_from_name_raises_on_ambiguous_name():
    from railtracks.built_nodes.llm.llm_helpers import get_node_from_name

    sq = function_node(functools.partial(_apower, exp=2), name="power")
    cb = function_node(functools.partial(_apower, exp=3), name="power")

    # Agent creation rejects this list up front; this is the defensive backstop for
    # tool lists assembled by other means.
    with pytest.raises(AssertionError, match="power"):
        get_node_from_name("power", [sq.node_type, cb.node_type])
