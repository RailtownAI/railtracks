from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, ParamSpec, TypeVar, overload

if TYPE_CHECKING:
    from railtracks.built_nodes.function.base import (
        CallableAsyncRTFunction,
        CallableSyncRTFunction,
        RTFunction,
    )
    from railtracks.llm.middleware import ModelMiddleware
    from railtracks.middleware.core import Middleware
    from railtracks.nodes.nodes import Node


_P = ParamSpec("_P")
_R = TypeVar("_R")


@overload
def couple(
    node: type[Node[_P, _R]],
    *,
    middleware: Iterable[Middleware[_P, _R]],
    model_middleware: Iterable[ModelMiddleware],
    name: str | None = None,
) -> type[Node[_P, _R]]: ...


@overload
def couple(
    node: type[Node[_P, _R]],
    *,
    middleware: Iterable[Middleware[_P, _R]] | None = None,
    model_middleware: Iterable[ModelMiddleware],
    name: str | None = None,
) -> type[Node[_P, _R]]: ...


@overload
def couple(
    node: type[Node[_P, _R]],
    *,
    middleware: Iterable[Middleware[_P, _R]],
    model_middleware: Iterable[ModelMiddleware] | None = None,
    name: str | None = None,
) -> type[Node[_P, _R]]: ...


@overload
def couple(
    node: type[Node[_P, _R]],
    *,
    middleware: Iterable[Middleware[_P, _R]] | None = None,
    model_middleware: Iterable[ModelMiddleware] | None = None,
    name: str,
) -> type[Node[_P, _R]]: ...


@overload
def couple(
    node: CallableSyncRTFunction[_P, _R],
    *,
    middleware: Iterable[Middleware[_P, _R]],
    name: str | None = None,
) -> CallableSyncRTFunction[_P, _R]: ...


@overload
def couple(
    node: CallableSyncRTFunction[_P, _R],
    *,
    middleware: Iterable[Middleware[_P, _R]] | None = None,
    name: str,
) -> CallableSyncRTFunction[_P, _R]: ...


@overload
def couple(
    node: CallableAsyncRTFunction[_P, _R],
    *,
    middleware: Iterable[Middleware[_P, _R]],
    name: str | None = None,
) -> CallableAsyncRTFunction[_P, _R]: ...


@overload
def couple(
    node: CallableAsyncRTFunction[_P, _R],
    *,
    middleware: Iterable[Middleware[_P, _R]] | None = None,
    name: str,
) -> CallableAsyncRTFunction[_P, _R]: ...


@overload
def couple(
    node: RTFunction[_P, _R],
    *,
    middleware: Iterable[Middleware[_P, _R]],
    name: str | None = None,
) -> RTFunction[_P, _R]: ...


@overload
def couple(
    node: RTFunction[_P, _R],
    *,
    middleware: Iterable[Middleware[_P, _R]] | None = None,
    name: str,
) -> RTFunction[_P, _R]: ...


def couple(
    node: type[Node[_P, _R]] | RTFunction[_P, _R],
    *,
    middleware: Iterable[Middleware[_P, _R]] | None = None,
    model_middleware: Iterable[ModelMiddleware] | None = None,
    name: str | None = None,
) -> type[Node[_P, _R]] | RTFunction[_P, _R]:
    """
    Attaches middleware to a Node or RTFunction, optionally under a new name. Returns a new Node or RTFunction; the one passed in is never modified. Middleware instances are shared with it rather than copied, so a ``MaxCalls`` budget or ``Lock`` already on ``node`` covers both.

    Args:
        node: The Node or RTFunction to attach middleware to.
        middleware: Middleware instances to attach to the node.
        model_middleware: ModelMiddleware instances to attach to the node.
        name: A new name for the returned node, so it can be told apart from ``node`` in the session record, the visualizer, and as a tool. When used as a tool, its tool name is derived from this name, and an agent without a manifest describes itself under it. If None, the returned node keeps the name of ``node``.

    Raises:
        ValueError: If ``model_middleware`` is given for an RTFunction, or ``name`` is blank.

    Ordering:
    - Middleware = [A, B, C] -> A wraps B, B wraps C, C wraps the node. A -> B -> C -> Node -> C -> B -> A
    - Newly added middleware wraps around any existing middleware already on `node`
      (the new middleware ends up outermost, farthest from the node). Call `couple()`
      again on the result to add another, even-more-outer layer.
    """
    from railtracks.built_nodes.function.base import RTFunction

    if name is not None and not name.strip():
        raise ValueError("couple() needs a non-blank name, or name=None to keep it.")

    if middleware is None and model_middleware is None and name is None:
        return node

    if isinstance(node, RTFunction):
        if model_middleware is not None:
            raise ValueError("Your function node does not have a model to wrap")
        new_node_type = _extend(node.node_type, middleware, None, name)
        if new_node_type is node.node_type:
            return node

        return node.with_node_type(new_node_type)

    return _extend(node, middleware, model_middleware, name)


def _extend(
    node_type: type[Node[_P, _R]],
    middleware: Iterable[Middleware[_P, _R]] | None,
    model_middleware: Iterable[ModelMiddleware] | None,
    name: str | None,
) -> type[Node[_P, _R]]:
    """
    Build the subclass of a node type that `couple` returns.

    Args:
        node_type: The node type to extend.
        middleware: Middleware to attach, if any.
        model_middleware: ModelMiddleware to attach, if any.
        name: The new name, or None to keep the name of ``node_type``.

    Returns:
        The extended subclass, or ``node_type`` itself when there is nothing to change.
    """
    new_klass = node_type

    if middleware:
        new_klass = new_klass.extend_middleware(*middleware)
    if model_middleware:
        new_klass = new_klass.extend_model_middleware(*model_middleware)
    if name is not None:
        new_klass = new_klass._with_name(name)

    return new_klass
