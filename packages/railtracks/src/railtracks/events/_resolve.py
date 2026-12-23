from __future__ import annotations

from railtracks.context.scope_link import ScopeLink
from railtracks.context.session_context import ScopeEntry, ScopeKind
from railtracks.events._base import (
    LLMAndMiddlewareSpatialParent,
    LLMParent,
    MiddlewareParent,
    MiddlewareSpatialParent,
    NodeAndMiddlewareSpatialParent,
    NodeParent,
    NodeSpatialParent,
)

# The two chain kinds that both denote "a node" (a node's boundary NODE entry and the
# NODE_BODY pushed on top of it during body execution).
_NODE_KINDS = frozenset({ScopeKind.NODE, ScopeKind.NODE_BODY})


def node_spatial_parent(scope: ScopeLink[ScopeEntry] | None):
    """Parent of a running node event (NodeInvocation/Response/Failure/Destruction)."""
    if scope is None:
        return NodeSpatialParent(node_id=None)

    # first we need to traverse up to find the parent
    node_link = scope.find_link(lambda e: e.kind is ScopeKind.NODE)

    assert node_link is not None, (
        "Expected a node scope entry for node spatial parent resolution"
    )

    parent = node_link.parent

    # 1. This is the top level node, so it has no parent
    if parent is None:
        return NodeSpatialParent(node_id=None)

    # 2. the node is called by another node
    if parent.value.kind is ScopeKind.NODE_BODY:
        return NodeSpatialParent(node_id=parent.value.id)

    # 3. the node is called by a middleware, which ran for the nearest node below it
    if parent.value.kind is ScopeKind.MIDDLEWARE:
        caller = parent.find_link(lambda e: e.kind in _NODE_KINDS)
        if caller is None:
            return MiddlewareSpatialParent(middleware_invoke_id=parent.value.id)
        return NodeAndMiddlewareSpatialParent(
            node_id=caller.value.id, middleware_invoke_id=parent.value.id
        )


def context_spatial_parent(scope: ScopeLink[ScopeEntry] | None):
    """Parent of a context event — the enclosing node or LLM call (+ nearest middleware)."""
    middleware_invoke_id: str | None = None
    link = scope

    while link is not None:
        if link.value.kind is ScopeKind.MIDDLEWARE and middleware_invoke_id is None:
            middleware_invoke_id = link.value.id

        if link.value.kind in _NODE_KINDS:
            return NodeAndMiddlewareSpatialParent(
                node_id=link.value.id,
                middleware_invoke_id=middleware_invoke_id,
            )

        if link.value.kind is ScopeKind.LLM:
            return _llm_and_middleware_spatial_parent(link, middleware_invoke_id)

        link = link.parent

    return NodeSpatialParent(node_id=None)


def node_parent(scope: ScopeLink[ScopeEntry] | None):
    assert scope is not None, "Expected a scope chain for node parent resolution"

    node_link = scope.find_link(lambda e: e.kind in _NODE_KINDS)
    assert node_link is not None, (
        "Expected a node scope entry for node parent resolution"
    )

    return NodeParent(node_id=node_link.value.id)


def has_enclosing_node(scope: ScopeLink[ScopeEntry] | None) -> bool:
    """Whether the scope chain is inside a node (so an enclosing-node event can resolve)."""
    return (
        scope is not None
        and scope.find_link(lambda e: e.kind in _NODE_KINDS) is not None
    )


def enclosing_node_spatial_parent(scope: ScopeLink[ScopeEntry] | None):
    """The nearest enclosing node, skipping intervening middleware.

    Unlike `node_spatial_parent`, which gives a running node's caller, this is the node
    an event happened inside (used by LLM and decision events).
    """
    node_link = (
        scope.find_link(lambda e: e.kind in _NODE_KINDS) if scope is not None else None
    )
    assert node_link is not None, (
        "Expected a node scope entry for enclosing-node spatial parent resolution"
    )
    return NodeSpatialParent(node_id=node_link.value.id)


def llm_spatial_parent(scope: ScopeLink[ScopeEntry] | None):
    """Parent of an LLM event — the enclosing node (+ intervening middleware)."""
    return enclosing_node_spatial_parent(scope)


def llm_parent(scope: ScopeLink[ScopeEntry] | None):
    assert scope is not None, "Expected a scope chain for LLM parent resolution"
    curr_link = scope.find_link(lambda e: e.kind is ScopeKind.LLM)
    assert curr_link is not None, (
        "Expected an LLM scope entry for LLM parent resolution"
    )

    type_id = curr_link.value.type_id
    call_id = curr_link.value.id

    assert type_id is not None, "Expected an LLM scope entry with a type_id"

    return LLMParent(
        llm_type_id=type_id,
        llm_invoke_id=call_id,
    )


def middleware_parent(scope: ScopeLink[ScopeEntry] | None):
    assert scope is not None, "Expected a scope chain for middleware parent resolution"
    assert scope.value.kind == ScopeKind.MIDDLEWARE, (
        "Expected a middleware scope entry for middleware parent resolution"
    )
    assert scope.value.type_id is not None, (
        "Expected a middleware scope entry with a type_id"
    )

    return MiddlewareParent(
        middleware_type_id=scope.value.type_id,
        middleware_invoke_id=scope.value.id,
    )


def model_middleware_spatial_parent(scope: ScopeLink[ScopeEntry] | None):
    """Parent of a model middleware event — the enclosing node (+ intervening middleware)."""
    result = middleware_spatial_parent(scope)

    assert isinstance(result, LLMAndMiddlewareSpatialParent), (
        "Expected a model middleware spatial parent to be an LLMAndMiddlewareSpatialParent"
    )
    return result


def regular_middleware_spatial_parent(scope: ScopeLink[ScopeEntry] | None):
    """Parent of a regular middleware event — the enclosing node (+ intervening middleware)."""
    result = middleware_spatial_parent(scope)

    assert isinstance(result, NodeAndMiddlewareSpatialParent), (
        "Expected a regular middleware spatial parent to be a NodeAndMiddlewareSpatialParent"
    )
    return result


def middleware_spatial_parent(scope: ScopeLink[ScopeEntry] | None):
    """Parent of a regular middleware event — the enclosing node (+ intervening middleware)."""
    assert scope is not None, (
        "Expected a scope chain for model middleware spatial parent resolution"
    )
    link = scope.parent

    # Skip the first entry
    middleware_invoke_id: str | None = None

    while True:
        assert link is not None, (
            "Expected a scope chain for model middleware spatial parent resolution"
        )
        if link.value.kind == ScopeKind.MIDDLEWARE and middleware_invoke_id is None:
            middleware_invoke_id = link.value.id

        if link.value.kind == ScopeKind.NODE:
            return NodeAndMiddlewareSpatialParent(
                node_id=link.value.id,
                middleware_invoke_id=middleware_invoke_id,
            )

        if link.value.kind == ScopeKind.LLM:
            return _llm_and_middleware_spatial_parent(link, middleware_invoke_id)

        assert not link.value.kind == ScopeKind.NODE_BODY, (
            "Unexpected NODE_BODY scope entry for model middleware spatial parent resolution"
        )

        link = link.parent


def _llm_and_middleware_spatial_parent(
    llm_link: ScopeLink[ScopeEntry], middleware_invoke_id: str | None
) -> LLMAndMiddlewareSpatialParent:
    """An LLM-anchored parent, plus the node that made the model call."""
    node_link = llm_link.find_link(lambda e: e.kind in _NODE_KINDS)
    assert node_link is not None, "Expected a node scope entry below the LLM call"
    return LLMAndMiddlewareSpatialParent(
        node_id=node_link.value.id,
        llm_invoke_id=llm_link.value.id,
        middleware_invoke_id=middleware_invoke_id,
    )
