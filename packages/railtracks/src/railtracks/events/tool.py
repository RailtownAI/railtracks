from __future__ import annotations

from dataclasses import dataclass

from railtracks.context.scope_link import ScopeLink
from railtracks.context.session_context import ScopeEntry
from railtracks.events._base import NodeSpatialParent, SessionEventBase
from railtracks.events._resolve import enclosing_node_spatial_parent


@dataclass(kw_only=True)
class ToolCallLabelEvent(SessionEventBase[NodeSpatialParent]):
    """Human-readable annotation correlated with one tool call identifier."""

    tool_call_id: str
    tool_name: str
    label: str

    def event_type(self) -> str:
        return "tool.label"

    def _get_spatial_parent(self, scope: ScopeLink[ScopeEntry] | None):
        return enclosing_node_spatial_parent(scope)
