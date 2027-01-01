from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from railtracks.context.scope_link import ScopeLink
from railtracks.context.session_context import ScopeEntry
from railtracks.events._resolve import llm_parent, llm_spatial_parent
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import Message
from railtracks.llm.providers import ModelProvider

from ._base import (
    CreationEventBase,
    FailureMixin,
    LLMParent,
    NodeSpatialParent,
    ParentEventBase,
)


@dataclass(kw_only=True)
class LLMMessageBase(ParentEventBase[NodeSpatialParent, LLMParent]):
    """Base for events about a single LLM round trip."""

    message_input: MessageHistory

    def _get_spatial_parent(self, scope: ScopeLink[ScopeEntry] | None):
        return llm_spatial_parent(scope)

    def _get_parent(self, scope: ScopeLink[ScopeEntry] | None):
        return llm_parent(scope)


@dataclass(kw_only=True)
class LLMCreationEvent(CreationEventBase):
    llm_id: str
    model_provider: ModelProvider
    model_name: str

    def event_type(self) -> str:
        return "llm.creation"


@dataclass(kw_only=True)
class LLMInvocationEvent(LLMMessageBase):
    """A model call about to be made, with any options middleware set for it."""

    options: Mapping[str, Any] | None = None

    def event_type(self) -> str:
        return "llm.invocation"


@dataclass(kw_only=True)
class LLMResponseEvent(LLMMessageBase):
    """A completed round trip, plus what the provider reported about it."""

    output: Message | None
    reported_model_name: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_cost: float | None = None
    system_fingerprint: str | None = None
    latency: float | None = None
    finish_reason: str | None = None

    def event_type(self) -> str:
        return "llm.response"


@dataclass(kw_only=True)
class LLMFailureEvent(LLMMessageBase, FailureMixin):
    def event_type(self) -> str:
        return "llm.failure"
