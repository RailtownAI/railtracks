from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from railtracks.llm.content import ToolCall
from railtracks.llm.history import MessageHistory
from railtracks.llm.response import Response
from railtracks.llm.tools.tool import Tool
from railtracks.middleware.core import Middleware

ModelMiddleware = Middleware[
    [MessageHistory, type[BaseModel] | None, list[Tool] | None], Response
]


class ModelOnlyMiddleware(ModelMiddleware):
    """Model middleware that only works around a model call, as built by
    ``pre_llm``/``post_llm``/``wrap_llm``; lets a node without one reject it."""


@runtime_checkable
class ToolResultObserver(Protocol):
    """Optional hook for model middleware that annotates completed tool calls."""

    async def after_tool_call(
        self,
        tool_call: ToolCall,
        arguments: Mapping[str, object],
        result: object,
    ) -> None: ...
