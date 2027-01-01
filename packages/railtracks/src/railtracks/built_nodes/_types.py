from collections.abc import Mapping
from typing import Any, Awaitable, Callable, Protocol

from pydantic import BaseModel

from railtracks.llm.history import MessageHistory
from railtracks.llm.model import ModelBase
from railtracks.llm.response import Response
from railtracks.llm.tools.tool import Tool

LLM_CALL = Callable[
    [MessageHistory, type[BaseModel] | None, list[Tool] | None], Awaitable[Response]
]


class LLMCall(Protocol):
    """The next step around a model call, as passed to a ``wrap_llm`` middleware."""

    @property
    def options(self) -> Mapping[str, Any]:
        """The options earlier middleware set for this request."""
        ...

    async def __call__(
        self,
        messages: MessageHistory,
        schema: type[BaseModel] | None,
        tools: list[Tool] | None,
        /,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> Response: ...


ModelSource = ModelBase | Callable[[], ModelBase]
