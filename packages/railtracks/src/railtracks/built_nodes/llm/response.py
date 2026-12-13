from typing import Any, Generic, Sequence, TypeVar

from pydantic import BaseModel

from railtracks.llm import MessageHistory, ToolCall, ToolMessage
from railtracks.llm.message import (
    Attachment,
    Content,
    Role,
    UserPart,
    content_attachments,
    content_text,
    encode_content,
)

_T = TypeVar("_T", bound=Content)


class LLMResponse(Generic[_T]):
    """
    A special response object designed to be returned by an LLM node in the RT system.

    Args:
        content: The content of the response, which can be any content of a message
        message_history: The history of messages exchanged during the interaction.
        finish_reason: Why the model stopped on its final turn, normalized by litellm to
            OpenAI's values (Anthropic's "max_tokens" becomes "length"). "length" or
            "content_filter" means the reply may be incomplete.
    """

    def __init__(
        self,
        content: _T,
        message_history: MessageHistory,
        *,
        finish_reason: str | None = None,
    ):
        self.content = content
        self.message_history = message_history
        self.finish_reason = finish_reason

    @property
    def text(self) -> str:
        """The text of the response: its text parts joined with newlines.

        Raises:
            TypeError: If the response holds structured output; read `structured` instead.
        """
        if isinstance(self.content, BaseModel):
            raise TypeError(
                f"This response holds structured output ({type(self.content).__name__}), "
                "not text. Read `.structured` instead."
            )
        return content_text(self.content)

    @property
    def attachments(self) -> list[Attachment]:
        """The attachments in the response, in order."""
        return content_attachments(self.content)

    def __repr__(self):
        return f"LLMResponse({self.content})"

    def to_openai(self) -> list[dict[str, object]]:
        """Export the whole conversation, including the final assistant turn."""
        return self.message_history.to_openai()

    def encode(self) -> dict[str, Any]:
        return {
            "content": encode_content(self.content),
            "message_history": self.message_history,
        }

    def __str__(self):
        # The content is what consumers (notably a parent agent reading this node's
        # output as a tool result) care about, so it must not carry the class wrapper.
        if isinstance(self.content, list):
            return content_text(self.content)
        return str(self.content)

    @property
    def tool_invocations(self) -> list[tuple[ToolCall, ToolMessage]]:
        """Each tool call in the history paired with the `ToolMessage` that answered it, in order.

        A call is paired only with the tool messages that directly follow its turn, so a
        call id reused in a later turn is answered by that turn's result. Calls that
        share an id within one turn take that id's results in order.
        """
        history = list(self.message_history)
        pairs: list[tuple[ToolCall, ToolMessage]] = []
        for index, message in enumerate(history):
            calls = message.tool_calls if message.role == Role.assistant else []
            if not calls:
                continue
            answers: dict[str, list[ToolMessage]] = {}
            for later in history[index + 1 :]:
                if not isinstance(later, ToolMessage):
                    break
                answers.setdefault(later.tool_call_id, []).append(later)
            for call in calls:
                queue = answers.get(call.identifier)
                if queue:
                    pairs.append((call, queue.pop(0)))
        return pairs


_TStructured = TypeVar("_TStructured", bound=BaseModel)


class StructuredResponse(LLMResponse[_TStructured]):
    """
    A specialized response object for structured outputs from LLMs.

    Args:
        content: The structured model that defines the content of the response.
        message_history: The history of messages exchanged during the interaction.
        finish_reason: Why the model stopped on its final turn, normalized by litellm to
            OpenAI's values.
    """

    def __init__(
        self,
        content: _TStructured,
        message_history: MessageHistory,
        *,
        finish_reason: str | None = None,
    ):
        super().__init__(content, message_history, finish_reason=finish_reason)

    @property
    def structured(self) -> _TStructured:
        """Returns the structured content of the response."""
        if isinstance(self.content, BaseModel):
            return self.content
        else:
            raise TypeError("Unexpected content type")


class StringResponse(LLMResponse[list[UserPart]]):
    """
    A response object for text outputs from LLMs.

    `content` is the reply as a list of text and attachments; read `text` for the text.

    Args:
        content: The reply: a `str`, or a list of text and attachments.
        message_history: The history of messages exchanged during the interaction.
        finish_reason: Why the model stopped on its final turn, normalized by litellm to
            OpenAI's values.
    """

    def __init__(
        self,
        content: str | Sequence[UserPart],
        message_history: MessageHistory,
        *,
        finish_reason: str | None = None,
    ):
        parts: list[UserPart] = [content] if isinstance(content, str) else list(content)
        super().__init__(parts, message_history, finish_reason=finish_reason)
