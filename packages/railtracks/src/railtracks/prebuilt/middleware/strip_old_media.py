from __future__ import annotations

from collections.abc import Iterable
from copy import copy
from typing import get_args

from pydantic import BaseModel

from railtracks.built_nodes._types import LLM_CALL
from railtracks.llm import Attachment, Message, MessageHistory, Response, Tool
from railtracks.llm.message import Modality, Role
from railtracks.llm.middleware import ModelOnlyMiddleware

_MODALITIES = frozenset(get_args(Modality))


def _placeholder(attachment: Attachment) -> str:
    """Describe the omitted part without serializing the URL or the payload."""
    filename = attachment.filename
    # A supplied filename can be a path or even a prompt template.
    if (
        filename
        and len(filename) <= 80
        and filename.isprintable()
        and not any(char in filename for char in "/\\?#[]{}")
    ):
        return f"[{attachment.modality}: {filename}, removed from context]"
    return f"[{attachment.modality} removed from context]"


class StripOldMedia(ModelOnlyMiddleware):
    """Replace older attachments with placeholders on each model request.

    Each user message starts a turn. Its assistant replies and tool results
    belong to that turn until the next user message. The original history
    keeps the attachments.

    Args:
        keep_last_turns: How many recent user turns keep all their media.
            Zero applies the filter to the entire request.
        modalities: Attachment modalities to remove. By default all modalities
            are selected. An empty iterable removes nothing.

    Raises:
        ValueError: If the turn count is not a non-negative integer or the
            modalities include an unknown value.
    """

    def __init__(
        self,
        keep_last_turns: int,
        *,
        modalities: Iterable[Modality] | None = None,
    ):
        if (
            isinstance(keep_last_turns, bool)
            or not isinstance(keep_last_turns, int)
            or keep_last_turns < 0
        ):
            raise ValueError("keep_last_turns must be a non-negative integer.")
        selected = _MODALITIES if modalities is None else frozenset(modalities)
        if isinstance(modalities, str) or not selected <= _MODALITIES:
            raise ValueError(
                f"modalities must be a collection of {sorted(_MODALITIES)}."
            )
        self._keep_last_turns = keep_last_turns
        self._modalities = selected
        super().__init__(self._middleware_fn)

    def _cutoff(self, history: MessageHistory) -> int:
        """Index of the first message in the retained window."""
        remaining = self._keep_last_turns
        if not remaining:
            return len(history)
        for index in range(len(history) - 1, -1, -1):
            if history[index].role == Role.user:
                remaining -= 1
                if not remaining:
                    return index
        return 0

    def _strip(self, message: Message) -> Message:
        parts = message.content
        if not isinstance(parts, list):
            return message
        changed = False
        for index, part in enumerate(parts):
            if isinstance(part, Attachment) and part.modality in self._modalities:
                parts[index] = _placeholder(part)
                changed = True
        if not changed:
            return message
        # Message.content returns a fresh list. Preserve tool links and provider
        # metadata on the copy without duplicating the attachment payloads.
        stripped = copy(message)
        stripped._content = parts
        return stripped

    async def _middleware_fn(
        self,
        call: LLM_CALL,
        message_history: MessageHistory,
        schema: type[BaseModel] | None,
        tools: list[Tool] | None,
    ) -> Response:
        request = MessageHistory(message_history)
        for index in range(self._cutoff(message_history)):
            request[index] = self._strip(message_history[index])
        return await call(request, schema, tools)
