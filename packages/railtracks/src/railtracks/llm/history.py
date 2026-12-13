from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import List

from ._openai import dump_message, parse_messages
from .message import Message, Role


class MessageHistory(List[Message]):
    """
    A basic object that represents a history of messages. The object has all the same capability as a list such as
    `.remove()`, `.append()`, etc.
    """

    def __str__(self):
        return "\n".join([str(message) for message in self])

    def removed_system_messages(self) -> MessageHistory:
        """
        Returns a new MessageHistory object with all SystemMessages removed.
        """
        return MessageHistory([msg for msg in self if msg.role != Role.system])

    @classmethod
    def from_openai(cls, messages: Iterable[Mapping[str, object]]) -> MessageHistory:
        """Import Chat Completions messages, including function calls and results.

        Raises:
            ValueError: A message is malformed or cannot be represented.
        """
        return cls(parse_messages(messages))

    def to_openai(self) -> list[dict[str, object]]:
        """Export the conversation as JSON-compatible Chat Completions messages."""
        return [dump_message(message) for message in self]
