"""Convert Chat Completions messages without loading a provider or invoking tools."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import cast

from pydantic import BaseModel

from .content import ToolCall
from .encoding import decode_data_uri
from .message import (
    AssistantMessage,
    Attachment,
    Message,
    Role,
    SystemMessage,
    ToolMessage,
    UserMessage,
    UserPart,
)


@dataclass
class OpenAIFormat:
    """Wire details absent from Railtracks parts. Always export the live content."""

    fields: dict[str, object] = field(default_factory=dict)
    omitted_content: bool = False
    multipart: bool = False
    image_details: dict[int, str] = field(default_factory=dict)
    file_parts: set[int] = field(default_factory=set)
    arguments: list[str] = field(default_factory=list)


def _string(value: object, key: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected a non-empty string for {key}")
    return value


def _parse_call(raw: object, wire: OpenAIFormat) -> ToolCall:
    if not isinstance(raw, dict) or raw.get("type") != "function":
        raise ValueError("Only function tool_calls are supported")
    function = raw.get("function")
    if not isinstance(function, dict):
        raise ValueError("Expected a function object in tool_calls")
    encoded = _string(function.get("arguments"), "function.arguments")
    try:
        arguments = json.loads(encoded)
        json.dumps(arguments, allow_nan=False)
    except ValueError as exc:
        raise ValueError("Invalid JSON in function.arguments") from exc
    if not isinstance(arguments, dict):
        raise ValueError("function.arguments must encode a JSON object")
    wire.arguments.append(encoded)
    return ToolCall(
        identifier=_string(raw.get("id"), "tool call id"),
        name=_string(function.get("name"), "function.name"),
        arguments=arguments,
    )


def _parse_attachment(
    part: dict[str, object], index: int, wire: OpenAIFormat
) -> Attachment:
    match part:
        case {"type": "image_url", "image_url": {"url": str(url), **image}}:
            if "detail" in image:
                wire.image_details[index] = _string(image["detail"], "image_url.detail")
            image_part = (
                Attachment(url) if url.startswith("data:") else Attachment.from_url(url)
            )
            if image_part.modality != "image":
                raise ValueError("Expected an image in image_url")
            return image_part
        case {
            "type": "input_audio",
            "input_audio": {"data": str(data), "format": ("mp3" | "wav") as fmt},
        }:
            mime = "audio/mpeg" if fmt == "mp3" else "audio/wav"
            return Attachment(f"data:{mime};base64,{data}")
        case {"type": "file", "file": {"file_data": str(data), **file}}:
            wire.file_parts.add(index)
            mime, payload = decode_data_uri(data)
            filename = file.get("filename")
            if filename is not None and not isinstance(filename, str):
                raise ValueError("Expected a string for filename")
            return Attachment.from_bytes(payload, mime, filename)
        case _:
            raise ValueError("Unsupported or malformed content part")


def _parse_parts(content: object, role: Role, wire: OpenAIFormat) -> list[UserPart]:
    if content is None and role == Role.assistant:
        return []
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        raise ValueError("Expected text or an array of content parts")
    wire.multipart = True
    parts: list[UserPart] = []
    for index, part in enumerate(content):
        match part:
            case {"type": "text", "text": str(text)}:
                parts.append(text)
            case dict() if role == Role.user:
                parts.append(_parse_attachment(part, index, wire))
            case _:
                raise ValueError(f"Unsupported content part for {role.value}")
    return parts


def _parse_message(
    raw: Mapping[str, object], pending: defaultdict[str, deque[str]]
) -> Message:
    if not isinstance(raw, Mapping):
        raise ValueError("Expected a message object")
    role = Role(raw.get("role"))
    wire = OpenAIFormat(omitted_content="content" not in raw)
    wire.fields = deepcopy(
        {
            k: v
            for k, v in raw.items()
            if k not in ("role", "content", "tool_call_id", "tool_calls")
        }
    )
    parts = _parse_parts(raw.get("content"), role, wire)
    if role != Role.tool:
        pending.clear()
    if role != Role.assistant and "tool_calls" in raw:
        raise ValueError("Only assistant messages can have tool_calls")
    message: Message
    if role == Role.assistant:
        message = _parse_assistant(raw, parts, wire)
        for call in message.tool_calls:
            pending[call.identifier].append(call.name)
    elif role == Role.tool:
        identifier = _string(raw.get("tool_call_id"), "tool_call_id")
        names = pending.get(identifier)
        inferred_name = names.popleft() if names else None
        name = raw.get("name", inferred_name)
        message = ToolMessage(
            parts,
            tool_call_id=identifier,
            name=_string(name, "tool name or matching call"),
        )
    elif role == Role.system:
        # Only the user branch of _parse_parts accepts attachments.
        message = SystemMessage(cast(list[str], parts))
    else:
        message = UserMessage(parts)
    message._openai_format = wire
    return message


def _parse_assistant(
    raw: Mapping[str, object], parts: list[UserPart], wire: OpenAIFormat
) -> AssistantMessage:
    if raw.get("function_call") is not None:
        raise ValueError("Use tool_calls instead of legacy function_call")
    calls = raw.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        raise ValueError("Expected an array of tool_calls")
    if not calls and "tool_calls" in raw:
        wire.fields["tool_calls"] = deepcopy(calls)
    message = AssistantMessage(
        [*parts, *(_parse_call(call, wire) for call in calls or [])]
    )
    reasoning = wire.fields.get("reasoning_content")
    if isinstance(reasoning, str):
        message.reasoning_content = reasoning
        del wire.fields["reasoning_content"]
    blocks = wire.fields.get("thinking_blocks")
    if isinstance(blocks, list):
        message.thinking_blocks = blocks
        del wire.fields["thinking_blocks"]
    return message


def parse_messages(messages: Iterable[Mapping[str, object]]) -> Iterable[Message]:
    """Rebuild messages, resolving tool names only within the current turn."""
    pending: defaultdict[str, deque[str]] = defaultdict(deque)
    for index, raw in enumerate(messages):
        try:
            yield _parse_message(raw, pending)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"messages[{index}]: {exc!r}") from exc


def _dump_call(call: ToolCall, index: int, wire: OpenAIFormat) -> dict[str, object]:
    encoded = json.dumps(call.arguments, allow_nan=False)
    if index < len(wire.arguments):
        original = wire.arguments[index]
        if json.dumps(json.loads(original)) == encoded:
            encoded = original
    return {
        "id": call.identifier,
        "type": "function",
        "function": {"name": call.name, "arguments": encoded},
    }


def _dump_part(part: UserPart, index: int, wire: OpenAIFormat) -> dict[str, object]:
    if isinstance(part, str):
        return {"type": "text", "text": part}
    if index not in wire.file_parts and part.modality == "image":
        image = {"url": part.encoding or part.url}
        if index in wire.image_details:
            image["detail"] = wire.image_details[index]
        return {"type": "image_url", "image_url": image}
    if part.data is None:
        raise ValueError("Only image attachments can be exported by URL")
    if index not in wire.file_parts and part.mime_type in (
        "audio/mpeg",
        "audio/mp3",
        "audio/wav",
        "audio/x-wav",
    ):
        fmt = "wav" if part.mime_type.endswith("wav") else "mp3"
        return {
            "type": "input_audio",
            "input_audio": {"format": fmt, "data": part.base64},
        }
    file = {"file_data": part.encoding}
    if part.filename:
        file["filename"] = part.filename
    return {"type": "file", "file": file}


def _dump_content(message: Message, wire: OpenAIFormat) -> object:
    content = message.content
    if isinstance(content, BaseModel):
        return content.model_dump_json()
    parts = [part for part in content if not isinstance(part, ToolCall)]
    if not wire.multipart:
        if not parts:
            return None
        if len(parts) == 1 and isinstance(parts[0], str):
            return parts[0]
    if message.role != Role.user and message.attachments:
        raise ValueError("Chat Completions only supports attachments in user messages")
    return [_dump_part(part, index, wire) for index, part in enumerate(parts)]


def dump_message(message: Message) -> dict[str, object]:
    """Build a fresh JSON-compatible message from the current parts."""
    wire = message._openai_format or OpenAIFormat()
    result = deepcopy(wire.fields)
    result["role"] = message.role.value
    content = _dump_content(message, wire)
    if content is not None or not wire.omitted_content:
        result["content"] = content
    if isinstance(message, ToolMessage):
        result["tool_call_id"] = message.tool_call_id
        if "name" in result:
            result["name"] = message.name
    if calls := message.tool_calls:
        result["tool_calls"] = [
            _dump_call(call, i, wire) for i, call in enumerate(calls)
        ]
    if isinstance(message, AssistantMessage):
        if message.reasoning_content is not None:
            result["reasoning_content"] = message.reasoning_content
        if message.thinking_blocks is not None:
            result["thinking_blocks"] = deepcopy(message.thinking_blocks)
    return result
