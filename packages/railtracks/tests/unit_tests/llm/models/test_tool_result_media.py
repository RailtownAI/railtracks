"""#1348: media in a tool result reaches each provider in a shape it accepts."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from litellm.types.utils import ModelResponse
from railtracks.llm import AnthropicLLM, AzureAILLM, GeminiLLM, OpenAILLM
from railtracks.llm.content import ToolCall
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import (
    AssistantMessage,
    Attachment,
    ToolMessage,
    UserMessage,
)
from railtracks.llm.models._litellm_wrapper import _TOOL_MEDIA_NOTE, _move_tool_media
from railtracks.llm.models._model_exception_base import AttachmentNotSupportedError

_IMAGE = Attachment.from_bytes(b"\x89PNG\r\n\x1a\n" + bytes(32), filename="chart.png")
_PDF = Attachment.from_bytes(b"%PDF-1.4\n%%EOF", filename="report.pdf")
_AUDIO = Attachment.from_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(24))


def _accept_all(attachment: Attachment) -> bool:
    return True


def _history(*results: ToolMessage) -> MessageHistory:
    calls = [
        ToolCall(identifier=r.tool_call_id, name=r.name, arguments={}) for r in results
    ]
    return MessageHistory(
        [UserMessage("Go."), AssistantMessage(calls), *results, UserMessage("Next.")]
    )


def _sent(llm: Any, history: MessageHistory) -> list[dict[str, Any]]:
    """The messages `llm` hands to litellm for `history`."""
    captured: dict[str, Any] = {}

    def _fake_completion(**kwargs: Any) -> ModelResponse:
        captured.update(kwargs)
        return ModelResponse(
            choices=[{"message": {"content": "ok"}, "finish_reason": "stop"}]
        )

    with patch("litellm.completion", side_effect=_fake_completion):
        llm._invoke(history)
    return captured["messages"]


class TestMoveToolMedia:
    def test_history_without_tool_media_is_unchanged(self):
        history = _history(ToolMessage("18C", tool_call_id="c1", name="weather"))

        assert _move_tool_media(history, frozenset(), _accept_all) == list(history)

    def test_media_moves_after_the_whole_run_of_tool_results(self):
        history = _history(
            ToolMessage(["Sales:", _IMAGE], tool_call_id="c1", name="chart"),
            ToolMessage("18C", tool_call_id="c2", name="weather"),
            ToolMessage(_PDF, tool_call_id="c3", name="report"),
        )

        sent = _move_tool_media(history, frozenset(), _accept_all)

        roles = [m.role.value for m in sent]
        assert roles == ["user", "assistant", "tool", "tool", "tool", "user", "user"]
        assert sent[2].content == ["Sales:", "[chart.png attached below]"]
        assert sent[3] is history[3]
        assert sent[4].content == ["[report.pdf attached below]"]
        assert sent[5].content == [
            _TOOL_MEDIA_NOTE,
            "From chart:",
            _IMAGE,
            "From report:",
            _PDF,
        ]
        assert sent[6] is history[-1]

    def test_kept_modalities_stay_in_the_tool_result(self):
        history = _history(
            ToolMessage([_IMAGE, _AUDIO], tool_call_id="c1", name="clip")
        )

        sent = _move_tool_media(history, frozenset({"image", "document"}), _accept_all)

        assert sent[2].content == [_IMAGE, "[audio attached below]"]
        assert sent[3].content == [_TOOL_MEDIA_NOTE, "From clip:", _AUDIO]

    def test_media_at_the_end_of_the_history_still_moves(self):
        history = MessageHistory(
            [
                UserMessage("Go."),
                AssistantMessage(
                    [ToolCall(identifier="c1", name="chart", arguments={})]
                ),
                ToolMessage(_IMAGE, tool_call_id="c1", name="chart"),
            ]
        )

        sent = _move_tool_media(history, frozenset(), _accept_all)

        assert [m.role.value for m in sent] == ["user", "assistant", "tool", "user"]


class TestProviderWire:
    def test_openai_tool_results_are_text_and_the_media_follows(self):
        history = _history(
            ToolMessage(["Sales:", _IMAGE], tool_call_id="c1", name="chart")
        )

        sent = _sent(OpenAILLM("gpt-4o"), history)

        tool, media = sent[2], sent[3]
        assert tool["role"] == "tool"
        assert tool["content"] == "Sales:\n[chart.png attached below]"
        assert media["role"] == "user"
        assert [part["type"] for part in media["content"]] == [
            "text",
            "text",
            "image_url",
        ]

    @pytest.mark.parametrize(
        "llm", [AnthropicLLM("claude-sonnet-4-6"), GeminiLLM("gemini-2.5-flash")]
    )
    def test_anthropic_and_gemini_keep_images_and_pdfs_in_the_tool_result(self, llm):
        history = _history(
            ToolMessage(["Sales:", _IMAGE, _PDF], tool_call_id="c1", name="chart")
        )

        sent = _sent(llm, history)

        assert [m["role"] for m in sent] == ["user", "assistant", "tool", "user"]
        assert [part["type"] for part in sent[2]["content"]] == [
            "text",
            "image_url",
            "file",
        ]

    def test_gemini_audio_moves_to_a_user_message_instead_of_being_dropped(self):
        history = _history(ToolMessage(_AUDIO, tool_call_id="c1", name="clip"))

        sent = _sent(GeminiLLM("gemini-2.5-flash"), history)

        assert sent[2]["content"] == "[audio attached below]"
        assert sent[3]["content"][-1]["type"] == "input_audio"

    @pytest.mark.parametrize(
        ("llm", "media", "label"),
        [
            (AnthropicLLM("claude-sonnet-4-6"), _AUDIO, "audio"),
            (OpenAILLM("gpt-4o"), _AUDIO, "audio"),
            (OpenAILLM("o3-mini"), _IMAGE, "chart.png"),
            (OpenAILLM("gpt-3.5-turbo"), _PDF, "report.pdf"),
        ],
    )
    def test_tool_media_a_model_cannot_take_becomes_a_note(self, llm, media, label):
        history = _history(
            ToolMessage(["Here:", media], tool_call_id="c1", name="clip")
        )

        sent = _sent(llm, history)

        assert [m["role"] for m in sent] == ["user", "assistant", "tool", "user"]
        assert sent[2]["content"] == (
            f"Here:\n[{label} not shown: this model does not accept "
            f"{media.modality} input]"
        )

    def test_a_model_that_takes_audio_is_sent_a_tools_audio(self):
        history = _history(ToolMessage(_AUDIO, tool_call_id="c1", name="clip"))

        sent = _sent(OpenAILLM("gpt-audio"), history)

        assert sent[3]["content"][-1]["type"] == "input_audio"

    def test_a_model_missing_from_the_catalog_is_sent_tool_media(self):
        llm = AzureAILLM("azure/my-own-deployment")
        history = _history(ToolMessage(_IMAGE, tool_call_id="c1", name="chart"))

        assert _sent(llm, history)[3]["content"][-1]["type"] == "image_url"

    def test_a_users_attachment_a_model_cannot_take_still_raises(self):
        with pytest.raises(AttachmentNotSupportedError):
            _sent(
                AnthropicLLM("claude-sonnet-4-6"),
                MessageHistory([UserMessage(["Listen.", _AUDIO])]),
            )
