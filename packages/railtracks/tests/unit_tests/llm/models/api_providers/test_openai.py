import json
import logging

import httpx
import pytest
from railtracks.llm import (
    Attachment,
    AttachmentNotSupportedError,
    MessageHistory,
    OpenAILLM,
    Tool,
    UserMessage,
)
from railtracks.llm.models._model_exception_base import UnsupportedHyperparameterError

RESPONSES = "/v1/responses"
CHAT = "/v1/chat/completions"


def _add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: The first integer.
        b: The second integer.
    """
    return a + b


@pytest.fixture
def send(monkeypatch):
    """Make one call with a model and return the path and body litellm sends."""
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    sent: list[tuple[str, dict]] = []

    def _capture(self, request: httpx.Request) -> httpx.Response:
        sent.append((request.url.path, json.loads(request.read())))
        return httpx.Response(400, json={"error": {"message": "x"}}, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _capture)

    def _send(model: OpenAILLM, *, tools: bool = False) -> tuple[str, dict]:
        history = MessageHistory([UserMessage("hi")])
        with pytest.raises(Exception):
            if tools:
                model.chat_with_tools(history, [Tool.from_function(_add)])
            else:
                model.chat(history)
        return sent[-1]

    return _send


def test_llm_correct_init():
    """
    Test that OpenAI initializes correctly with a valid model name.
    """
    model = OpenAILLM("gpt-4o")
    assert model is not None


def test_sends_audio_and_rejects_video():
    model = OpenAILLM("gpt-4o")
    audio = UserMessage(
        "Transcribe.", attachment=Attachment.from_bytes(b"wav", mime_type="audio/wav")
    )
    video = UserMessage(
        "Describe.", attachment=Attachment("https://example.com/clip.mp4")
    )

    assert model._to_litellm_message(audio)["content"][1]["type"] == "input_audio"
    with pytest.raises(AttachmentNotSupportedError, match="not video"):
        model._to_litellm_message(video)


@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("model_name", ["gpt-4o", "o3", "gpt-5.6-sol", "gpt-6-luna"])
def test_calls_go_to_responses_unstored_with_reasoning_untouched(
    send, model_name, tools
):
    path, body = send(OpenAILLM(model_name), tools=tools)

    assert path == RESPONSES
    assert body["model"] == model_name
    assert body["store"] is False
    assert "reasoning" not in body


def test_explicit_settings_reach_responses(send):
    _, body = send(OpenAILLM("gpt-6-luna", reasoning_effort="low", store=True))

    assert body["store"] is True
    assert body["reasoning"]["effort"] == "low"


@pytest.mark.parametrize(
    ("model_name", "options"),
    [
        ("gpt-4o", {"endpoint": "chat_completions"}),
        ("gpt-4o", {"api_base": "https://gateway.example.com/v1"}),
        ("gpt-4o", {"seed": 1}),
        ("gpt-4o", {"frequency_penalty": 0.5}),
        ("gpt-audio-1.5", {}),
        ("gpt-4o-search-preview", {}),
    ],
)
def test_calls_that_need_chat_completions_stay_there(send, model_name, options):
    path, body = send(OpenAILLM(model_name, **options))

    assert path == CHAT
    assert "store" not in body


def test_base_url_from_the_environment_counts_as_custom(send, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example.com/v1")

    assert send(OpenAILLM("gpt-4o"))[0] == CHAT


@pytest.mark.parametrize(
    "options",
    [
        {"api_base": "https://eu.api.openai.com/v1"},
        {"api_base": "https://gateway.example.com/v1", "endpoint": "responses"},
    ],
)
def test_openai_hosts_and_opted_in_gateways_use_responses(send, options):
    assert send(OpenAILLM("gpt-4o", **options))[0] == RESPONSES


def test_tools_on_chat_completions_turn_reasoning_off(send):
    """OpenAI rejects function tools with reasoning on this endpoint."""
    model = OpenAILLM("gpt-5.6-sol", endpoint="chat_completions")
    path, body = send(model, tools=True)

    assert path == CHAT
    assert body["reasoning_effort"] == "none"


def test_chat_only_setting_warns_by_default_and_fails_on_responses(caplog):
    with caplog.at_level(logging.WARNING, logger="RT.openai"):
        OpenAILLM("gpt-4o", seed=1)
    assert "does not support seed" in caplog.text

    with pytest.raises(UnsupportedHyperparameterError, match="seed"):
        OpenAILLM("gpt-4o", seed=1, endpoint="responses")


def test_model_name_has_no_routing_prefix():
    assert OpenAILLM("gpt-4o").model_name() == "openai/gpt-4o"
