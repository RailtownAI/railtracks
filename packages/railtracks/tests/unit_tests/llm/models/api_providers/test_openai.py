import json
import logging

import httpx
import pytest
from openai import OpenAI
from railtracks.llm import (
    Attachment,
    AttachmentNotSupportedError,
    MessageHistory,
    OpenAILLM,
    Tool,
    ToolMessage,
    UserMessage,
)
from railtracks.llm._exceptions import ProviderRateLimitError
from railtracks.llm.models._model_exception_base import UnsupportedHyperparameterError
from railtracks.llm.models.api_providers._openai_compatable_provider_wrapper import (
    OpenAICompatibleProvider,
)
from railtracks.llm.retries import FixedRetry, RetryError

RESPONSES = "/v1/responses"
CHAT = "/v1/chat/completions"
GATEWAY = "https://gateway.example.com/v1"


def _add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: The first integer.
        b: The second integer.
    """
    return a + b


_TEXT_OUTPUT = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
}


def _responses_body(output: list[dict]) -> dict:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "test-model",
        "status": "completed",
        "output": output,
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


_CHAT_BODY = {
    "id": "chat_1",
    "object": "chat.completion",
    "created": 1,
    "model": "test-model",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


class _Wire:
    """A stand-in for OpenAI's servers that records each request."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[httpx.Response] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        if self.replies:
            reply = self.replies.pop(0)
        elif request.url.path == RESPONSES:
            reply = httpx.Response(200, json=_responses_body([_TEXT_OUTPUT]))
        else:
            reply = httpx.Response(200, json=_CHAT_BODY)
        reply.request = request
        return reply

    def send(self, model: OpenAILLM, *, tools: bool = False) -> tuple[str, dict]:
        """Make one successful call and return the path and body that were sent."""
        history = MessageHistory([UserMessage("hi")])
        if tools:
            response = model.chat_with_tools(history, [Tool.from_function(_add)])
        else:
            response = model.chat(history)
        assert response.message.text == "ok"
        assert response.message_info.input_tokens == 3
        return self.requests[-1].url.path, json.loads(self.requests[-1].content)


@pytest.fixture
def wire(monkeypatch):
    for name in (
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_ORGANIZATION",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("time.sleep", lambda _: None)
    server = _Wire()
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda _, request: server.handle(request)
    )
    return server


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
    wire, model_name, tools
):
    path, body = wire.send(OpenAILLM(model_name), tools=tools)

    assert path == RESPONSES
    assert body["model"] == model_name
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]
    assert "reasoning" not in body


def test_explicit_settings_reach_responses(wire):
    _, body = wire.send(OpenAILLM("gpt-6-luna", reasoning_effort="low", store=True))

    assert body["store"] is True
    assert "include" not in body
    assert body["reasoning"]["effort"] == "low"


@pytest.mark.parametrize(
    ("options", "sent"),
    [
        ({"endpoint": "chat_completions"}, {}),
        ({"seed": 1}, {"seed": 1}),
        ({"extra_body": {"seed": 1}}, {"seed": 1}),
        ({"frequency_penalty": 0.5}, {"frequency_penalty": 0.5}),
        ({"max_tokens": 1}, {"max_tokens": 1}),
    ],
)
def test_settings_responses_lacks_still_arrive_on_chat_completions(wire, options, sent):
    path, body = wire.send(OpenAILLM("gpt-4o", **options))

    assert path == CHAT
    assert body.items() >= sent.items()


@pytest.mark.parametrize("model_name", ["gpt-audio-1.5", "gpt-4o-search-preview"])
def test_audio_and_search_models_use_chat_completions(wire, model_name):
    assert wire.send(OpenAILLM(model_name))[0] == CHAT


def test_settings_changed_after_construction_are_routed(wire):
    model = OpenAILLM("gpt-4o")
    model.frequency_penalty = 0.8
    path, body = wire.send(model)
    assert (path, body["frequency_penalty"]) == (CHAT, 0.8)

    model.frequency_penalty = None
    assert wire.send(model)[0] == RESPONSES


@pytest.mark.parametrize("option", ["api_base", "base_url"])
def test_custom_servers_use_chat_completions(wire, option):
    path, _ = wire.send(OpenAILLM("gpt-4o", **{option: GATEWAY}))

    assert path == CHAT
    assert wire.requests[-1].url.host == "gateway.example.com"


def test_a_custom_client_keeps_its_server_and_key(wire):
    client = OpenAI(base_url=GATEWAY, api_key="gateway-key")
    wire.send(OpenAILLM("gpt-4o", client=client))

    assert wire.requests[-1].url.host == "gateway.example.com"
    assert wire.requests[-1].headers["authorization"] == "Bearer gateway-key"


def test_base_url_from_the_environment_counts_as_custom(wire, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", GATEWAY)

    assert wire.send(OpenAILLM("gpt-4o"))[0] == CHAT


@pytest.mark.parametrize(
    "options",
    [
        {"api_base": "https://eu.api.openai.com/v1"},
        {"api_base": GATEWAY, "endpoint": "responses"},
    ],
)
def test_openai_hosts_and_opted_in_gateways_use_responses(wire, options):
    assert wire.send(OpenAILLM("gpt-4o", **options))[0] == RESPONSES


def test_tools_on_chat_completions_turn_reasoning_off(wire):
    """OpenAI rejects function tools with reasoning on this endpoint."""
    model = OpenAILLM("gpt-5.6-sol", endpoint="chat_completions")
    path, body = wire.send(model, tools=True)

    assert path == CHAT
    assert body["reasoning_effort"] == "none"


def test_calls_litellm_moves_to_responses_are_not_stored(wire):
    model = OpenAILLM(
        "gpt-5.6-sol", endpoint="chat_completions", reasoning_effort="low"
    )
    path, body = wire.send(model, tools=True)

    assert path == RESPONSES
    assert body["store"] is False


def test_sampling_settings_survive_tool_calls(wire):
    _, body = wire.send(OpenAILLM("gpt-5.6-sol", temperature=0.2), tools=True)

    assert body["temperature"] == 0.2
    assert body["reasoning"]["effort"] == "none"


def test_organization_and_project_are_sent(wire, monkeypatch):
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-1")
    wire.send(OpenAILLM("gpt-4o", organization="org-1"))

    headers = wire.requests[-1].headers
    assert headers["openai-organization"] == "org-1"
    assert headers["openai-project"] == "proj-1"


@pytest.mark.parametrize(
    ("options", "tries"), [({}, 3), ({"max_retries": 1}, 2), ({"max_retries": 0}, 1)]
)
def test_rate_limits_are_retried(wire, options, tries):
    wire.replies = [httpx.Response(429, json={"error": {"message": "x"}})] * tries
    with pytest.raises(ProviderRateLimitError):
        wire.send(OpenAILLM("gpt-4o", **options))
    assert len(wire.requests) == tries

    wire.replies = [httpx.Response(429, json={"error": {"message": "x"}})] * (tries - 1)
    wire.send(OpenAILLM("gpt-4o", **options))


def test_a_configured_retry_approach_is_the_only_one(wire):
    wire.replies = [httpx.Response(429, json={"error": {"message": "x"}})] * 2
    with pytest.raises(RetryError):
        wire.send(OpenAILLM("gpt-4o", retry_approach=FixedRetry(2, delay=0)))

    assert len(wire.requests) == 2


def _history_with_reasoning(wire: _Wire, model: OpenAILLM) -> MessageHistory:
    """A history in which `model` reasoned and called a tool, ready for its next turn."""
    reasoning = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": "secret",
    }
    call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "_add",
        "arguments": '{"a": 1, "b": 2}',
        "status": "completed",
    }
    wire.replies = [httpx.Response(200, json=_responses_body([reasoning, call]))]
    history = MessageHistory([UserMessage("Add 1 and 2.")])
    message = model.chat_with_tools(history, [Tool.from_function(_add)]).message
    history.append(message)
    call_id = message.tool_calls[0].identifier
    history.append(ToolMessage("3", tool_call_id=call_id, name="_add"))
    return history


def test_tool_calls_and_encrypted_reasoning_are_replayed(wire):
    model = OpenAILLM("gpt-6-luna")
    model.chat(_history_with_reasoning(wire, model))

    sent = json.loads(wire.requests[-1].content)["input"]
    reasoning, call, output = sent[-3:]
    assert reasoning["encrypted_content"] == "secret"
    assert call["type"] == "function_call"
    assert output["type"] == "function_call_output"
    assert call["call_id"] == output["call_id"]


@pytest.mark.parametrize(
    "other",
    [
        lambda: OpenAILLM("gpt-4o"),
        lambda: OpenAILLM("gpt-6-luna", api_base=GATEWAY),
        lambda: OpenAICompatibleProvider(
            "gpt-6-luna", api_base=GATEWAY, api_key="gateway-key"
        ),
    ],
)
def test_reasoning_is_not_sent_to_another_model_or_server(wire, other):
    other().chat(_history_with_reasoning(wire, OpenAILLM("gpt-6-luna")))

    body = wire.requests[-1].content.decode()
    assert "Add 1 and 2." in body
    assert "secret" not in body


async def test_streamed_text_arrives_from_responses(wire):
    events = [
        {"type": "response.created", "response": _responses_body([])},
        *(
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": delta,
            }
            for delta in ("o", "k")
        ),
        {"type": "response.completed", "response": _responses_body([_TEXT_OUTPUT])},
    ]
    stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    wire.replies = [
        httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})
    ]
    history = MessageHistory([UserMessage("hi")])
    *deltas, final = [item async for item in OpenAILLM("gpt-4o").astream_chat(history)]

    assert wire.requests[-1].url.path == RESPONSES
    assert deltas == ["o", "k"]
    assert final.message.text == "ok"
    assert final.message_info.output_tokens == 2


def test_chat_only_setting_warns_once_and_fails_on_responses(wire, caplog):
    model = OpenAILLM("gpt-4o", seed=1)
    with caplog.at_level(logging.WARNING, logger="RT.openai"):
        wire.send(model)
        wire.send(model)
    assert caplog.text.count("does not support seed") == 1

    with pytest.raises(UnsupportedHyperparameterError, match="seed"):
        wire.send(OpenAILLM("gpt-4o", seed=1, endpoint="responses"))


@pytest.mark.parametrize(
    ("status", "headers", "tries"),
    [(502, {}, 2), (409, {}, 2), (429, {"x-should-retry": "false"}, 1), (400, {}, 1)],
)
def test_retries_follow_the_status_and_the_servers_advice(wire, status, headers, tries):
    wire.replies = [
        httpx.Response(status, json={"error": {"message": "x"}}, headers=headers)
    ]
    if tries == 1:
        with pytest.raises(Exception):
            wire.send(OpenAILLM("gpt-4o"))
    else:
        wire.send(OpenAILLM("gpt-4o"))
    assert len(wire.requests) == tries


def test_a_gateway_client_never_falls_back_to_openai(wire):
    client = OpenAI(base_url=GATEWAY, api_key="gateway-key")
    model = OpenAILLM("gpt-5.6-sol", client=client, reasoning_effort="low")

    with pytest.raises(UnsupportedHyperparameterError, match="client"):
        wire.send(model, tools=True)
    assert wire.requests == []


@pytest.mark.parametrize("option", ["headers", "extra_headers"])
def test_an_explicit_organization_header_wins(wire, option):
    headers = {"openai-organization": "org-2"}
    wire.send(OpenAILLM("gpt-4o", organization="org-1", **{option: headers}))

    sent = wire.requests[-1].headers.get_list("openai-organization")
    assert sent == ["org-2"]


def test_settings_nested_in_extra_body_reach_responses(wire):
    _, body = wire.send(OpenAILLM("gpt-4o", extra_body={"max_tokens": 50}))

    assert body["max_output_tokens"] == 50
    assert body["store"] is False


def test_constructor_options_cannot_replace_the_history(wire):
    _, body = wire.send(OpenAILLM("gpt-4o", messages=[], stream=True))

    assert "hi" in json.dumps(body["input"])


def test_model_name_has_no_routing_prefix(wire):
    class _Unprefixed(OpenAILLM):
        def full_model_name(self, model_name: str) -> str:
            return model_name

    assert OpenAILLM("gpt-4o").model_name() == "openai/gpt-4o"
    assert wire.send(_Unprefixed("gpt-4o"))[0] == RESPONSES
