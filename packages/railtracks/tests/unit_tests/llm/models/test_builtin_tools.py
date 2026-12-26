"""Tests for the built-in tools a provider runs during a model call (#1961).

The real litellm request path runs with only its HTTP post faked, so a change in
litellm's routing, request shape or pricing fails here.
"""

import json
from typing import get_args
from unittest.mock import patch

import httpx
import litellm
import pytest
import railtracks as rt
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.utils import ModelResponse
from railtracks.llm import MessageHistory, UserMessage
from railtracks.llm.builtin_tools import (
    SearchContextSize,
    UserLocation,
    WebSearch,
    to_provider_tool,
)
from railtracks.llm.models._model_exception_base import (
    BuiltInToolNotSupportedError,
    WebSearchDeclaredTwiceError,
    WebSearchOptionsNotSupportedError,
)
from railtracks.llm.tools import Parameter, Tool

_URL_CITATION = {
    "type": "url_citation",
    "url": "https://example.com/final",
    "title": "The final",
    "start_index": 0,
    "end_index": 5,
}
_SEARCH_RESULT_LOCATION = {
    "type": "web_search_result_location",
    "url": "https://example.com/final",
    "title": "The final",
    "cited_text": "Argentina",
}


def _openai_response(*, searched: bool = True, annotations: list | None = None) -> dict:
    """A Responses API reply, with the model's web search call when it made one."""
    search_call = [{"id": "ws_1", "type": "web_search_call", "status": "completed"}]
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": [
            *(search_call if searched else []),
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Argentina won.",
                        "annotations": (
                            [_URL_CITATION] if annotations is None else annotations
                        ),
                    }
                ],
            },
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }


def _anthropic_response() -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [
            {
                "type": "text",
                "text": "Argentina won.",
                "citations": [_SEARCH_RESULT_LOCATION],
            }
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "server_tool_use": {"web_search_requests": 2},
        },
    }


_ANTHROPIC_STREAM = [
    (
        "message_start",
        {
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            }
        },
    ),
    (
        "content_block_start",
        {"index": 0, "content_block": {"type": "text", "text": ""}},
    ),
    (
        "content_block_delta",
        {"index": 0, "delta": {"type": "text_delta", "text": "Argentina won."}},
    ),
    (
        "content_block_delta",
        {
            "index": 0,
            "delta": {"type": "citations_delta", "citation": _SEARCH_RESULT_LOCATION},
        },
    ),
    # The same source restated later in the turn must not be collected twice.
    (
        "content_block_delta",
        {
            "index": 0,
            "delta": {"type": "citations_delta", "citation": _SEARCH_RESULT_LOCATION},
        },
    ),
    ("content_block_stop", {"index": 0}),
    (
        "message_delta",
        {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
    ),
    ("message_stop", {}),
]


@pytest.fixture
def provider_call(monkeypatch):
    """Install a fake HTTP post replying with `payload`; returns the requests it records.

    A list payload is served as the provider's server-sent events, a dict as one reply.
    """

    def install(payload):
        requests: list[dict] = []

        def post(handler, url, **kwargs):
            # The Responses API is posted as a dict, Anthropic as a json string.
            sent = kwargs.get("json") or json.loads(kwargs["data"])
            requests.append({"url": url, "body": sent})
            request = httpx.Request("POST", url)
            if isinstance(payload, list):
                events = "".join(
                    f"event: {event}\ndata: {json.dumps({'type': event, **data})}\n\n"
                    for event, data in payload
                )
                return httpx.Response(
                    200,
                    request=request,
                    content=events.encode(),
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(200, request=request, json=payload)

        monkeypatch.setattr(HTTPHandler, "post", post)
        return requests

    return install


@pytest.fixture
def weather_tool() -> Tool:
    return Tool(
        name="get_weather",
        detail="Get the weather in a city.",
        parameters={
            Parameter(name="city", param_type="string", description="The city.")
        },
    )


def _ask(llm, tools=None) -> rt.llm.Response:
    history = MessageHistory([UserMessage("Who won the 2026 FIFA World Cup final?")])
    if tools is None:
        return llm.chat(history)
    return llm.chat_with_tools(history, tools)


def test_openai_offers_both_tools_on_the_responses_api(provider_call, weather_tool):
    requests = provider_call(_openai_response())
    llm = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test", builtin_tools=[WebSearch()])

    _ask(llm, [weather_tool])

    assert requests[0]["url"] == "https://api.openai.com/v1/responses"
    sent = requests[0]["body"]["tools"]
    assert [tool.get("name") or tool["type"] for tool in sent] == [
        "get_weather",
        "web_search",
    ]


def test_only_a_call_with_builtin_tools_is_routed_to_the_responses_api():
    """A model without built-in tools keeps whatever route railtracks sends it on."""
    plain = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test")
    searching = rt.llm.OpenAILLM(
        "gpt-6-luna", api_key="sk-test", builtin_tools=[WebSearch()]
    )

    assert plain._completion_model_name() == "openai/gpt-6-luna"
    assert searching._completion_model_name() == "openai/responses/gpt-6-luna"


def test_anthropic_offers_both_tools(provider_call, weather_tool):
    requests = provider_call(_anthropic_response())
    llm = rt.llm.AnthropicLLM(
        "claude-sonnet-4-5", api_key="sk-ant-test", builtin_tools=[WebSearch()]
    )

    _ask(llm, [weather_tool])

    assert requests[0]["url"] == "https://api.anthropic.com/v1/messages"
    sent = requests[0]["body"]["tools"]
    assert [tool["name"] for tool in sent] == ["get_weather", "web_search"]
    assert sent[1]["type"] == "web_search_20250305"


def test_builtin_tool_is_offered_without_any_function_tools(provider_call):
    requests = provider_call(_openai_response())
    llm = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test", builtin_tools=[WebSearch()])

    _ask(llm)

    assert requests[0]["body"]["tools"] == [{"type": "web_search"}]


def test_raw_tool_entry_is_sent_unchanged(provider_call):
    requests = provider_call(_openai_response())
    entry = {
        "type": "web_search",
        "filters": {"allowed_domains": ["docs.python.org"]},
    }
    llm = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test", builtin_tools=[entry])

    _ask(llm)

    assert requests[0]["body"]["tools"] == [entry]


@pytest.mark.parametrize(
    "tool,provider,expected",
    [
        (WebSearch(), "openai", {"type": "web_search"}),
        (
            WebSearch(
                search_context_size="high",
                user_location=UserLocation(country="CA", city="Vancouver"),
            ),
            "openai",
            {
                "type": "web_search",
                "search_context_size": "high",
                "user_location": {
                    "type": "approximate",
                    "city": "Vancouver",
                    "country": "CA",
                },
            },
        ),
        (
            WebSearch(),
            "anthropic",
            {"type": "web_search_20250305", "name": "web_search"},
        ),
        (
            WebSearch(
                search_context_size="low", user_location=UserLocation(region="BC")
            ),
            "anthropic",
            {
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": 1,
                "user_location": {"type": "approximate", "region": "BC"},
            },
        ),
        (WebSearch(), "vertex_ai", None),
    ],
)
def test_web_search_translation(tool, provider, expected):
    assert to_provider_tool(tool, provider) == expected


@pytest.mark.parametrize("size", get_args(SearchContextSize))
def test_every_search_context_size_becomes_anthropic_max_uses(size):
    translated = to_provider_tool(WebSearch(search_context_size=size), "anthropic")

    assert isinstance(translated["max_uses"], int)


def test_raw_entry_is_copied_rather_than_shared():
    entry = {"type": "code_interpreter"}
    translated = to_provider_tool(entry, "openai")
    translated["type"] = "something_else"
    assert entry == {"type": "code_interpreter"}


def test_provider_without_a_translation_is_rejected_on_creation():
    with pytest.raises(BuiltInToolNotSupportedError, match="does not translate"):
        rt.llm.GeminiLLM("gemini-2.5-flash", builtin_tools=[WebSearch()])


def test_model_litellm_says_cannot_search_is_rejected_on_creation(monkeypatch):
    monkeypatch.setattr(
        litellm, "get_model_info", lambda *a, **k: {"supports_web_search": False}
    )
    with pytest.raises(BuiltInToolNotSupportedError, match="cannot search the web"):
        rt.llm.OpenAILLM("gpt-6-luna", builtin_tools=[WebSearch()])


def test_web_search_options_on_a_model_that_drops_it_is_rejected():
    with pytest.raises(WebSearchOptionsNotSupportedError, match="builtin_tools"):
        rt.llm.OpenAILLM("gpt-6-luna", web_search_options={})


def test_web_search_options_is_left_alone_where_the_provider_takes_it():
    llm = rt.llm.AnthropicLLM("claude-sonnet-4-5", web_search_options={})
    assert llm._extra_completion_kwargs["web_search_options"] == {}


def test_a_web_search_asked_for_twice_is_rejected_on_creation(provider_call):
    """litellm would append its `web_search_options` tool beside the one we sent."""
    requests = provider_call(_anthropic_response())

    with pytest.raises(WebSearchDeclaredTwiceError, match="search_context_size"):
        rt.llm.AnthropicLLM(
            "claude-sonnet-4-5",
            api_key="sk-ant-test",
            builtin_tools=[WebSearch()],
            web_search_options={"search_context_size": "high"},
        )

    assert requests == []


def test_a_raw_tool_entry_beside_web_search_options_is_left_to_the_caller():
    """A raw entry is sent exactly as given, so railtracks does not police the pair."""
    llm = rt.llm.AnthropicLLM(
        "claude-sonnet-4-5",
        builtin_tools=[{"type": "web_search_20250305", "name": "web_search"}],
        web_search_options={"search_context_size": "high"},
    )

    assert llm._extra_completion_kwargs["web_search_options"] == {
        "search_context_size": "high"
    }


def test_citations_are_kept_from_a_buffered_openai_reply(provider_call):
    provider_call(_openai_response())
    llm = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test", builtin_tools=[WebSearch()])

    citations = _ask(llm).message.citations

    assert [(c.url, c.title) for c in citations] == [
        ("https://example.com/final", "The final")
    ]


def test_citations_are_kept_from_a_nested_url_citation():
    """Chat Completions nests the fields under an inner `url_citation`."""
    reply = ModelResponse(
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "content": "Argentina won.",
                    "annotations": [
                        {"type": "url_citation", "url_citation": _URL_CITATION}
                    ],
                },
                "finish_reason": "stop",
            }
        ]
    )
    llm = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test")

    with patch.object(litellm, "completion", return_value=reply):
        citations = _ask(llm).message.citations

    assert [c.url for c in citations] == ["https://example.com/final"]


def test_citations_are_kept_from_a_buffered_anthropic_reply(provider_call):
    provider_call(_anthropic_response())
    llm = rt.llm.AnthropicLLM(
        "claude-sonnet-4-5", api_key="sk-ant-test", builtin_tools=[WebSearch()]
    )

    citations = _ask(llm).message.citations

    assert [(c.url, c.cited_text) for c in citations] == [
        ("https://example.com/final", "Argentina")
    ]


def test_a_reply_without_a_search_has_no_citations(provider_call):
    provider_call(_openai_response(searched=False, annotations=[]))
    llm = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test", builtin_tools=[WebSearch()])

    assert _ask(llm).message.citations is None


async def test_citations_are_kept_on_a_streamed_reply(provider_call):
    provider_call(_ANTHROPIC_STREAM)
    llm = rt.llm.AnthropicLLM(
        "claude-sonnet-4-5", api_key="sk-ant-test", builtin_tools=[WebSearch()]
    )

    items = [
        item
        async for item in llm.astream_chat(
            MessageHistory([UserMessage("Who won the 2026 FIFA World Cup final?")])
        )
    ]

    assert [item for item in items if isinstance(item, str)] == ["Argentina won."]
    assert [c.url for c in items[-1].message.citations] == ["https://example.com/final"]


def test_citations_are_recorded_on_the_encoded_message(provider_call):
    provider_call(_openai_response())
    llm = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test", builtin_tools=[WebSearch()])

    encoded = _ask(llm).message.encode()

    assert encoded["citations"][0]["url"] == "https://example.com/final"


def test_search_cost_is_part_of_the_run_cost(provider_call):
    searched = provider_call(_openai_response())
    llm = rt.llm.OpenAILLM("gpt-6-luna", api_key="sk-test", builtin_tools=[WebSearch()])
    with_search = _ask(llm).message_info.total_cost
    searched.clear()

    provider_call(_openai_response(searched=False))
    without_search = _ask(llm).message_info.total_cost

    per_query = litellm.model_cost["gpt-6-luna"]["search_context_cost_per_query"]
    assert with_search - without_search == pytest.approx(
        per_query["search_context_size_medium"]
    )
