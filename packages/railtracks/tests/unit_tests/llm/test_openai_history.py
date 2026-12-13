import json
from copy import deepcopy

import pytest
from pydantic import BaseModel
from railtracks.built_nodes.llm.response import StringResponse
from railtracks.llm import (
    AssistantMessage,
    MessageHistory,
    Response,
    ToolCall,
    ToolMessage,
    UserMessage,
)


def call(identifier="a", name="weather", arguments='{"city":"上海"}'):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_round_trip_parallel_calls_and_out_of_order_results():
    transcript = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "name": "Pat", "content": "Weather and time?"},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [call(), call("b", "time", '{ "options": [true, null] }')],
        },
        {"role": "tool", "tool_call_id": "b", "content": "12:00"},
        {"role": "tool", "tool_call_id": "a", "content": "Sunny"},
        {"role": "assistant", "content": "Sunny at noon."},
    ]
    history = MessageHistory.from_openai(deepcopy(transcript))
    assert history[2].text == "Checking."
    assert history[2].tool_calls[0].arguments == {"city": "上海"}
    assert history[2].tool_calls[1].arguments == {"options": [True, None]}
    assert isinstance(history[3], ToolMessage)
    assert [msg.name for msg in history[3:5]] == ["time", "weather"]
    result = StringResponse(history[-1].text, history)
    assert [(tc.name, msg.text) for tc, msg in result.tool_invocations] == [
        ("weather", "Sunny"),
        ("time", "12:00"),
    ]
    assert json.loads(json.dumps(result.to_openai())) == transcript
    assert history.to_openai() == transcript


@pytest.mark.parametrize("fields", [{}, {"content": None}, {"content": ""}])
def test_single_assistant_response(fields):
    wire = {"role": "assistant", **fields, "tool_calls": [call()]}
    response = Response.from_openai(wire)
    assert response.message.tool_calls[0].identifier == "a"
    assert response.text == ""
    assert response.to_openai() == wire


def test_native_history_and_edited_arguments():
    history = MessageHistory(
        [
            AssistantMessage(
                ToolCall(identifier="a", name="weather", arguments={"x": 1})
            ),
            ToolMessage("sunny", tool_call_id="a", name="weather"),
        ]
    )
    wire = history.to_openai()
    assert wire[0]["content"] is None
    assert json.loads(wire[0]["tool_calls"][0]["function"]["arguments"]) == {"x": 1}
    restored = MessageHistory.from_openai(wire)
    assert restored[1].name == "weather"
    restored[0].content[0].arguments["x"] = 2
    assert json.loads(
        restored.to_openai()[0]["tool_calls"][0]["function"]["arguments"]
    ) == {"x": 2}


def test_content_parts_and_independent_copies():
    wire = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Before"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.org/a.png", "detail": "low"},
                },
                {"type": "text", "text": "After"},
            ],
        }
    ]
    history = MessageHistory.from_openai(wire)
    assert isinstance(history[0], UserMessage)
    assert history[0].attachments[0].url == "https://example.org/a.png"
    exported = history.to_openai()
    assert exported == wire
    exported[0]["content"][1]["image_url"]["detail"] = "high"
    assert history.to_openai() == wire
    assert (
        MessageHistory.from_openai(
            [{"role": "user", "content": wire[0]["content"][:1]}]
        ).to_openai()[0]["content"]
        == wire[0]["content"][:1]
    )


def test_structured_output_is_json_text():
    class Answer(BaseModel):
        value: int

    response = Response(AssistantMessage(Answer(value=42)))
    assert json.loads(response.to_openai()["content"]) == {"value": 42}


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "tool_calls": [call(arguments="not json")]},
        {"role": "assistant", "tool_calls": [call(arguments="[]")]},
        {"role": "assistant", "tool_calls": [{"type": "function"}]},
        {"role": "assistant", "tool_calls": [{"type": "custom"}]},
        {"role": "tool", "content": "missing id"},
        {"role": "tool", "tool_call_id": "unknown", "content": "missing name"},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "./README.md"}}],
        },
        {"role": "user", "content": "hello", "tool_calls": [call()]},
        {"role": "unknown", "content": "hello"},
    ],
)
def test_invalid_messages_fail_with_index(message):
    with pytest.raises(ValueError, match=r"messages\[0\]"):
        MessageHistory.from_openai([message])


def test_response_requires_assistant():
    with pytest.raises(ValueError, match="assistant"):
        Response.from_openai({"role": "user", "content": "hello"})


def test_reused_ids_do_not_cross_turns():
    transcript = [
        {"role": "assistant", "tool_calls": [call(), call(name="clock")]},
        {"role": "tool", "tool_call_id": "a", "content": "sunny"},
        {"role": "tool", "tool_call_id": "a", "content": "noon"},
        {"role": "assistant", "tool_calls": [call(name="date")]},
        {"role": "tool", "tool_call_id": "a", "content": "Monday"},
    ]
    history = MessageHistory.from_openai(transcript)
    assert [m.name for m in history if isinstance(m, ToolMessage)] == [
        "weather",
        "clock",
        "date",
    ]
    assert history.to_openai() == transcript


def test_inline_media_parts():
    parts = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
        {"type": "input_audio", "input_audio": {"format": "wav", "data": "Yg=="}},
        {
            "type": "file",
            "file": {
                "filename": "notes.txt",
                "file_data": "data:text/plain;base64,Yw==",
            },
        },
    ]
    transcript = [{"role": "user", "content": parts}]
    history = MessageHistory.from_openai(transcript)
    assert [a.data for a in history[0].attachments] == [b"a", b"b", b"c"]
    assert history.to_openai() == transcript


def test_metadata_survives_rebuild_without_reintroducing_calls():
    wire = {
        "role": "assistant",
        "content": "checking",
        "tool_calls": [call()],
        "reasoning_content": "reason",
        "thinking_blocks": [{"type": "thinking"}],
    }
    response = Response.from_openai(wire)
    assert response.reasoning == "reason"
    rebuilt = AssistantMessage("updated").copy_metadata_from(response.message)
    assert Response(rebuilt).to_openai() == {
        "role": "assistant",
        "content": "updated",
        "reasoning_content": "reason",
        "thinking_blocks": [{"type": "thinking"}],
    }
