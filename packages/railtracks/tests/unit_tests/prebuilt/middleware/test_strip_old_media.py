from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel
from railtracks.built_nodes.llm import model_invoker
from railtracks.llm import (
    AssistantMessage,
    Attachment,
    MessageHistory,
    Response,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from railtracks.prebuilt.middleware import StripOldMedia


@pytest.fixture
def image():
    return Attachment.from_bytes(b"image bytes", "image/png", filename="chart.png")


async def test_counts_user_turns_not_tool_round_trips(image):
    audio = Attachment.from_bytes(b"sound", "audio/wav")
    tool_call = ToolCall(identifier="c1", name="plot", arguments={"x": 1})
    assistant = AssistantMessage(["Plot", image, tool_call])
    assistant.reasoning_content = "trend"
    assistant.raw_litellm_message = {"signature": "abc"}
    tool = ToolMessage([audio, "done", image], tool_call_id="c1", name="plot")
    history = MessageHistory(
        [
            SystemMessage("Be concise."),
            UserMessage(["Before", image, "after"]),
            assistant,
            tool,
            UserMessage(["Again", image]),
            AssistantMessage(tool_call),
            ToolMessage(image, tool_call_id="c1", name="plot"),
            UserMessage("Explain."),
        ]
    )
    schema, tools = Mock(), [Mock()]
    call = AsyncMock(return_value=Response(AssistantMessage("ok")))

    result = await StripOldMedia(keep_last_turns=2)._middleware_fn(
        call, history, schema, tools
    )

    request = call.await_args.args[0]
    call.assert_awaited_once_with(request, schema, tools)
    assert result is call.return_value
    assert isinstance(request, MessageHistory)
    assert request is not history
    assert request[0] is history[0]
    placeholder = "[image: chart.png, removed from context]"
    assert request[1].content == ["Before", placeholder, "after"]
    assert request[2].content == ["Plot", placeholder, tool_call]
    assert request[2].reasoning_content == "trend"
    assert request[2].raw_litellm_message == {"signature": "abc"}
    assert request[3].content == ["[audio removed from context]", "done", placeholder]
    assert (request[3].tool_call_id, request[3].name) == ("c1", "plot")
    assert request[4:] == history[4:]
    assert history[1].content == ["Before", image, "after"]
    assert assistant.content == ["Plot", image, tool_call]
    assert tool.content == [audio, "done", image]


@pytest.mark.parametrize("name", ["private/chart.png", "{user_name}.png", "x" * 100])
async def test_omits_paths_templates_and_long_names_from_placeholders(name):
    image = Attachment.from_bytes(b"image", "image/png", filename=name)
    call = AsyncMock()
    history = MessageHistory([UserMessage(image)])

    await StripOldMedia(0)._middleware_fn(call, history, None, None)

    assert call.await_args.args[0][0].content == ["[image removed from context]"]


async def test_filters_modalities_and_does_not_expose_a_signed_url(image):
    video = Attachment.from_url(
        "https://example.org/clip.mp4?signature=secret", mime_type="video/mp4"
    )
    pdf = Attachment.from_bytes(b"report", "application/pdf")
    history = MessageHistory([UserMessage([video, "See", image, pdf])])
    selected = ["video", "document"]
    strip = StripOldMedia(keep_last_turns=0, modalities=selected)
    selected.clear()
    call = AsyncMock()

    await strip._middleware_fn(call, history, None, None)

    assert call.await_args.args[0][0].content == [
        "[video: clip.mp4, removed from context]",
        "See",
        image,
        "[document removed from context]",
    ]
    assert history[0].attachments == [video, image, pdf]


@pytest.mark.parametrize(
    "keep, modalities", [(1, None), (5, None), (0, []), (0, ["audio"])]
)
async def test_leaves_non_matching_history_alone(image, keep, modalities):
    class Answer(BaseModel):
        count: int

    history = MessageHistory([UserMessage(image), AssistantMessage(Answer(count=1))])
    call = AsyncMock()

    await StripOldMedia(keep, modalities=modalities)._middleware_fn(
        call, history, None, None
    )

    assert call.await_args.args[0] == history


async def test_observation_sees_the_same_sliding_window_as_the_model(
    image, monkeypatch
):
    emit = AsyncMock()
    monkeypatch.setattr(model_invoker, "emit", emit)
    model = Mock(id="offline")
    model.chat.return_value = Response(AssistantMessage("ok"))
    invoker = model_invoker.ModelInvoker.create_with_llm_observe(
        lambda: model, [StripOldMedia(keep_last_turns=1)]
    )
    history = MessageHistory([UserMessage(image)])
    await invoker.invoke(history)
    assert model.chat.call_args.args[0][0].attachments == [image]

    history.extend([AssistantMessage("ok"), UserMessage("Next")])
    await invoker.invoke(history)

    sent = model.chat.call_args.args[0]
    observed = [
        args.args[0].message_input
        for args in emit.await_args_list
        if isinstance(args.args[0], model_invoker.LLMInvocationEvent)
    ]
    assert observed[0][0].attachments == [image]
    assert (
        observed[1][0].content
        == sent[0].content
        == ["[image: chart.png, removed from context]"]
    )
    assert history[0].attachments == [image]


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_rejects_invalid_turn_count(value):
    with pytest.raises(ValueError, match="keep_last_turns"):
        StripOldMedia(keep_last_turns=value)


@pytest.mark.parametrize("modalities", [["unknown"], "video"])
def test_rejects_invalid_modalities(modalities):
    with pytest.raises(ValueError, match="modalities"):
        StripOldMedia(1, modalities=modalities)
