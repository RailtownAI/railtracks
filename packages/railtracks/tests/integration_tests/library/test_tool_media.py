"""Integration tests: media a tool returns reaches the model (#1348)."""

from __future__ import annotations

from typing import Any

import pytest
import railtracks as rt
from railtracks.llm import AssistantMessage, Attachment, ToolCall, ToolMessage
from railtracks.llm.history import MessageHistory
from railtracks.llm.models.testing.echo import EchoLLM
from railtracks.llm.response import Response

_PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)
_IMAGE = Attachment.from_bytes(_PNG, filename="chart.png")


class _ToolThenAnswerLLM(EchoLLM):
    """Calls one tool on its first turn, then answers, recording every history it is sent."""

    def __init__(
        self, tool: str, reply: Any = "Done.", arguments: dict | None = None
    ) -> None:
        super().__init__()
        self.tool = tool
        self.reply = reply
        self.arguments = arguments or {}
        self.seen: list[MessageHistory] = []

    def _chat(self, messages: MessageHistory) -> Response:
        self.seen.append(messages)
        return Response(message=AssistantMessage(self.reply))

    def _chat_with_tools(self, messages: MessageHistory, tools) -> Response:
        self.seen.append(messages)
        if not any(isinstance(m, ToolMessage) for m in messages):
            call = ToolCall(identifier="c1", name=self.tool, arguments=self.arguments)
            return Response(message=AssistantMessage([call]))
        return Response(message=AssistantMessage(self.reply))


def _tool_result(llm: _ToolThenAnswerLLM) -> ToolMessage:
    message = llm.seen[-1][-1]
    assert isinstance(message, ToolMessage)
    return message


@pytest.mark.asyncio
async def test_a_tool_returning_an_attachment_hands_the_model_the_media():
    @rt.function_node
    def chart() -> Attachment:
        """Draw the sales chart."""
        return _IMAGE

    llm = _ToolThenAnswerLLM("chart")
    agent = rt.agent_node(name="analyst", llm=llm, tool_nodes=[chart])

    await rt.Flow("tool_attachment", agent).ainvoke("Show me the chart.")

    assert _tool_result(llm).content == [_IMAGE]


@pytest.mark.asyncio
async def test_a_tool_returning_text_and_attachments_keeps_their_order():
    @rt.function_node
    def chart() -> list[str | Attachment]:
        """Draw the sales chart with a caption."""
        return ["Sales by month:", _IMAGE]

    llm = _ToolThenAnswerLLM("chart")
    agent = rt.agent_node(name="analyst", llm=llm, tool_nodes=[chart])

    await rt.Flow("tool_parts", agent).ainvoke("Show me the chart.")

    assert _tool_result(llm).content == ["Sales by month:", _IMAGE]


@pytest.mark.asyncio
async def test_a_tool_returning_a_list_of_text_is_still_its_str():
    @rt.function_node
    def names() -> list:
        """List the team."""
        return ["Ada", "Grace"]

    llm = _ToolThenAnswerLLM("names")
    agent = rt.agent_node(name="lead", llm=llm, tool_nodes=[names])

    await rt.Flow("tool_text_list", agent).ainvoke("Who is on the team?")

    assert _tool_result(llm).content == ["['Ada', 'Grace']"]


@pytest.mark.asyncio
async def test_a_sub_agents_media_reaches_the_agent_that_called_it():
    painter_llm = _ToolThenAnswerLLM("unused", reply=["Here it is.", _IMAGE])
    painter = rt.agent_node(
        name="painter", llm=painter_llm, system_message="Paint what is asked."
    )
    llm = _ToolThenAnswerLLM("painter", arguments={"request": "A cat."})
    agent = rt.agent_node(name="director", llm=llm, tool_nodes=[painter])

    await rt.Flow("sub_agent_media", agent).ainvoke("Paint a cat.")

    assert _tool_result(llm).content == ["Here it is.", _IMAGE]
