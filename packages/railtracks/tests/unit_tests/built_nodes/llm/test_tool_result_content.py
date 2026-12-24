"""#1348: what a tool returns becomes the content of its tool message."""

from __future__ import annotations

import pytest
from pydantic import BaseModel
from railtracks.built_nodes.llm.llm_helpers import tool_result_content
from railtracks.built_nodes.llm.response import StringResponse, StructuredResponse
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import Attachment

_IMAGE = Attachment.from_bytes(b"\x89PNG\r\n\x1a\n" + bytes(32), filename="chart.png")


class _Answer(BaseModel):
    value: int


@pytest.mark.parametrize(
    ("result", "content"),
    [
        (_IMAGE, [_IMAGE]),
        (["Sales:", _IMAGE], ["Sales:", _IMAGE]),
        ((_IMAGE, "Caption"), [_IMAGE, "Caption"]),
        ("18C", ["18C"]),
        (42, ["42"]),
        (None, ["None"]),
        (["Ada", "Grace"], ["['Ada', 'Grace']"]),
        ([], ["[]"]),
        ([_IMAGE, 3, None], [_IMAGE, "3", "None"]),
    ],
)
def test_tool_result_content(result, content):
    assert tool_result_content(result) == content


def test_an_agents_reply_with_media_passes_through():
    reply = StringResponse(["Here it is.", _IMAGE], MessageHistory())

    assert tool_result_content(reply) == ["Here it is.", _IMAGE]


def test_an_agents_text_reply_is_its_text():
    reply = StringResponse(["Line one.", "Line two."], MessageHistory())

    assert tool_result_content(reply) == [str(reply)]


def test_an_agents_structured_reply_is_its_str():
    reply = StructuredResponse(_Answer(value=3), MessageHistory())

    assert tool_result_content(reply) == [str(reply)]
