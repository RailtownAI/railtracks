import asyncio
import base64
import gc
import io
import logging
import threading
import wave
from json import JSONDecodeError
from typing import get_args
from unittest.mock import PropertyMock, patch

import litellm
import pytest
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    Delta,
    Function,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
)
from pydantic import BaseModel
from railtracks.llm import (
    AssistantMessage,
    Attachment,
    AttachmentNotSupportedError,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from railtracks.llm._exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    RetryError,
)
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import Message, Modality, Role
from railtracks.llm.models._litellm_wrapper import (
    LiteLLMWrapper,
    _parameters_to_json_schema,
    _pcm16_to_wav,
    _retrieve_worker_exception,
    _to_litellm_tool,
    classify_provider_error,
)
from railtracks.llm.models._model_exception_base import ModelError
from railtracks.llm.providers import ModelProvider
from railtracks.llm.response import MediaChunk, MessageInfo, Response
from railtracks.llm.retries import FixedRetry
from railtracks.llm.tools.tool import ToolCreationError


class _ConcreteLiteLLMWrapperForTest(LiteLLMWrapper):
    """Minimal concrete LiteLLMWrapper used to test that temperature is passed to litellm.completion."""

    @classmethod
    def model_gateway(cls):
        return ModelProvider.UNKNOWN

    def model_provider(self):
        return ModelProvider.UNKNOWN


class TestHelpers:
    # =================================== START _parameters_to_json_schema Tests ==================================
    # parameters_to_json_schema is guaranteed to get only a set of Parameter objects
    def test_parameters_to_json_schema_with_parameters_set(
        self, tool_with_parameters_set
    ):
        """
        Test _parameters_to_json_schema with a set of Parameter objects.
        """
        schema = _parameters_to_json_schema(tool_with_parameters_set.parameters)
        assert schema["type"] == "object"
        assert "properties" in schema
        assert "param1" in schema["properties"]
        assert schema["properties"]["param1"]["type"] == "string"
        assert schema["properties"]["param1"]["description"] == "A string parameter."
        assert "required" in schema
        assert "param1" in schema["required"]

    def test_parameters_to_json_schema_with_empty_set(self):
        schema = _parameters_to_json_schema(set())
        assert schema == {"type": "object", "properties": {}}

    def test_parameters_to_json_schema_invalid_input(self):
        """
        Test _parameters_to_json_schema with invalid input.
        """
        with pytest.raises(ToolCreationError):
            _parameters_to_json_schema(123)  # type: ignore

    # =================================== END _parameters_to_json_schema Tests ====================================

    # =================================== START _to_litellm_tool Tests ==================================
    def test_to_litellm_tool(self, tool):
        """
        Test _to_litellm_tool with a valid Tool instance.
        """
        litellm_tool = _to_litellm_tool(tool)
        assert litellm_tool["type"] == "function"
        assert "function" in litellm_tool
        assert litellm_tool["function"]["name"] == "example_tool"
        assert litellm_tool["function"]["description"] == "This is an example tool."
        assert "parameters" in litellm_tool["function"]

    # =================================== END _to_litellm_tool Tests ====================================

    # =================================== START _to_litellm_message Tests ==================================
    def test_to_litellm_message_user_message(self, mock_litellm_wrapper, user_message):
        """
        Test _to_litellm_message with a UserMessage instance.
        """
        wrapper = mock_litellm_wrapper()
        litellm_message = wrapper._to_litellm_message(user_message)
        assert litellm_message["role"] == "user"
        assert litellm_message["content"] == "This is a user message."

    def test_to_litellm_message_assistant_message(
        self, mock_litellm_wrapper, assistant_message
    ):
        """
        Test _to_litellm_message with an AssistantMessage instance.
        """
        wrapper = mock_litellm_wrapper()
        litellm_message = wrapper._to_litellm_message(assistant_message)
        assert litellm_message["role"] == "assistant"
        assert litellm_message["content"] == "This is an assistant message."

    def test_to_litellm_message_assistant_message_echoes_reasoning(
        self, mock_litellm_wrapper
    ):
        """#1431: reasoning/thinking set on an assistant message must be echoed back so
        signed thinking blocks survive the round-trip (Anthropic requires it), even on a
        plain (non-tool) assistant turn."""
        message = AssistantMessage(content="4")
        message.reasoning_content = "2 + 2 is 4"
        message.thinking_blocks = [
            {"type": "thinking", "thinking": "2 + 2", "signature": "sig-abc"}
        ]
        wrapper = mock_litellm_wrapper()
        litellm_message = wrapper._to_litellm_message(message)
        assert litellm_message["content"] == "4"
        assert litellm_message["reasoning_content"] == "2 + 2 is 4"
        assert litellm_message["thinking_blocks"] == [
            {"type": "thinking", "thinking": "2 + 2", "signature": "sig-abc"}
        ]

    def test_to_litellm_message_assistant_message_without_reasoning_omits_keys(
        self, mock_litellm_wrapper, assistant_message
    ):
        """No reasoning => no reasoning keys on the wire (defaults stay clean)."""
        wrapper = mock_litellm_wrapper()
        litellm_message = wrapper._to_litellm_message(assistant_message)
        assert "reasoning_content" not in litellm_message
        assert "thinking_blocks" not in litellm_message

    def test_to_litellm_message_tool_message(self, mock_litellm_wrapper, tool_message):
        """
        Test _to_litellm_message with a ToolMessage instance.
        """
        wrapper = mock_litellm_wrapper()
        litellm_message = wrapper._to_litellm_message(tool_message)
        assert litellm_message["role"] == "tool"
        assert litellm_message["name"] == "example_tool"
        assert litellm_message["tool_call_id"] == "123"
        assert litellm_message["content"] == "success"

    def test_to_litellm_message_tool_message_with_an_attachment(
        self, mock_litellm_wrapper
    ):
        """A tool result with an attachment is sent as ordered content blocks."""
        image = Attachment.from_bytes(b"\x89PNG\r\n\x1a\n" + bytes(16))
        message = ToolMessage(["Chart:", image], tool_call_id="123", name="plot")
        litellm_message = mock_litellm_wrapper()._to_litellm_message(message)
        assert litellm_message["tool_call_id"] == "123"
        assert [block["type"] for block in litellm_message["content"]] == [
            "text",
            "image_url",
        ]

    def test_to_litellm_message_system_message_is_a_string(self, mock_litellm_wrapper):
        message = SystemMessage(["Be brief.", "Answer in French."])
        litellm_message = mock_litellm_wrapper()._to_litellm_message(message)
        assert litellm_message == {
            "role": "system",
            "content": "Be brief.\nAnswer in French.",
        }

    def test_to_litellm_message_tool_call_list(self, mock_litellm_wrapper, tool_call):
        """
        Test _to_litellm_message with a list of ToolCall instances.
        """
        tool_calls = [tool_call]
        message = AssistantMessage(content=tool_calls)
        wrapper = mock_litellm_wrapper()
        litellm_message = wrapper._to_litellm_message(message)
        assert litellm_message["role"] == "assistant"
        assert len(litellm_message["tool_calls"]) == 1
        assert litellm_message["tool_calls"][0].function.name == "example_tool"

    def test_to_litellm_message_tool_call_list_with_text(
        self, mock_litellm_wrapper, tool_call
    ):
        """
        Test _to_litellm_message sends back the text that came with the tool calls.
        """
        message = AssistantMessage(["I will call example_tool for you.", tool_call])
        wrapper = mock_litellm_wrapper()
        litellm_message = wrapper._to_litellm_message(message)
        assert litellm_message["content"] == "I will call example_tool for you."
        assert len(litellm_message["tool_calls"]) == 1

    def test_to_litellm_message_user_message_with_attachments(
        self,
        mock_litellm_wrapper,
    ):
        """
        Test _to_litellm_message handles multimodal user messages with attachments.
        """
        wrapper = mock_litellm_wrapper()
        attachment_data_uri = "data:image/png;base64,iVBORw0KGgo="
        message = UserMessage(
            content="View this image.",
            attachment=[attachment_data_uri],
        )

        litellm_message = wrapper._to_litellm_message(message)

        assert litellm_message["role"] == "user"
        assert isinstance(litellm_message["content"], list)
        assert litellm_message["content"][0] == {
            "type": "text",
            "text": "View this image.",
        }
        assert litellm_message["content"][1] == {
            "type": "image_url",
            "image_url": {"url": attachment_data_uri},
        }

    def test_to_litellm_message_user_message_with_pdf_attachment(
        self,
        mock_litellm_wrapper,
    ):
        """
        PDF attachments must be serialized as a "file" content block, not "image_url".
        Data-URI PDFs have no source filename, so the block falls back to "attachment.pdf".
        """
        import base64 as _b64

        wrapper = mock_litellm_wrapper(model_name="gpt-4o")
        pdf_bytes = b"%PDF-1.4\n%fake pdf\n%%EOF"
        b64 = _b64.b64encode(pdf_bytes).decode("utf-8")
        data_uri = f"data:application/pdf;base64,{b64}"
        message = UserMessage(content="Summarize this.", attachment=[data_uri])

        litellm_message = wrapper._to_litellm_message(message)

        assert litellm_message["role"] == "user"
        assert isinstance(litellm_message["content"], list)
        assert litellm_message["content"][0] == {
            "type": "text",
            "text": "Summarize this.",
        }
        file_block = litellm_message["content"][1]
        assert file_block["type"] == "file"
        assert file_block["file"]["file_data"] == data_uri
        assert file_block["file"]["filename"] == "attachment.pdf"
        assert file_block["file"]["format"] == "application/pdf"

    def test_to_litellm_message_local_pdf_uses_source_filename(
        self,
        mock_litellm_wrapper,
        tmp_path,
    ):
        """
        Local PDF attachments should carry their on-disk filename through to the
        file block, not the data-URI fallback.
        """
        pdf_file = tmp_path / "report.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n%fake pdf\n%%EOF")

        wrapper = mock_litellm_wrapper(model_name="gpt-4o")
        message = UserMessage(content="Summarize this.", attachment=[str(pdf_file)])

        litellm_message = wrapper._to_litellm_message(message)

        file_block = litellm_message["content"][1]
        assert file_block["type"] == "file"
        assert file_block["file"]["filename"] == "report.pdf"
        assert file_block["file"]["file_data"].startswith(
            "data:application/pdf;base64,"
        )

    def test_to_litellm_message_pdf_attachment_rejected_for_unsupported_model(
        self,
        mock_litellm_wrapper,
    ):
        """
        Serializing a PDF attachment for a model that does not support PDF input
        must raise a clear ValueError naming the model, instead of letting the
        provider 400 later.
        """
        import base64 as _b64

        wrapper = mock_litellm_wrapper(model_name="gpt-3.5-turbo")
        pdf_bytes = b"%PDF-1.4\n%fake pdf\n%%EOF"
        b64 = _b64.b64encode(pdf_bytes).decode("utf-8")
        data_uri = f"data:application/pdf;base64,{b64}"
        message = UserMessage(content="Summarize this.", attachment=[data_uri])

        with pytest.raises(ValueError, match="does not support PDF attachments"):
            wrapper._to_litellm_message(message)

    def test_to_litellm_message_pdf_attachment_allowed_for_unroutable_model(
        self,
        mock_litellm_wrapper,
    ):
        """
        A custom deployment name (Azure Foundry etc.) that litellm can't identify
        must NOT be pre-rejected — the API is the source of truth for capability
        in that case. Regression for the AzureAILLM custom-deployment path.
        """
        import base64 as _b64

        wrapper = mock_litellm_wrapper(model_name="azure/my-custom-deployment")
        pdf_bytes = b"%PDF-1.4\n%fake pdf\n%%EOF"
        b64 = _b64.b64encode(pdf_bytes).decode("utf-8")
        data_uri = f"data:application/pdf;base64,{b64}"
        message = UserMessage(content="Summarize this.", attachment=[data_uri])

        litellm_message = wrapper._to_litellm_message(message)

        file_block = litellm_message["content"][1]
        assert file_block["type"] == "file"

    def test_to_litellm_message_attachment_from_bytes(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
        message = UserMessage("View this.", attachment=Attachment.from_bytes(png))

        image_block = wrapper._to_litellm_message(message)["content"][1]

        assert image_block == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAAAAAAAAA=="},
        }

    def test_to_litellm_message_encodes_each_attachment_once(
        self, mock_litellm_wrapper, monkeypatch
    ):
        """The whole history is re-sent each turn, so base64 is built once per part."""
        import base64 as _b64

        calls = []
        real_b64encode = _b64.b64encode

        def counting_b64encode(data):
            calls.append(len(data))
            return real_b64encode(data)

        monkeypatch.setattr(_b64, "b64encode", counting_b64encode)
        wrapper = mock_litellm_wrapper(model_name="gpt-4o")
        message = UserMessage(
            "Summarize.",
            attachment=Attachment.from_bytes(b"%PDF-1.7\n" + bytes(64)),
        )

        wrapper._to_litellm_message(message)

        assert len(calls) == 1

    @pytest.mark.parametrize(
        "attachment,part",
        [
            (
                Attachment.from_bytes(b"ID3\x04\x00", filename="call.mp3"),
                {
                    "type": "input_audio",
                    "input_audio": {"data": "SUQzBAA=", "format": "mp3"},
                },
            ),
            (
                Attachment.from_bytes(b"wav", mime_type="audio/x-wav"),
                {
                    "type": "input_audio",
                    "input_audio": {"data": "d2F2", "format": "wav"},
                },
            ),
            (
                Attachment.from_bytes(b"ogg", mime_type="audio/ogg"),
                {
                    "type": "input_audio",
                    "input_audio": {"data": "b2dn", "format": "ogg"},
                },
            ),
            (
                Attachment("https://example.com/call.mp3"),
                {
                    "type": "file",
                    "file": {
                        "file_data": "https://example.com/call.mp3",
                        "filename": "call.mp3",
                        "format": "audio/mpeg",
                    },
                },
            ),
            (
                Attachment("https://example.com/clip.mp4"),
                {
                    "type": "file",
                    "file": {
                        "file_data": "https://example.com/clip.mp4",
                        "filename": "clip.mp4",
                        "format": "video/mp4",
                    },
                },
            ),
            (
                Attachment.from_bytes(b"plain text", mime_type="text/plain"),
                {
                    "type": "file",
                    "file": {
                        "file_data": "data:text/plain;base64,cGxhaW4gdGV4dA==",
                        "filename": "attachment.txt",
                        "format": "text/plain",
                    },
                },
            ),
        ],
        ids=["audio", "audio_alias", "audio_other", "audio_url", "video_url", "file"],
    )
    def test_to_litellm_message_part_per_modality(
        self, mock_litellm_wrapper, monkeypatch, attachment, part
    ):
        wrapper = mock_litellm_wrapper()
        monkeypatch.setattr(
            wrapper, "_ACCEPTED_MODALITIES", frozenset(get_args(Modality))
        )
        message = UserMessage("Describe this.", attachment=attachment)

        assert wrapper._to_litellm_message(message)["content"][1] == part

    def test_to_litellm_message_rejects_modality_not_accepted(
        self, mock_litellm_wrapper
    ):
        """By default only images and PDFs are sent, as no route was checked for more."""
        wrapper = mock_litellm_wrapper()
        message = UserMessage(
            "Transcribe this.",
            attachment=Attachment.from_bytes(b"wav", mime_type="audio/wav"),
        )

        with (
            patch.object(
                Attachment, "base64", new_callable=PropertyMock
            ) as base64_payload,
            pytest.raises(
                AttachmentNotSupportedError, match="sends document, image .*not audio"
            ),
        ):
            wrapper._to_litellm_message(message)
        base64_payload.assert_not_called()

    def test_to_litellm_message_rejected_pdf_suggests_rendering(
        self, mock_litellm_wrapper, monkeypatch
    ):
        wrapper = mock_litellm_wrapper()
        monkeypatch.setattr(wrapper, "_ACCEPTED_MODALITIES", frozenset({"image"}))
        message = UserMessage(
            "Summarize.", attachment=Attachment.from_bytes(b"%PDF-1.7\n")
        )

        with pytest.raises(AttachmentNotSupportedError, match="Render the PDF pages"):
            wrapper._to_litellm_message(message)

    def test_to_litellm_message_structured_output_content(self, mock_litellm_wrapper):
        """
        A structured-output AssistantMessage (content is a parsed pydantic
        BaseModel, not a str) must be serialized to a JSON string, not passed
        through as a raw BaseModel instance -- litellm/the OpenAI SDK reject
        non-string content with a 400 when this message is fed back into a
        later completion call (e.g. manually-threaded multi-turn history).
        """

        class Reply(BaseModel):
            text: str
            wants_to_end: bool

        message = AssistantMessage(content=Reply(text="hi", wants_to_end=False))
        wrapper = mock_litellm_wrapper()
        litellm_message = wrapper._to_litellm_message(message)

        assert isinstance(litellm_message["content"], str)
        assert (
            litellm_message["content"]
            == Reply(text="hi", wants_to_end=False).model_dump_json()
        )

    # =================================== END _to_litellm_message Tests ====================================


# ================= BEGIN str/model_name (smoke) ==================
@pytest.mark.parametrize(
    "model_name, expected_str",
    [
        ("openai/gpt-3.5-turbo", "LiteLLMWrapper(provider=openai, name=gpt-3.5-turbo)"),
        ("mock-model", "LiteLLMWrapper(name=mock-model)"),
    ],
)
def test_litellm_wrapper_str(model_name, expected_str, mock_litellm_wrapper):
    wrapper = mock_litellm_wrapper(model_name=model_name)
    assert str(wrapper) == expected_str


def test_litellm_wrapper_model_name_property(mock_litellm_wrapper):
    wrapper = mock_litellm_wrapper(model_name="mock-model")
    assert wrapper.model_name() == "mock-model"


# ================= END str/model_name (smoke) ==================


# ================= START completion methods tests =========================
class TestCompletionMethods:
    @pytest.mark.parametrize(
        "method_name,is_async",
        [
            ("_chat", False),
            ("_achat", True),
        ],
        ids=["sync_chat", "async_chat"],
    )
    @pytest.mark.asyncio
    async def test_chat(
        self, mock_litellm_wrapper, message_history, method_name, is_async
    ):
        content = "Mocked response"
        wrapper = mock_litellm_wrapper(content=content)
        method = getattr(wrapper, method_name)

        if is_async:
            result = await method(message_history)
        else:
            result = method(message_history)

        assert isinstance(result, Response)
        assert isinstance(result.message, AssistantMessage)
        assert result.message.content == [content]

    @pytest.mark.parametrize(
        "method_name,is_async",
        [
            ("_structured", False),
            ("_astructured", True),
        ],
        ids=["sync_structured", "async_structured"],
    )
    @pytest.mark.asyncio
    async def test_structured(
        self, mock_litellm_wrapper, message_history, method_name, is_async
    ):
        class ExampleSchema(BaseModel):
            field: str

        wrapper = mock_litellm_wrapper(content='{"field": "VAL"}')
        method = getattr(wrapper, method_name)

        if is_async:
            result = await method(message_history, schema=ExampleSchema)
        else:
            result = method(message_history, schema=ExampleSchema)

        assert isinstance(result, Response)
        assert isinstance(result.message, AssistantMessage)
        assert isinstance(result.message.content, ExampleSchema)
        assert result.message.content.field == "VAL"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method_name,is_async",
        [
            ("_structured", False),
            ("_astructured", True),
        ],
        ids=["sync_structured", "async_structured"],
    )
    async def test_structured_schema_jsondecode_error(
        self, mock_litellm_wrapper, message_history, method_name, is_async
    ):
        class Schema(BaseModel):
            val: int

        with pytest.raises(JSONDecodeError):
            wrapper = mock_litellm_wrapper(content="Invalid JSON")
            method = getattr(wrapper, method_name)
            if is_async:
                await method(message_history, schema=Schema)
            else:
                method(message_history, schema=Schema)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method_name,is_async",
        [
            ("_structured", False),
            ("_astructured", True),
        ],
        ids=["sync_structured", "async_structured"],
    )
    async def test_structured_invalid_json_raises_model_error(
        self, mock_litellm_wrapper, message_history, method_name, is_async
    ):
        class Schema(BaseModel):
            val: int

        # The llm package raises its own ProviderError type; the node layer translates
        # it into LLMError at the llm_helpers boundary, not here.
        with pytest.raises(ModelError, match="Structured LLM call failed"):
            wrapper = mock_litellm_wrapper(
                content='{"field": "VAL", "invalid": "json"}'
            )
            method = getattr(wrapper, method_name)
            if is_async:
                await method(message_history, schema=Schema)
            else:
                method(message_history, schema=Schema)

    @pytest.mark.parametrize(
        "method_name,is_async",
        [
            ("_chat_with_tools", False),
            ("_achat_with_tools", True),
        ],
        ids=[
            "sync_chat_with_tools",
            "async_chat_with_tools",
        ],
    )
    @pytest.mark.asyncio
    async def test_chat_with_tools(
        self, mock_litellm_wrapper, message_history, tool, method_name, is_async
    ):
        wrapper = mock_litellm_wrapper(
            content=None,
            tool_calls=[
                litellm.ChatCompletionMessageToolCall(
                    function=litellm.Function(arguments='{"foo": 1}', name="tool_x"),
                    id="id123",
                    type="function",
                )
            ],
        )

        method = getattr(wrapper, method_name)
        if is_async:
            result = await method(message_history, [tool])
        else:
            result = method(message_history, [tool])

        assert isinstance(result, Response)
        assert isinstance(result.message, AssistantMessage)
        calls = result.message.tool_calls
        assert calls[0].name == "tool_x"
        assert calls[0].arguments == {"foo": 1}
        assert calls[0].identifier == "id123"


# ================= START async streaming (sync bridge) tests =========================
class TestAsyncStreaming:
    """Exercise the per-call `astream_*` surface, which rides the synchronous
    `litellm.completion(stream=True)` bridged onto the event loop by `_bridge_sync_stream`.

    Streaming is requested per call via `astream_*`; there is no constructor-level stream
    flag."""

    @pytest.mark.asyncio
    async def test_astream_chat_yields_chunks_then_response(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper(content="Hello")

        chunks: list[str] = []
        final: Response | None = None
        async for item in wrapper.astream_chat(MessageHistory([UserMessage("hi")])):
            if isinstance(item, Response):
                final = item
            else:
                chunks.append(item)

        assert "".join(chunks) == "Hello"
        assert final is not None
        assert isinstance(final.message, AssistantMessage)
        assert final.message.text == "Hello"

    @pytest.mark.asyncio
    async def test_astream_structured_final_is_parsed(self, mock_litellm_wrapper):
        class ExampleSchema(BaseModel):
            field: str

        wrapper = mock_litellm_wrapper(content='{"field": "VAL"}')

        final: Response | None = None
        async for item in wrapper.astream_structured(
            MessageHistory([UserMessage("hi")]), schema=ExampleSchema
        ):
            if isinstance(item, Response):
                final = item

        assert final is not None
        assert isinstance(final.message.content, ExampleSchema)
        assert final.message.content.field == "VAL"

    @pytest.mark.asyncio
    async def test_astream_chat_early_break_is_clean(self, mock_litellm_wrapper):
        """Breaking out early must not raise or hang (the worker is signalled to stop and the
        underlying stream is closed on its own thread)."""
        wrapper = mock_litellm_wrapper(content="abcdef")

        got = None
        async for item in wrapper.astream_chat(MessageHistory([UserMessage("hi")])):
            if isinstance(item, str):
                got = item
                break

        assert got is not None

    @pytest.mark.asyncio
    async def test_astream_chat_with_tools_yields_final_tool_call_response(
        self, mock_litellm_wrapper
    ):
        """astream_chat_with_tools was previously untested -- the fixture already
        threads `tool_calls` into every streamed delta (mirroring the non-streamed
        `test_chat_with_tools` above), it just had no direct astream test."""
        wrapper = mock_litellm_wrapper(
            content=None,
            tool_calls=[
                litellm.ChatCompletionMessageToolCall(
                    function=litellm.Function(arguments='{"foo": 1}', name="tool_x"),
                    id="id123",
                    type="function",
                )
            ],
        )

        chunks: list[str] = []
        final: Response | None = None
        async for item in wrapper.astream_chat_with_tools(
            MessageHistory([UserMessage("hi")]), tools=[]
        ):
            if isinstance(item, Response):
                final = item
            else:
                chunks.append(item)

        assert final is not None
        assert isinstance(final.message, AssistantMessage)
        calls = final.message.tool_calls
        assert calls[0].name == "tool_x"
        assert calls[0].identifier == "id123"

    @pytest.mark.asyncio
    async def test_astream_chat_propagates_errors(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper(content="Hello")

        def _boom(*args, **kwargs):
            raise RuntimeError("stream open failed")

        with patch.object(wrapper, "_invoke", side_effect=_boom):
            with pytest.raises(RuntimeError, match="stream open failed"):
                async for _ in wrapper.astream_chat(
                    MessageHistory([UserMessage("hi")])
                ):
                    pass

    @pytest.mark.asyncio
    async def test_retrieve_worker_exception_ignores_cancellation(self):
        """A cancelled worker has nothing to retrieve.

        `Task.exception()` re-raises `CancelledError` rather than returning it, so calling it
        from a done-callback used to surface as an `Exception in callback` traceback on an
        otherwise successful run.
        """
        loop = asyncio.get_running_loop()
        reported: list[dict] = []
        loop.set_exception_handler(lambda _loop, context: reported.append(context))

        release = threading.Event()
        try:
            worker = asyncio.ensure_future(asyncio.to_thread(release.wait, 5))
            await asyncio.sleep(0)
            worker.cancel()
            worker.add_done_callback(_retrieve_worker_exception)
            await asyncio.sleep(0.05)

            assert worker.cancelled()
            assert reported == []
        finally:
            release.set()

    @pytest.mark.asyncio
    async def test_retrieve_worker_exception_still_retrieves_failures(self):
        """A genuine worker failure is still marked retrieved, so dropping the task does not
        log "exception was never retrieved"."""
        loop = asyncio.get_running_loop()
        reported: list[dict] = []
        loop.set_exception_handler(lambda _loop, context: reported.append(context))

        def _boom():
            raise RuntimeError("worker failed late")

        worker = asyncio.ensure_future(asyncio.to_thread(_boom))
        await asyncio.wait([worker])
        _retrieve_worker_exception(worker)

        del worker
        gc.collect()
        await asyncio.sleep(0.05)

        assert reported == []

    @pytest.mark.asyncio
    async def test_astream_abandoned_worker_cancellation_is_silent(
        self, mock_litellm_wrapper
    ):
        """Abandoning a stream mid-chunk parks the worker thread; when the loop later cancels
        its task (as `asyncio.run` does at shutdown) the bridge's cleanup must stay quiet."""
        wrapper = mock_litellm_wrapper(content="abc")
        loop = asyncio.get_running_loop()
        reported: list[dict] = []
        loop.set_exception_handler(lambda _loop, context: reported.append(context))

        release = threading.Event()

        def _make_stream():
            def _gen():
                yield "first"
                # Parked here while the consumer walks away, so the worker cannot observe the
                # stop signal and its task is still pending at cancellation time.
                release.wait(5)
                yield "second"

            return _gen()

        try:
            stream = wrapper._bridge_sync_stream(_make_stream)
            async for _ in stream:
                break
            await stream.aclose()

            current = asyncio.current_task()
            for task in asyncio.all_tasks():
                if task is not current:
                    task.cancel()
            await asyncio.sleep(0.05)

            assert reported == []
        finally:
            release.set()


# ================= END async streaming (sync bridge) tests =========================


# ================= START streamed delta accumulation tests =========================
def _delta_chunk(
    *,
    content=None,
    tool_calls=None,
    finish_reason=None,
    usage=None,
    reasoning_content=None,
    thinking_blocks=None,
):
    """A single `ModelResponseStream` shaped the way litellm hands them to the handler."""
    return ModelResponseStream(
        model="mock-model",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    content=content,
                    tool_calls=tool_calls,
                    reasoning_content=reasoning_content,
                    thinking_blocks=thinking_blocks,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def _tool_delta(*, index=0, call_id=None, name=None, arguments=None):
    return ChatCompletionDeltaToolCall(
        index=index,
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def _drain(wrapper, chunks, *, output_schema=None):
    """Run `_stream_handler_base` over `chunks`, returning (text_chunks, final Response)."""
    text, final = [], None
    for item in wrapper._stream_handler_base(iter(chunks), 0.0, output_schema):
        if isinstance(item, str):
            text.append(item)
        else:
            final = item
    return text, final


class TestStreamedToolCallAccumulation:
    """The tool-call delta handler has to cope with every shape providers stream in.

    These drive `_stream_handler_base` with hand-built deltas rather than a live call, so
    each provider's wire shape is pinned without any network request.
    """

    def test_fragmented_arguments_are_assembled(self, mock_litellm_wrapper):
        """OpenAI / Anthropic shape: id and name first, then argument fragments."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                tool_calls=[
                    _tool_delta(call_id="call_1", name="get_weather", arguments="")
                ]
            ),
            _delta_chunk(tool_calls=[_tool_delta(arguments='{"city"')]),
            _delta_chunk(tool_calls=[_tool_delta(arguments=': "Vancouver"}')]),
            _delta_chunk(finish_reason="tool_calls"),
        ]

        _, final = _drain(wrapper, chunks)

        calls = final.message.content
        assert [c.name for c in calls] == ["get_weather"]
        assert calls[0].arguments == {"city": "Vancouver"}

    def test_whole_call_in_opening_delta_keeps_its_arguments(
        self, mock_litellm_wrapper
    ):
        """Gemini shape: the entire call, arguments included, arrives in one delta.

        Regression test: the opening delta's arguments used to be discarded, so every
        Gemini tool call reached its tool node with an empty argument dict.
        """
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                tool_calls=[
                    _tool_delta(
                        call_id="call_1",
                        name="get_weather",
                        arguments='{"city": "Vancouver"}',
                    )
                ]
            ),
            _delta_chunk(finish_reason="tool_calls"),
        ]

        _, final = _drain(wrapper, chunks)

        assert final.message.content[0].arguments == {"city": "Vancouver"}

    def test_multiple_calls_in_one_delta_are_all_captured(self, mock_litellm_wrapper):
        """A provider batching parallel calls into a single delta must not lose all but
        the first: only `tool_calls[0]` used to be read."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                tool_calls=[
                    _tool_delta(
                        index=0,
                        call_id="call_1",
                        name="get_weather",
                        arguments='{"city": "Vancouver"}',
                    ),
                    _tool_delta(
                        index=1,
                        call_id="call_2",
                        name="get_weather",
                        arguments='{"city": "Toronto"}',
                    ),
                ]
            ),
            _delta_chunk(finish_reason="tool_calls"),
        ]

        _, final = _drain(wrapper, chunks)

        calls = final.message.content
        assert [c.identifier for c in calls] == ["call_1", "call_2"]
        assert [c.arguments["city"] for c in calls] == ["Vancouver", "Toronto"]

    def test_parallel_calls_streamed_on_separate_indices(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                tool_calls=[
                    _tool_delta(
                        index=0, call_id="call_1", name="get_weather", arguments=""
                    )
                ]
            ),
            _delta_chunk(
                tool_calls=[_tool_delta(index=0, arguments='{"city": "Vancouver"}')]
            ),
            _delta_chunk(
                tool_calls=[
                    _tool_delta(
                        index=1, call_id="call_2", name="get_weather", arguments=""
                    )
                ]
            ),
            _delta_chunk(
                tool_calls=[_tool_delta(index=1, arguments='{"city": "Toronto"}')]
            ),
            _delta_chunk(finish_reason="tool_calls"),
        ]

        _, final = _drain(wrapper, chunks)

        assert [c.arguments["city"] for c in final.message.content] == [
            "Vancouver",
            "Toronto",
        ]

    def test_reused_index_retires_the_earlier_call(self, mock_litellm_wrapper):
        """A second call announced on an index already in use used to overwrite, and so
        silently drop, the call already accumulated there."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                tool_calls=[
                    _tool_delta(
                        index=0,
                        call_id="call_1",
                        name="get_weather",
                        arguments='{"city": "Vancouver"}',
                    )
                ]
            ),
            _delta_chunk(
                tool_calls=[
                    _tool_delta(
                        index=0,
                        call_id="call_2",
                        name="get_weather",
                        arguments='{"city": "Toronto"}',
                    )
                ]
            ),
            _delta_chunk(finish_reason="tool_calls"),
        ]

        _, final = _drain(wrapper, chunks)

        calls = final.message.content
        assert [c.identifier for c in calls] == ["call_1", "call_2"]
        assert [c.arguments["city"] for c in calls] == ["Vancouver", "Toronto"]

    def test_truncated_turn_still_reports_its_tool_calls(self, mock_litellm_wrapper):
        """`finish_reason` is not always `stop`/`tool_calls`; a turn ended for any other
        reason must still surface the calls it completed."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                tool_calls=[
                    _tool_delta(
                        call_id="call_1",
                        name="get_weather",
                        arguments='{"city": "Vancouver"}',
                    )
                ]
            ),
            _delta_chunk(finish_reason="length"),
        ]

        _, final = _drain(wrapper, chunks)

        assert final.message.content[0].arguments == {"city": "Vancouver"}

    def test_stream_without_finish_reason_still_reports_tool_calls(
        self, mock_litellm_wrapper
    ):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                tool_calls=[
                    _tool_delta(
                        call_id="call_1",
                        name="get_weather",
                        arguments='{"city": "Vancouver"}',
                    )
                ]
            ),
        ]

        _, final = _drain(wrapper, chunks)

        assert final.message.content[0].arguments == {"city": "Vancouver"}

    def test_content_after_finish_reason_is_not_emitted(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content="he"),
            _delta_chunk(content="llo"),
            _delta_chunk(finish_reason="stop"),
            _delta_chunk(content=" ignored"),
        ]

        text, final = _drain(wrapper, chunks)

        assert text == ["he", "llo"]
        assert final.message.text == "hello"


class TestStreamedUsage:
    """Token counts and cost have to survive the streaming path, or every streamed agent
    turn reports nothing to the observability layer."""

    def test_usage_chunk_without_choices_is_read(self, mock_litellm_wrapper):
        """The trailing usage-only chunk carries no choices, so it can neither be indexed
        into nor skipped."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content="hi"),
            _delta_chunk(finish_reason="stop"),
            ModelResponseStream(
                model="mock-model",
                choices=[],
                usage=Usage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
            ),
        ]

        _, final = _drain(wrapper, chunks)

        assert final.message_info.input_tokens == 11
        assert final.message_info.output_tokens == 7

    def test_usage_on_the_finish_chunk_is_read(self, mock_litellm_wrapper):
        """Some providers attach usage to the `finish_reason` chunk rather than a
        trailing one, so its position must not be assumed."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content="hi"),
            _delta_chunk(
                finish_reason="stop",
                usage=Usage(prompt_tokens=3, completion_tokens=4, total_tokens=7),
            ),
        ]

        _, final = _drain(wrapper, chunks)

        assert final.message_info.input_tokens == 3
        assert final.message_info.output_tokens == 4

    def test_missing_usage_leaves_message_info_empty(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()

        _, final = _drain(
            wrapper, [_delta_chunk(content="hi"), _delta_chunk(finish_reason="stop")]
        )

        assert final.message_info.input_tokens is None
        assert final.message_info.output_tokens is None

    def test_cost_is_priced_from_usage_when_litellm_leaves_it_unset(self):
        """litellm only fills `response_cost` in for a buffered response, so a streamed
        call has to be priced from its usage chunk to report what a buffered one does."""
        usage_chunk = ModelResponseStream(
            model="gpt-4o",
            choices=[],
            usage=Usage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000),
        )

        info = LiteLLMWrapper.extract_message_info(
            usage_chunk, 0.0, requested_model="gpt-4o"
        )

        assert info.total_cost is not None
        assert info.total_cost > 0

    @pytest.mark.parametrize(
        "cache_usage",
        [
            {"prompt_tokens_details": {"cached_tokens": 900}},
            {"cache_read_input_tokens": 900},
        ],
        ids=["openai-compatible", "anthropic"],
    )
    def test_streamed_cached_input_tokens_are_priced_at_the_cache_rate(
        self, cache_usage
    ):
        """Provider-normalized cache details must reach the fallback calculator.

        OpenAI-compatible providers report cached tokens in ``prompt_tokens_details``;
        Anthropic reports ``cache_read_input_tokens``. ``Usage`` normalizes the latter
        into both shapes, matching the objects returned by litellm.
        """
        plain_response = ModelResponseStream(
            model="claude-sonnet-4-5-20250929",
            choices=[],
            usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
        )
        cached_response = ModelResponseStream(
            model="claude-sonnet-4-5-20250929",
            choices=[],
            usage=Usage(
                prompt_tokens=1000,
                completion_tokens=100,
                total_tokens=1100,
                **cache_usage,
            ),
        )

        plain_info = LiteLLMWrapper.extract_message_info(
            plain_response,
            0.0,
            requested_model="anthropic/claude-sonnet-4-5-20250929",
        )
        cached_info = LiteLLMWrapper.extract_message_info(
            cached_response,
            0.0,
            requested_model="anthropic/claude-sonnet-4-5-20250929",
        )

        assert plain_info.total_cost is not None
        assert cached_info.total_cost is not None
        assert cached_info.total_cost < plain_info.total_cost

    def test_buffered_response_uses_litellm_reported_cost(self):
        """Buffered responses should use LiteLLM's precomputed cost directly."""
        response = ModelResponse(
            model="claude-sonnet-4-5-20250929",
            choices=[],
            usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
        )
        response._hidden_params["response_cost"] = 0.00123

        with patch("litellm.completion_cost") as completion_cost:
            info = LiteLLMWrapper.extract_message_info(
                response,
                0.0,
                requested_model="anthropic/claude-sonnet-4-5-20250929",
            )

        completion_cost.assert_not_called()
        assert info.total_cost == pytest.approx(0.00123)

    def test_streamed_invocations_request_usage(self):
        """Anthropic and Gemini emit no usage on a stream unless it is asked for."""
        captured = {}

        def _fake_completion(**kwargs):
            captured.update(kwargs)
            return ModelResponse(
                choices=[{"message": {"content": "hi"}, "finish_reason": "stop"}]
            )

        wrapper = _ConcreteLiteLLMWrapperForTest(model_name="gpt-4o")
        with patch("litellm.completion", side_effect=_fake_completion):
            wrapper._invoke(MessageHistory([UserMessage("hi")]), stream=True)
        assert captured["stream_options"] == {"include_usage": True}

        captured.clear()
        with patch("litellm.completion", side_effect=_fake_completion):
            wrapper._invoke(MessageHistory([UserMessage("hi")]))
        assert "stream_options" not in captured

    def test_caller_supplied_stream_options_win(self):
        captured = {}

        def _fake_completion(**kwargs):
            captured.update(kwargs)
            return ModelResponse(
                choices=[{"message": {"content": "hi"}, "finish_reason": "stop"}]
            )

        wrapper = _ConcreteLiteLLMWrapperForTest(
            model_name="gpt-4o", stream_options={"include_usage": False}
        )
        with patch("litellm.completion", side_effect=_fake_completion):
            wrapper._invoke(MessageHistory([UserMessage("hi")]), stream=True)

        assert captured["stream_options"] == {"include_usage": False}


class TestSupportsStreamedToolCalling:
    """The per-model capability probe that replaced the hardcoded provider blacklist."""

    @pytest.mark.parametrize(
        "model_name",
        [
            "gpt-4o",
            "claude-sonnet-4-5-20250929",
            "gemini/gemini-2.5-flash",
        ],
    )
    def test_catalogued_streaming_tool_model_is_allowed(self, model_name):
        assert (
            _ConcreteLiteLLMWrapperForTest(
                model_name=model_name
            ).supports_streamed_tool_calling()
            is True
        )

    def test_uncatalogued_deployment_is_attempted(self):
        """A custom deployment name (Azure Foundry etc.) has no capability metadata, so
        the probes would report False for a perfectly capable deployment. Attempt it and
        let the API decide, as tool-calling and PDF support already do."""
        wrapper = _ConcreteLiteLLMWrapperForTest(
            model_name="azure/my-private-deployment"
        )

        assert wrapper.supports_streamed_tool_calling() is True

    def test_catalogued_model_without_tool_support_is_refused(self):
        wrapper = _ConcreteLiteLLMWrapperForTest(model_name="gpt-4o")
        with patch(
            "railtracks.llm.models._litellm_wrapper.litellm.supports_function_calling",
            return_value=False,
        ):
            assert wrapper.supports_streamed_tool_calling() is False

    # ================= END streamed delta accumulation tests =========================

    @pytest.mark.parametrize(
        "method_name,is_async",
        [
            ("_chat_with_tools", False),
            ("_achat_with_tools", True),
        ],
        ids=["sync_chat_with_tools", "async_chat_with_tools"],
    )
    @pytest.mark.asyncio
    async def test_chat_with_tools_keeps_text_returned_with_tool_calls(
        self, mock_litellm_wrapper, message_history, tool, method_name, is_async
    ):
        """
        Models often answer with prose and a tool call in the same message. The prose
        must survive alongside the tool calls instead of being dropped.
        """
        wrapper = mock_litellm_wrapper(
            content="I will call tool_x with foo=1.",
            tool_calls=[
                litellm.ChatCompletionMessageToolCall(
                    function=litellm.Function(arguments='{"foo": 1}', name="tool_x"),
                    id="id123",
                    type="function",
                )
            ],
        )

        method = getattr(wrapper, method_name)
        if is_async:
            result = await method(message_history, [tool])
        else:
            result = method(message_history, [tool])

        assert result.message.content[0] == "I will call tool_x with foo=1."
        assert result.message.content[1].name == "tool_x"
        assert result.message.text == "I will call tool_x with foo=1."

    def test_prepare_response_keeps_streamed_text_with_tool_calls(
        self, mock_litellm_wrapper, tool_call
    ):
        """
        The same applies to the streaming path, where the text arrives as content deltas.
        """
        wrapper = mock_litellm_wrapper()
        response = wrapper._prepare_response(
            accumulated_content="I will call example_tool for you.",
            tools=[tool_call],
            output_schema=None,
            message_info=MessageInfo(),
        )

        assert response.message.content == [
            "I will call example_tool for you.",
            tool_call,
        ]


def test_temperature_passed_to_litellm_completion(message_history):
    """Assert that when a LiteLLMWrapper is created with temperature, it is passed to litellm.completion."""
    with patch.object(litellm, "completion") as mock_completion:
        mock_completion.return_value = litellm.utils.ModelResponse(
            choices=[{"message": {"content": "ok"}}]
        )
        wrapper = _ConcreteLiteLLMWrapperForTest(
            model_name="test-model", temperature=0.5
        )
        wrapper.chat(message_history)
        mock_completion.assert_called_once()
        assert mock_completion.call_args.kwargs.get("temperature") == 0.5


@pytest.mark.asyncio
async def test_temperature_passed_through_async_chat(message_history):
    """The async surface (`achat`) runs the sync `litellm.completion` on a worker thread, so
    temperature must still reach litellm."""
    with patch.object(litellm, "completion") as mock_completion:
        mock_completion.return_value = litellm.utils.ModelResponse(
            choices=[{"message": {"content": "ok"}}]
        )
        wrapper = _ConcreteLiteLLMWrapperForTest(
            model_name="test-model", temperature=0.7
        )
        await wrapper.achat(message_history)
        mock_completion.assert_called_once()
        assert mock_completion.call_args.kwargs.get("temperature") == 0.7


# ================= END completion methods tests =========================

# ================= START common hyperparameter support tests =========================


@pytest.mark.parametrize(
    "kwarg_name,kwarg_value",
    [
        ("top_p", 0.9),
        ("max_tokens", 256),
        ("frequency_penalty", 0.3),
        ("presence_penalty", 0.2),
        ("reasoning_effort", "high"),
        ("service_tier", "FAST"),
        ("verbosity", "low"),
    ],
)
def test_common_hyperparameter_passed_to_litellm_completion(
    kwarg_name, kwarg_value, message_history
):
    """Assert that new common hyperparameters are threaded through to litellm.completion when set."""
    with patch.object(litellm, "completion") as mock_completion:
        mock_completion.return_value = litellm.utils.ModelResponse(
            choices=[{"message": {"content": "ok"}}]
        )
        wrapper = _ConcreteLiteLLMWrapperForTest(
            model_name="test-model", **{kwarg_name: kwarg_value}
        )
        wrapper.chat(message_history)
        mock_completion.assert_called_once()
        assert mock_completion.call_args.kwargs.get(kwarg_name) == kwarg_value


# ================= END common hyperparameter support tests =========================

# ================= START #1431 reasoning/thinking surfacing tests ===================

_THINKING_BLOCKS = [{"type": "thinking", "thinking": "2 + 2", "signature": "sig-abc"}]


def _model_response(*, content, finish_reason="stop", reasoning=False, tool_calls=None):
    """A non-streamed `ModelResponse`, optionally carrying reasoning on its message."""
    message = {
        "role": "assistant",
        "content": content,
        "tool_calls": tool_calls,
    }
    if reasoning:
        message["reasoning_content"] = "2 + 2 is 4"
        message["thinking_blocks"] = _THINKING_BLOCKS
    return ModelResponse(choices=[{"message": message, "finish_reason": finish_reason}])


class TestReasoningSurfacing:
    """#1431: reasoning/thinking the provider returns must surface on the assistant
    message (so it rides along in history and the run graph) and via `Response.reasoning`,
    across every response-building path, and stay None when the provider returns none."""

    def test_chat_handle_base_surfaces_reasoning(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content="4", reasoning=True)

        response = wrapper._chat_handle_base(raw, MessageInfo())

        assert response.reasoning == "2 + 2 is 4"
        assert response.message.reasoning_content == "2 + 2 is 4"
        assert response.message.thinking_blocks == _THINKING_BLOCKS

    def test_chat_handle_base_without_reasoning_is_none(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content="4", reasoning=False)

        response = wrapper._chat_handle_base(raw, MessageInfo())

        assert response.reasoning is None
        assert response.message.reasoning_content is None
        assert response.message.thinking_blocks is None

    def test_structured_handle_base_surfaces_reasoning(self, mock_litellm_wrapper):
        class Reply(BaseModel):
            answer: int

        wrapper = mock_litellm_wrapper()
        raw = _model_response(content='{"answer": 4}', reasoning=True)

        response = wrapper._structured_handle_base(raw, MessageInfo(), Reply)

        assert isinstance(response.message.content, Reply)
        assert response.message.reasoning_content == "2 + 2 is 4"
        assert response.message.thinking_blocks == _THINKING_BLOCKS

    def test_chat_with_tools_plain_reply_surfaces_reasoning(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content="4", reasoning=True)

        response = wrapper._chat_with_tools_handler_base(raw, MessageInfo())

        assert response.reasoning == "2 + 2 is 4"
        assert response.message.thinking_blocks == _THINKING_BLOCKS

    @pytest.mark.parametrize(
        "content,finish_reason,expected",
        [
            ("partial ans", "length", "partial ans"),
            (None, "length", None),
            ("", "length", None),
            (None, "content_filter", None),
        ],
        ids=["cut_off_with_text", "cut_off_none", "cut_off_empty", "filtered"],
    )
    def test_chat_with_tools_reply_without_calls_is_plain_content(
        self, mock_litellm_wrapper, content, finish_reason, expected
    ):
        """No tool calls means a plain reply whatever the finish_reason, never an empty
        tool-calling turn that the node cannot classify."""
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content=content, finish_reason=finish_reason)

        response = wrapper._chat_with_tools_handler_base(raw, MessageInfo())

        assert response.message.content == ([] if expected is None else [expected])
        assert response.message.tool_calls == []

    def test_chat_with_tools_tool_call_surfaces_reasoning(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(
            content=None,
            finish_reason="tool_calls",
            reasoning=True,
            tool_calls=[
                litellm.ChatCompletionMessageToolCall(
                    function=litellm.Function(arguments="{}", name="tool_x"),
                    id="id123",
                    type="function",
                )
            ],
        )

        response = wrapper._chat_with_tools_handler_base(raw, MessageInfo())

        assert response.message.content == [
            ToolCall(identifier="id123", name="tool_x", arguments={})
        ]
        assert response.message.reasoning_content == "2 + 2 is 4"
        assert response.message.thinking_blocks == _THINKING_BLOCKS

    def test_streamed_reasoning_deltas_accumulate_onto_final_response(
        self, mock_litellm_wrapper
    ):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(reasoning_content="2 + 2 ", thinking_blocks=_THINKING_BLOCKS),
            _delta_chunk(reasoning_content="is 4"),
            _delta_chunk(content="4"),
            _delta_chunk(finish_reason="stop"),
        ]

        text, final = _drain(wrapper, chunks)

        assert "".join(text) == "4"
        assert final.reasoning == "2 + 2 is 4"
        assert final.message.thinking_blocks == _THINKING_BLOCKS

    def test_streamed_fragmented_thinking_blocks_are_reassembled(
        self, mock_litellm_wrapper
    ):
        """Anthropic streams thinking as many single-element `thinking_blocks` deltas,
        each an unsigned text fragment, with the real signature arriving on a final
        block whose `thinking` is empty. The final response must carry one merged,
        signed block (what Anthropic requires echoed back), not the raw fragments."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                thinking_blocks=[
                    {"type": "thinking", "thinking": "Let ", "signature": ""}
                ]
            ),
            _delta_chunk(
                thinking_blocks=[
                    {"type": "thinking", "thinking": "me ", "signature": ""}
                ]
            ),
            _delta_chunk(
                thinking_blocks=[
                    {"type": "thinking", "thinking": "count.", "signature": ""}
                ]
            ),
            _delta_chunk(
                thinking_blocks=[
                    {"type": "thinking", "thinking": "", "signature": "sig-final"}
                ]
            ),
            _delta_chunk(content="4"),
            _delta_chunk(finish_reason="stop"),
        ]

        _text, final = _drain(wrapper, chunks)

        assert final.message.thinking_blocks == [
            {"type": "thinking", "thinking": "Let me count.", "signature": "sig-final"}
        ]

    def test_streamed_without_reasoning_is_none(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        chunks = [_delta_chunk(content="4"), _delta_chunk(finish_reason="stop")]

        _text, final = _drain(wrapper, chunks)

        assert final.reasoning is None
        assert final.message.thinking_blocks is None

    def test_non_reasoning_stream_skips_thinking_reassembly(self, mock_litellm_wrapper):
        """A stream with no thinking deltas must not pay for `_assemble_thinking_blocks`.

        Making the reassembly raise proves it is never called when no thinking was seen.
        """
        wrapper = mock_litellm_wrapper()

        def _boom(_raw_chunks):
            raise AssertionError(
                "reassembly should be skipped for non-reasoning streams"
            )

        wrapper._assemble_thinking_blocks = _boom
        chunks = [_delta_chunk(content="4"), _delta_chunk(finish_reason="stop")]

        _text, final = _drain(wrapper, chunks)

        assert final.message.thinking_blocks is None


# ================= END #1431 reasoning/thinking surfacing tests =====================

# ================= START #1620 incomplete reply tests ===============================


class TestIncompleteReplies:
    """#1620: a reply cut off or filtered before any text must reach the node as `None`
    content on every path (so it raises `LLMError`), while a normal empty reply stays a
    valid `""` and empty keep-alive or metadata chunks never trigger it."""

    @pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
    def test_streamed_early_stop_without_text_has_no_content(
        self, mock_litellm_wrapper, finish_reason
    ):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content=""),
            _delta_chunk(),
            _delta_chunk(finish_reason=finish_reason),
        ]

        text, final = _drain(wrapper, chunks)

        assert text == []
        assert final.message.content == []

    @pytest.mark.parametrize(
        "chunks",
        [
            [_delta_chunk(content=""), _delta_chunk(finish_reason="stop")],
            [_delta_chunk(content=""), _delta_chunk()],
            [ModelResponseStream(model="mock-model", choices=[])],
            [_delta_chunk(finish_reason=""), _delta_chunk(finish_reason="stop")],
        ],
        ids=["stopped", "no_finish_reason", "no_choices", "blank_finish_reason"],
    )
    def test_streamed_empty_reply_stays_valid(self, mock_litellm_wrapper, chunks):
        wrapper = mock_litellm_wrapper()

        _, final = _drain(wrapper, chunks)

        assert final.message.content == [""]

    def test_streamed_partial_text_is_kept_when_cut_off(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content="parti"),
            _delta_chunk(content="al"),
            _delta_chunk(finish_reason="length"),
        ]

        _, final = _drain(wrapper, chunks)

        assert final.message.content == ["partial"]

    @pytest.mark.parametrize(
        "content,finish_reason,expected",
        [
            ("", "length", None),
            ("", "content_filter", None),
            ("partial", "length", "partial"),
            ("", "stop", ""),
        ],
        ids=["cut_off_empty", "filtered_empty", "cut_off_with_text", "stopped_empty"],
    )
    def test_chat_handle_base_early_stop(
        self, mock_litellm_wrapper, content, finish_reason, expected
    ):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content=content, finish_reason=finish_reason)

        response = wrapper._chat_handle_base(raw, MessageInfo())

        assert response.message.content == ([] if expected is None else [expected])

    @pytest.mark.parametrize(
        "finish_reason,logged",
        [
            ("length", True),
            ("content_filter", True),
            ("stop", False),
            ("tool_calls", False),
        ],
    )
    def test_early_stop_is_logged_as_error(
        self, mock_litellm_wrapper, caplog, finish_reason, logged
    ):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content="partial", finish_reason=finish_reason)

        with caplog.at_level(logging.ERROR, logger="RT.litellm_wrapper"):
            wrapper._chat_handle_base(raw, MessageInfo())

        records = [r for r in caplog.records if r.name == "RT.litellm_wrapper"]
        assert len(records) == int(logged)
        if logged:
            assert records[0].levelno == logging.ERROR
            assert finish_reason in records[0].getMessage()
            assert "mock-model" in records[0].getMessage()

    def test_streamed_early_stop_is_logged_once(self, mock_litellm_wrapper, caplog):
        wrapper = mock_litellm_wrapper()
        chunks = [_delta_chunk(content="partial"), _delta_chunk(finish_reason="length")]

        with caplog.at_level(logging.ERROR, logger="RT.litellm_wrapper"):
            _drain(wrapper, chunks)

        records = [r for r in caplog.records if r.name == "RT.litellm_wrapper"]
        assert len(records) == 1
        assert "length" in records[0].getMessage()


# ================= END #1620 incomplete reply tests =================================

# ================= START #1686 finish_reason tests ==================================


class _Reply(BaseModel):
    answer: int


class TestFinishReason:
    """#1686: every litellm path reports the turn's `finish_reason` on the `Response`,
    and a structured reply that ended early fails with its cause, not a JSON error."""

    @pytest.mark.parametrize("finish_reason", ["stop", "length", "content_filter"])
    def test_chat_handle_base_reports_finish_reason(
        self, mock_litellm_wrapper, finish_reason
    ):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content="hi", finish_reason=finish_reason)

        response = wrapper._chat_handle_base(raw, MessageInfo())

        assert response.finish_reason == finish_reason

    def test_structured_handle_base_reports_finish_reason(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content='{"answer": 4}', finish_reason="stop")

        response = wrapper._structured_handle_base(raw, MessageInfo(), _Reply)

        assert response.finish_reason == "stop"

    @pytest.mark.parametrize(
        "tool_calls,finish_reason",
        [
            (None, "length"),
            (
                [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
                "tool_calls",
            ),
        ],
        ids=["plain_reply", "tool_calls"],
    )
    def test_chat_with_tools_reports_finish_reason(
        self, mock_litellm_wrapper, tool_calls, finish_reason
    ):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(
            content="hi", finish_reason=finish_reason, tool_calls=tool_calls
        )

        response = wrapper._chat_with_tools_handler_base(raw, MessageInfo())

        assert response.finish_reason == finish_reason

    @pytest.mark.parametrize("finish_reason", ["stop", "length"])
    def test_streamed_response_reports_finish_reason(
        self, mock_litellm_wrapper, finish_reason
    ):
        wrapper = mock_litellm_wrapper()
        chunks = [_delta_chunk(content="hi"), _delta_chunk(finish_reason=finish_reason)]

        _, final = _drain(wrapper, chunks)

        assert final.finish_reason == finish_reason

    def test_streamed_finish_reason_survives_a_trailing_usage_chunk(
        self, mock_litellm_wrapper
    ):
        """The usage chunk rebuilds `message_info`, so it must not drop the reason."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content="hi"),
            _delta_chunk(finish_reason="length"),
            ModelResponseStream(
                model="mock-model",
                choices=[],
                usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            ),
        ]

        _, final = _drain(wrapper, chunks)

        assert final.message_info.input_tokens == 1
        assert final.finish_reason == "length"

    def test_streamed_response_without_finish_chunk_reports_none(
        self, mock_litellm_wrapper
    ):
        wrapper = mock_litellm_wrapper()

        _, final = _drain(wrapper, [_delta_chunk(content="hi")])

        assert final.finish_reason is None

    @pytest.mark.parametrize(
        "finish_reason,cause",
        [
            ("length", "cut off at the output token limit"),
            ("content_filter", "stopped by the provider's content filter"),
        ],
    )
    def test_structured_early_stop_raises_model_error(
        self, mock_litellm_wrapper, finish_reason, cause
    ):
        wrapper = mock_litellm_wrapper()
        raw = _model_response(content='{"answer": ', finish_reason=finish_reason)

        with pytest.raises(ModelError) as exc:
            wrapper._structured_handle_base(raw, MessageInfo(), _Reply)

        assert cause in exc.value.reason
        assert repr(finish_reason) in exc.value.reason

    def test_streamed_structured_early_stop_raises_model_error(
        self, mock_litellm_wrapper
    ):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content='{"answer": '),
            _delta_chunk(finish_reason="length"),
        ]

        with pytest.raises(ModelError, match="cut off at the output token limit"):
            _drain(wrapper, chunks, output_schema=_Reply)


# ================= END #1686 finish_reason tests ====================================

# ================= START #1394 reasoning_effort-default-for-tools tests =============


class TestReasoningEffortDefaultForTools:
    """#1394 regression: reasoning-capable models (gpt-5.4+ family) reject function tools
    on /v1/chat/completions when reasoning_effort is left unset, because OpenAI silently
    substitutes a non-'none' default server-side. The wrapper must default
    reasoning_effort='none' in exactly that situation and leave every other case alone."""

    @staticmethod
    def _patch_model_info(monkeypatch, **info):
        import railtracks.llm.models._hyperparameter_support as hyperparameter_support_module

        monkeypatch.setattr(
            hyperparameter_support_module.litellm,
            "get_model_info",
            lambda model: info,
        )

    def test_reasoning_effort_defaulted_to_none_for_tool_call(
        self, message_history, tool, monkeypatch
    ):
        self._patch_model_info(
            monkeypatch, supports_reasoning=True, supports_none_reasoning_effort=True
        )
        with patch.object(litellm, "completion") as mock_completion:
            mock_completion.return_value = litellm.utils.ModelResponse(
                choices=[
                    {
                        "message": {"content": "ok", "tool_calls": None},
                        "finish_reason": "stop",
                    }
                ]
            )
            wrapper = _ConcreteLiteLLMWrapperForTest(model_name="openai/gpt-5.6-sol")
            wrapper.chat_with_tools(message_history, [tool])
            mock_completion.assert_called_once()
            assert mock_completion.call_args.kwargs.get("reasoning_effort") == "none"

    def test_explicit_reasoning_effort_not_overridden(
        self, message_history, tool, monkeypatch
    ):
        self._patch_model_info(
            monkeypatch, supports_reasoning=True, supports_none_reasoning_effort=True
        )
        with patch.object(litellm, "completion") as mock_completion:
            mock_completion.return_value = litellm.utils.ModelResponse(
                choices=[
                    {
                        "message": {"content": "ok", "tool_calls": None},
                        "finish_reason": "stop",
                    }
                ]
            )
            wrapper = _ConcreteLiteLLMWrapperForTest(
                model_name="openai/gpt-5.6-sol", reasoning_effort="high"
            )
            wrapper.chat_with_tools(message_history, [tool])
            assert mock_completion.call_args.kwargs.get("reasoning_effort") == "high"

    def test_no_default_added_without_tools(self, message_history, monkeypatch):
        self._patch_model_info(
            monkeypatch, supports_reasoning=True, supports_none_reasoning_effort=True
        )
        with patch.object(litellm, "completion") as mock_completion:
            mock_completion.return_value = litellm.utils.ModelResponse(
                choices=[{"message": {"content": "ok"}}]
            )
            wrapper = _ConcreteLiteLLMWrapperForTest(model_name="openai/gpt-5.6-sol")
            wrapper.chat(message_history)
            assert "reasoning_effort" not in mock_completion.call_args.kwargs

    def test_no_default_for_non_reasoning_model(
        self, message_history, tool, monkeypatch
    ):
        self._patch_model_info(
            monkeypatch, supports_reasoning=None, supports_none_reasoning_effort=None
        )
        with patch.object(litellm, "completion") as mock_completion:
            mock_completion.return_value = litellm.utils.ModelResponse(
                choices=[
                    {
                        "message": {"content": "ok", "tool_calls": None},
                        "finish_reason": "stop",
                    }
                ]
            )
            wrapper = _ConcreteLiteLLMWrapperForTest(model_name="openai/gpt-4o")
            wrapper.chat_with_tools(message_history, [tool])
            assert "reasoning_effort" not in mock_completion.call_args.kwargs


# ================= END #1394 reasoning_effort-default-for-tools tests ===============


# =================================== START classify_provider_error Tests ==================================
class TestClassifyProviderError:
    """litellm's exception vocabulary must not leak past the llm package."""

    @pytest.mark.parametrize(
        "litellm_exc,expected",
        [
            (litellm.exceptions.Timeout("t", "m", "p"), ProviderTimeoutError),
            (
                litellm.exceptions.RateLimitError("r", "m", "p"),
                ProviderRateLimitError,
            ),
            (
                litellm.exceptions.AuthenticationError("a", "m", "p"),
                ProviderAuthenticationError,
            ),
        ],
        ids=["timeout", "rate_limit", "auth"],
    )
    def test_known_litellm_errors_are_classified(self, litellm_exc, expected):
        assert classify_provider_error(litellm_exc) is expected

    def test_unknown_errors_are_left_alone(self):
        """Anything unrecognised stays unclassified rather than being mislabelled."""
        assert classify_provider_error(ValueError("who knows")) is None

    def test_retry_error_is_classified_by_what_was_retried(self):
        """An exhausted retry of timeouts is still a timeout, not a generic failure."""
        retry_error = RetryError(
            "exponential",
            "Max retries exceeded",
            [],
            [litellm.exceptions.Timeout("t", "m", "p")],
        )
        assert classify_provider_error(retry_error) is ProviderTimeoutError

    def test_retry_error_with_no_recorded_exceptions(self):
        assert classify_provider_error(RetryError("x", "y", [], [])) is None


class TestStructuredPreservesProviderErrors:
    """Structured output must classify failures the same way plain `chat` does.

    `_structured` wraps its body in a catch-all that turns failures into `ModelError`.
    Provider errors are already classified by `_call_provider`, so re-wrapping them
    would leave structured output as the only path where a caller cannot tell a
    timeout from an auth failure, or detect that retries were exhausted.
    """

    @pytest.mark.parametrize(
        "litellm_exc,expected",
        [
            (litellm.exceptions.Timeout("t", "m", "p"), ProviderTimeoutError),
            (litellm.exceptions.RateLimitError("r", "m", "p"), ProviderRateLimitError),
            (
                litellm.exceptions.AuthenticationError("a", "m", "p"),
                ProviderAuthenticationError,
            ),
        ],
        ids=["timeout", "rate_limit", "auth"],
    )
    def test_classified_provider_errors_are_not_rewrapped(
        self, message_history, litellm_exc, expected
    ):
        class Schema(BaseModel):
            val: int

        wrapper = _ConcreteLiteLLMWrapperForTest(model_name="test-model")
        with patch.object(litellm, "completion", side_effect=litellm_exc):
            with pytest.raises(expected):
                wrapper.structured(message_history, schema=Schema)

    def test_exhausted_retries_stay_detectable(self, message_history):
        """`RetryError` must survive so callers can distinguish it from a single failure."""

        class Schema(BaseModel):
            val: int

        wrapper = _ConcreteLiteLLMWrapperForTest(
            model_name="test-model",
            retry_approach=FixedRetry(max_tries=2, delay=0),
        )
        with patch.object(
            litellm,
            "completion",
            side_effect=litellm.exceptions.Timeout("t", "m", "p"),
        ):
            with pytest.raises(RetryError):
                wrapper.structured(message_history, schema=Schema)

    def test_unclassified_failures_still_become_model_error(self, message_history):
        """The catch-all still applies to anything that is not a provider error."""

        class Schema(BaseModel):
            val: int

        wrapper = _ConcreteLiteLLMWrapperForTest(model_name="test-model")
        with patch.object(litellm, "completion", side_effect=ValueError("who knows")):
            with pytest.raises(ModelError, match="Structured LLM call failed"):
                wrapper.structured(message_history, schema=Schema)


# =================================== END classify_provider_error Tests ====================================


# =================================== START Ordered content parts Tests ====================================
_ORDER_PNG = b"\x89PNG\r\n\x1a\n" + bytes(16)
_ORDER_PDF = b"%PDF-1.7\n" + bytes(16)


class TestOrderedContentParts:
    def test_interleaved_parts_are_sent_in_order(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        image = Attachment.from_bytes(_ORDER_PNG)
        pdf = Attachment.from_bytes(_ORDER_PDF, filename="q3.pdf")
        message = UserMessage(
            ["First chart:", image, "Then the report:", pdf, "Compare."]
        )

        content = wrapper._to_litellm_message(message)["content"]

        assert [part["type"] for part in content] == [
            "text",
            "image_url",
            "text",
            "file",
            "text",
        ]
        assert content[0]["text"] == "First chart:"
        assert content[2]["text"] == "Then the report:"
        assert content[3]["file"]["filename"] == "q3.pdf"
        assert content[4]["text"] == "Compare."

    def test_text_only_parts_are_sent_as_one_string(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        message = UserMessage(["Line one.", "Line two."])
        assert wrapper._to_litellm_message(message)["content"] == "Line one.\nLine two."

    def test_single_text_part_is_sent_unchanged(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        assert wrapper._to_litellm_message(UserMessage("Hi")) == {
            "role": "user",
            "content": "Hi",
        }
        assert wrapper._to_litellm_message(AssistantMessage("Hello")) == {
            "role": "assistant",
            "content": "Hello",
        }

    def test_empty_text_parts_are_left_out(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        image = Attachment.from_bytes(_ORDER_PNG)
        content = wrapper._to_litellm_message(UserMessage(["", image]))["content"]
        assert [part["type"] for part in content] == ["image_url"]

    def test_attachment_only_message_has_no_text_part(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        image = Attachment.from_bytes(_ORDER_PNG)
        content = wrapper._to_litellm_message(UserMessage(attachment=image))["content"]
        assert [part["type"] for part in content] == ["image_url"]

    def test_unsupported_part_is_rejected_wherever_it_sits(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        wrapper._ACCEPTED_MODALITIES = frozenset({"image"})
        pdf = Attachment.from_bytes(_ORDER_PDF)
        message = UserMessage(["a", pdf, "b"])
        with pytest.raises(AttachmentNotSupportedError):
            wrapper._to_litellm_message(message)


# =================================== END Ordered content parts Tests ====================================


# =================================== START #1803 detail= wire tests ====================================

_DETAIL_PNG = b"\x89PNG\r\n\x1a\n" + bytes(16)
_DETAIL_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"


class TestDetailWireFormat:
    """#1803: detail= on attachments must be translated per provider before reaching the wire."""

    def _openai_wrapper(self, mock_litellm_wrapper, monkeypatch):
        from railtracks.llm.providers import ModelProvider

        wrapper = mock_litellm_wrapper()
        monkeypatch.setattr(wrapper, "model_provider", lambda: ModelProvider.OPENAI)
        return wrapper

    def _gemini_wrapper(self, mock_litellm_wrapper, monkeypatch):
        from typing import get_args

        from railtracks.llm.message import Modality
        from railtracks.llm.providers import ModelProvider

        wrapper = mock_litellm_wrapper()
        monkeypatch.setattr(wrapper, "model_provider", lambda: ModelProvider.GEMINI)
        monkeypatch.setattr(wrapper, "_ACCEPTED_MODALITIES", frozenset(get_args(Modality)))
        return wrapper

    @pytest.mark.parametrize(
        "detail,wire",
        [("low", "low"), ("high", "high"), ("auto", "auto")],
        ids=["low", "high", "auto"],
    )
    def test_openai_image_forwards_detail(
        self, mock_litellm_wrapper, monkeypatch, detail, wire
    ):
        wrapper = self._openai_wrapper(mock_litellm_wrapper, monkeypatch)
        part = wrapper._to_content_part(Attachment.from_bytes(_DETAIL_PNG, detail=detail))
        assert part["type"] == "image_url"
        assert part["image_url"]["detail"] == wire

    def test_openai_image_no_detail_key_when_unset(self, mock_litellm_wrapper, monkeypatch):
        wrapper = self._openai_wrapper(mock_litellm_wrapper, monkeypatch)
        part = wrapper._to_content_part(Attachment.from_bytes(_DETAIL_PNG))
        assert part["type"] == "image_url"
        assert "detail" not in part["image_url"]

    @pytest.mark.parametrize(
        "detail,wire",
        [("low", "low"), ("high", "high")],
        ids=["low", "high"],
    )
    def test_gemini_image_forwards_low_high(
        self, mock_litellm_wrapper, monkeypatch, detail, wire
    ):
        wrapper = self._gemini_wrapper(mock_litellm_wrapper, monkeypatch)
        part = wrapper._to_content_part(Attachment.from_bytes(_DETAIL_PNG, detail=detail))
        assert part["type"] == "image_url"
        assert part["image_url"]["detail"] == wire

    def test_gemini_image_auto_is_omitted(self, mock_litellm_wrapper, monkeypatch):
        """Gemini silently ignores auto, so we omit it rather than send an unknown key."""
        wrapper = self._gemini_wrapper(mock_litellm_wrapper, monkeypatch)
        part = wrapper._to_content_part(Attachment.from_bytes(_DETAIL_PNG, detail="auto"))
        assert part["type"] == "image_url"
        assert "detail" not in part["image_url"]

    def test_gemini_video_file_part_carries_detail(
        self, mock_litellm_wrapper, monkeypatch
    ):
        """Gemini reads detail= on file parts (video resolution) as well as image_url."""
        wrapper = self._gemini_wrapper(mock_litellm_wrapper, monkeypatch)
        part = wrapper._to_content_part(Attachment.from_bytes(_DETAIL_MP4, detail="high"))
        assert part["type"] == "file"
        assert part["file"]["detail"] == "high"

    def test_other_provider_image_omits_detail(self, mock_litellm_wrapper):
        """The mock provider is not in the table, so detail is never forwarded."""
        wrapper = mock_litellm_wrapper()
        part = wrapper._to_content_part(Attachment.from_bytes(_DETAIL_PNG, detail="high"))
        assert part["type"] == "image_url"
        assert "detail" not in part["image_url"]

    def test_openai_file_part_no_detail(self, mock_litellm_wrapper, monkeypatch):
        """OpenAI only reads detail on image_url, not on file parts (PDF, video etc)."""
        from typing import get_args

        from railtracks.llm.message import Modality
        from railtracks.llm.providers import ModelProvider

        wrapper = mock_litellm_wrapper(model_name="gpt-4o")
        monkeypatch.setattr(wrapper, "model_provider", lambda: ModelProvider.OPENAI)
        monkeypatch.setattr(wrapper, "_ACCEPTED_MODALITIES", frozenset(get_args(Modality)))

        pdf = Attachment.from_bytes(b"%PDF-1.7\n")
        part = wrapper._to_content_part(pdf)
        assert part["type"] == "file"
        assert "detail" not in part["file"]


# =================================== END #1803 detail= wire tests ======================================


def test_base_message_with_a_tool_call_list_is_sent_as_tool_calls(mock_litellm_wrapper):
    call = ToolCall(identifier="c1", name="f", arguments={"x": 1})
    wire = mock_litellm_wrapper()._to_litellm_message(
        Message(content=[call], role=Role.assistant)
    )
    assert [tc.id for tc in wire["tool_calls"]] == ["c1"]
    assert wire["content"] == ""


# ================= START media output tests =========================================

_PCM_A = b"\x01\x00\x02\x00"
_PCM_B = b"\x03\x00\x04\x00"
_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
_PNG_URI = "data:image/png;base64," + base64.b64encode(_PNG).decode()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _media_chunk(*, content=None, audio=None, images=None, tool_calls=None):
    """A stream chunk carrying audio or images the way litellm's `Delta` holds them."""
    return ModelResponseStream(
        model="mock-model",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    content=content, audio=audio, images=images, tool_calls=tool_calls
                ),
            )
        ],
    )


def _image_item(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}, "index": 0}


def _stream_items(wrapper, chunks):
    """Run `_stream_handler_base` over `chunks`, returning (chunk items, final Response)."""
    items = list(wrapper._stream_handler_base(iter(chunks), 0.0))
    final = items.pop()
    assert isinstance(final, Response)
    return items, final


def _audio_wrapper(mock_litellm_wrapper, audio_format: str | None = "pcm16"):
    wrapper = mock_litellm_wrapper()
    if audio_format is not None:
        wrapper._extra_completion_kwargs = {
            "modalities": ["text", "audio"],
            "audio": {"voice": "alloy", "format": audio_format},
        }
    return wrapper


def _audio_reply(data: str, transcript: str = "hi") -> ModelResponse:
    """A buffered reply whose only output is audio."""
    return ModelResponse(
        choices=[
            {
                "message": {
                    "content": None,
                    "audio": {
                        "id": "audio_1",
                        "data": data,
                        "transcript": transcript,
                        "expires_at": 0,
                    },
                },
                "finish_reason": "stop",
            }
        ]
    )


class TestMediaOutput:
    """#1710: audio and images a model returns reach the caller, streamed or not."""

    def test_streamed_audio_yields_media_chunks_then_one_attachment(
        self, mock_litellm_wrapper
    ):
        wrapper = _audio_wrapper(mock_litellm_wrapper)
        chunks = [
            _media_chunk(audio={"id": "audio_1", "transcript": "Hel"}),
            _media_chunk(audio={"data": _b64(_PCM_A), "transcript": "lo"}),
            _media_chunk(audio={"data": _b64(_PCM_B)}),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert items == [
            "Hel",
            "lo",
            MediaChunk(_PCM_A, "audio/pcm"),
            MediaChunk(_PCM_B, "audio/pcm"),
        ]
        assert [item.modality for item in items[2:]] == ["audio", "audio"]
        assert final.message.content == [
            "Hello",
            Attachment.from_bytes(
                _pcm16_to_wav(_PCM_A + _PCM_B), mime_type="audio/wav"
            ),
        ]
        assert final.text == "Hello"
        assert [a.modality for a in final.attachments] == ["audio"]

    def test_a_transcript_after_written_text_is_not_streamed(
        self, mock_litellm_wrapper
    ):
        """The reply keeps the written text, so the stream must not add the transcript."""
        wrapper = _audio_wrapper(mock_litellm_wrapper)
        chunks = [
            _media_chunk(
                content="Hello", audio={"data": _b64(_PCM_A), "transcript": "Hello"}
            ),
            _media_chunk(audio={"transcript": "!"}),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert items == ["Hello", MediaChunk(_PCM_A, "audio/pcm")]
        assert final.text == "Hello"

    def test_a_transcript_before_written_text_stays_in_the_reply(
        self, mock_litellm_wrapper
    ):
        """The reply's text is exactly what streamed, whichever came first."""
        wrapper = _audio_wrapper(mock_litellm_wrapper)
        chunks = [
            _media_chunk(audio={"transcript": "spoken "}),
            _delta_chunk(content="written"),
            _media_chunk(audio={"transcript": " late"}),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert items == ["spoken ", "written"]
        assert final.text == "spoken written"

    @pytest.mark.parametrize(
        ("mime_type", "modality"),
        [
            ("audio/pcm", "audio"),
            (" Image/PNG ", "image"),
            ("application/pdf", "document"),
            ("video/mp4", "video"),
            ("application/zip", "file"),
        ],
    )
    def test_media_chunk_modality_comes_from_its_mime_type(self, mime_type, modality):
        chunk = MediaChunk(b"\x00", mime_type)

        assert chunk.modality == modality
        assert chunk.mime_type == mime_type.strip().lower()

    @pytest.mark.parametrize("mime_type", ["pcm16", "", "application/pdf; x=1"])
    def test_media_chunk_rejects_a_mime_type_that_is_not_type_slash_subtype(
        self, mime_type
    ):
        with pytest.raises(ValueError, match="bare 'type/subtype'"):
            MediaChunk(b"\x00", mime_type)

    def test_media_chunk_rejects_a_missing_mime_type(self):
        with pytest.raises(TypeError, match="must be a str"):
            MediaChunk(b"\x00", None)  # type: ignore[arg-type]

    def test_streamed_image_yields_one_chunk_and_keeps_text(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content="Here it is."),
            _media_chunk(images=[_image_item(_PNG_URI)]),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert items == ["Here it is.", MediaChunk(_PNG, "image/png")]
        assert final.message.content == ["Here it is.", Attachment(_PNG_URI)]

    def test_streamed_text_never_yields_media_chunks(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        chunks = [_delta_chunk(content="4"), _delta_chunk(finish_reason="stop")]

        items, final = _stream_items(wrapper, chunks)

        assert items == ["4"]
        assert final.message.content == ["4"]

    def test_streamed_and_non_streamed_replies_hold_the_same_content(
        self, mock_litellm_wrapper
    ):
        wrapper = _audio_wrapper(mock_litellm_wrapper)
        streamed = [
            _media_chunk(audio={"data": _b64(_PCM_A), "transcript": "Hi"}),
            _media_chunk(audio={"data": _b64(_PCM_B), "transcript": " there"}),
            _media_chunk(images=[_image_item(_PNG_URI)]),
            _delta_chunk(finish_reason="stop"),
        ]
        buffered = ModelResponse(
            choices=[
                {
                    "message": {
                        "content": None,
                        "audio": {
                            "id": "audio_1",
                            "data": _b64(_PCM_A + _PCM_B),
                            "transcript": "Hi there",
                            "expires_at": 0,
                        },
                        "images": [_image_item(_PNG_URI)],
                    },
                    "finish_reason": "stop",
                }
            ]
        )

        _items, final = _stream_items(wrapper, streamed)
        chat = wrapper._chat_handle_base(buffered, MessageInfo())
        with_tools = wrapper._chat_with_tools_handler_base(buffered, MessageInfo())

        assert final.message.content == [
            "Hi there",
            Attachment.from_bytes(
                _pcm16_to_wav(_PCM_A + _PCM_B), mime_type="audio/wav"
            ),
            Attachment(_PNG_URI),
        ]
        assert chat.message.content == final.message.content
        assert with_tools.message.content == final.message.content

    def test_tool_call_turn_keeps_its_images_before_the_calls(
        self, mock_litellm_wrapper
    ):
        wrapper = mock_litellm_wrapper()
        raw = ModelResponse(
            choices=[
                {
                    "message": {
                        "content": "Drawn.",
                        "images": [_image_item(_PNG_URI)],
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "save", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        )

        response = wrapper._chat_with_tools_handler_base(raw, MessageInfo())

        assert response.message.content == [
            "Drawn.",
            Attachment(_PNG_URI),
            ToolCall(identifier="c1", name="save", arguments={}),
        ]

    def test_text_in_the_same_delta_as_a_tool_call_is_kept(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(
                content="Checking.",
                tool_calls=[
                    _tool_delta(call_id="c1", name="get_weather", arguments="{}")
                ],
            ),
            _delta_chunk(finish_reason="tool_calls"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert items == ["Checking."]
        assert final.message.content == [
            "Checking.",
            ToolCall(identifier="c1", name="get_weather", arguments={}),
        ]

    @pytest.mark.parametrize(
        "audio_format,mime_type",
        [
            ("wav", "audio/wav"),
            ("mp3", "audio/mpeg"),
            ("pcm16", "audio/pcm"),
            (" PCM16 ", "audio/pcm"),
        ],
    )
    def test_requested_audio_format_names_the_mime_type(
        self, mock_litellm_wrapper, audio_format, mime_type
    ):
        wrapper = _audio_wrapper(mock_litellm_wrapper, audio_format)

        assert wrapper._output_audio_mime() == mime_type

    def test_requested_pcm16_clip_is_wrapped_as_wav(self, mock_litellm_wrapper):
        """Chunks stay raw PCM for players; the whole clip gets a 24 kHz mono WAV header."""
        wrapper = _audio_wrapper(mock_litellm_wrapper)
        chunks = [
            _media_chunk(audio={"data": _b64(_PCM_A + _PCM_B)}),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)
        buffered = wrapper._chat_handle_base(
            _audio_reply(_b64(_PCM_A + _PCM_B)), MessageInfo()
        )

        assert [item.mime_type for item in items] == ["audio/pcm"]
        for clip in (final.attachments[0], buffered.attachments[0]):
            assert clip.mime_type == "audio/wav"
            assert clip.data is not None
            with wave.open(io.BytesIO(clip.data), "rb") as wav:
                assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2)
                assert wav.getframerate() == 24_000
                assert wav.readframes(wav.getnframes()) == _PCM_A + _PCM_B

    def test_a_trailing_half_sample_is_dropped_from_the_wav(self):
        wav_bytes = _pcm16_to_wav(b"\x01\x02\x03")

        assert len(wav_bytes) == 46
        assert int.from_bytes(wav_bytes[40:44], "little") == 2
        assert wav_bytes[44:] == b"\x01\x02"

    def test_a_clip_that_is_already_wav_is_not_wrapped_again(
        self, mock_litellm_wrapper
    ):
        """Gemini TTS sends WAV for `pcm16`; the header names the type on both paths."""
        wrapper = _audio_wrapper(mock_litellm_wrapper)
        wav = _pcm16_to_wav(_PCM_A + _PCM_B)
        chunks = [
            _media_chunk(audio={"data": _b64(wav[:30])}),
            _media_chunk(audio={"data": _b64(wav[30:])}),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)
        buffered = wrapper._chat_handle_base(_audio_reply(_b64(wav)), MessageInfo())

        assert [item.mime_type for item in items] == ["audio/wav", "audio/wav"]
        for clip in (final.attachments[0], buffered.attachments[0]):
            assert (clip.mime_type, clip.data) == ("audio/wav", wav)

    def test_a_requested_format_is_kept_over_its_container_header(
        self, mock_litellm_wrapper
    ):
        """Opus arrives in an Ogg container, and stays labelled as the requested Opus."""
        wrapper = _audio_wrapper(mock_litellm_wrapper, "opus")
        ogg = b"OggS\x00\x02" + b"\x00" * 22 + b"OpusHead"
        chunks = [
            _media_chunk(audio={"data": _b64(ogg)}),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)
        buffered = wrapper._chat_handle_base(_audio_reply(_b64(ogg)), MessageInfo())

        assert [item.mime_type for item in items] == ["audio/opus"]
        for clip in (final.attachments[0], buffered.attachments[0]):
            assert (clip.mime_type, clip.data) == ("audio/opus", ogg)

    def test_audio_without_a_requested_format_is_sniffed(self, mock_litellm_wrapper):
        wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 24
        wrapper = _audio_wrapper(mock_litellm_wrapper, None)
        raw = ModelResponse(
            choices=[
                {
                    "message": {
                        "content": None,
                        "audio": {
                            "id": "audio_1",
                            "data": _b64(wav),
                            "transcript": "",
                            "expires_at": 0,
                        },
                    },
                    "finish_reason": "stop",
                }
            ]
        )

        response = wrapper._chat_handle_base(raw, MessageInfo())

        assert [a.mime_type for a in response.attachments] == ["audio/wav"]

    def test_an_assistant_turn_is_sent_back_without_its_media(
        self, mock_litellm_wrapper
    ):
        """OpenAI rejects audio in an assistant message, so a second turn after an
        audio reply must send only the reply's text (its transcript)."""
        wrapper = mock_litellm_wrapper()
        audio = Attachment.from_bytes(_PCM_A, mime_type="audio/pcm")
        call = ToolCall(identifier="c1", name="save", arguments={})

        reply = wrapper._to_litellm_message(AssistantMessage(["Hello", audio]))
        turn = AssistantMessage(["Saved.", audio, call])
        turn.raw_litellm_message = {
            "audio": {"id": "audio_1", "data": _b64(_PCM_A)},
            "images": [_image_item(_PNG_URI)],
            "provider_specific_fields": {"kept": True},
        }
        tool_turn = wrapper._to_litellm_message(turn)
        image = Attachment(_PNG_URI)
        user = wrapper._to_litellm_message(UserMessage(["Look", image]))

        assert reply["content"] == "Hello"
        assert tool_turn["content"] == "Saved."
        assert [tc.id for tc in tool_turn["tool_calls"]] == ["c1"]
        assert "audio" not in tool_turn and "images" not in tool_turn
        assert tool_turn["provider_specific_fields"] == {"kept": True}
        assert [part["type"] for part in user["content"]] == ["text", "image_url"]

    @pytest.mark.parametrize("audio_format", ["pcm_16000", "audio/wav", "", None, 3])
    def test_unknown_audio_format_falls_back_to_sniffing(
        self, mock_litellm_wrapper, audio_format
    ):
        wrapper = mock_litellm_wrapper()
        wrapper._extra_completion_kwargs = {"audio": {"format": audio_format}}

        response = wrapper._chat_handle_base(_audio_reply(_b64(_PCM_A)), MessageInfo())

        assert wrapper._output_audio_mime() is None
        assert [a.mime_type for a in response.attachments] == ["audio/pcm"]

    @pytest.mark.parametrize("data", ["abc", "a"])
    def test_malformed_audio_is_skipped_and_the_text_kept(
        self, mock_litellm_wrapper, data, caplog
    ):
        wrapper = _audio_wrapper(mock_litellm_wrapper)
        chunks = [
            _media_chunk(audio={"data": data, "transcript": "hi"}),
            _delta_chunk(finish_reason="stop"),
        ]

        with caplog.at_level(logging.WARNING):
            buffered = wrapper._chat_handle_base(_audio_reply(data), MessageInfo())
            items, streamed = _stream_items(wrapper, chunks)

        assert buffered.message.content == ["hi"]
        assert items == ["hi"]
        assert streamed.message.content == ["hi"]
        assert "Skipping audio the model returned" in caplog.text

    def test_audio_delta_without_data_or_transcript_yields_nothing(
        self, mock_litellm_wrapper
    ):
        wrapper = _audio_wrapper(mock_litellm_wrapper)
        chunks = [
            _media_chunk(audio={"id": "audio_1"}),
            _media_chunk(audio={"expires_at": 123}),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert items == []
        assert final.attachments == []

    def test_streamed_audio_without_a_format_is_sniffed_from_its_first_bytes(
        self, mock_litellm_wrapper
    ):
        """PCM starting `00 00 01 00` also matches the `.ico` header; it stays audio."""
        wrapper = _audio_wrapper(mock_litellm_wrapper, None)
        first = b"\x00\x00\x01\x00" + b"\x02\x00" * 4
        chunks = [
            _media_chunk(audio={"data": _b64(first)}),
            _media_chunk(audio={"data": _b64(_PCM_B)}),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert [item.mime_type for item in items] == ["audio/pcm", "audio/pcm"]
        assert [(a.mime_type, a.data) for a in final.attachments] == [
            ("audio/pcm", first + _PCM_B)
        ]

    def test_buffered_pcm_that_looks_like_an_icon_stays_audio(
        self, mock_litellm_wrapper
    ):
        wrapper = _audio_wrapper(mock_litellm_wrapper, None)
        pcm = b"\x00\x00\x01\x00" + b"\x02\x00" * 4
        raw = _audio_reply(_b64(pcm))

        response = wrapper._chat_handle_base(raw, MessageInfo())

        assert [(a.mime_type, a.modality) for a in response.attachments] == [
            ("audio/pcm", "audio")
        ]

    def test_buffered_audio_with_blank_data_adds_no_attachment(
        self, mock_litellm_wrapper
    ):
        wrapper = _audio_wrapper(mock_litellm_wrapper)

        response = wrapper._chat_handle_base(_audio_reply("  "), MessageInfo())

        assert response.message.content == ["hi"]

    def test_url_images_are_kept_without_a_chunk(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        url = "https://example.com/cat.png"
        chunks = [
            _media_chunk(images=[_image_item(url)]),
            _delta_chunk(finish_reason="stop"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert items == []
        assert final.message.content == [Attachment.from_url(url)]

    @pytest.mark.parametrize(
        "item",
        [
            _image_item("packages/railtracks/pyproject.toml"),
            _image_item(""),
            {"type": "image_url", "index": 0},
            _image_item("data:image/png;base64,"),
        ],
    )
    def test_images_that_are_not_a_data_uri_or_a_url_are_skipped(
        self, mock_litellm_wrapper, item, caplog
    ):
        """A model's reply must never make railtracks read a local file."""
        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content="Done."),
            _media_chunk(images=[item]),
            _delta_chunk(finish_reason="stop"),
        ]

        with caplog.at_level(logging.WARNING):
            items, final = _stream_items(wrapper, chunks)

        assert items == ["Done."]
        assert final.message.content == ["Done."]
        assert "Skipping an image the model returned" in caplog.text

    def test_a_delta_on_the_finishing_chunk_is_kept(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        last = ModelResponseStream(
            model="mock-model",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="Done.", images=[_image_item(_PNG_URI)]),
                    finish_reason="stop",
                )
            ],
        )

        items, final = _stream_items(wrapper, [last])

        assert items == ["Done.", MediaChunk(_PNG, "image/png")]
        assert final.message.content == ["Done.", Attachment(_PNG_URI)]
        assert final.finish_reason == "stop"

    def test_streamed_tool_call_turn_keeps_its_media(self, mock_litellm_wrapper):
        wrapper = mock_litellm_wrapper()
        chunks = [
            _media_chunk(
                content="Drawn.",
                images=[_image_item(_PNG_URI)],
                tool_calls=[_tool_delta(call_id="c1", name="save", arguments="{}")],
            ),
            _delta_chunk(finish_reason="tool_calls"),
        ]

        items, final = _stream_items(wrapper, chunks)

        assert items == ["Drawn.", MediaChunk(_PNG, "image/png")]
        assert final.message.content == [
            "Drawn.",
            Attachment(_PNG_URI),
            ToolCall(identifier="c1", name="save", arguments={}),
        ]

    def test_structured_stream_yields_no_media(self, mock_litellm_wrapper):
        class _Reply(BaseModel):
            answer: str

        wrapper = mock_litellm_wrapper()
        chunks = [
            _delta_chunk(content='{"answer": "ok"}'),
            _media_chunk(images=[_image_item(_PNG_URI)]),
            _delta_chunk(finish_reason="stop"),
        ]

        items = list(wrapper._stream_handler_base(iter(chunks), 0.0, _Reply))

        assert items[:-1] == ['{"answer": "ok"}']
        assert items[-1].message.content == _Reply(answer="ok")

    def test_an_assistant_turn_with_only_media_is_sent_as_empty_text(
        self, mock_litellm_wrapper
    ):
        wrapper = mock_litellm_wrapper()

        wire = wrapper._to_litellm_message(AssistantMessage([Attachment(_PNG_URI)]))

        assert wire["content"] == ""


# ================= END media output tests ===========================================
