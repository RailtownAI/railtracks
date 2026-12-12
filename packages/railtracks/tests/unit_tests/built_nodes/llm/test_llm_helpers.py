"""Unit tests for gaps in built_nodes/llm/llm_helpers.py: `get_node_from_name`'s
multiple-candidates path, and `llm_prepare_called_as_tool_factory`'s array/object
formatting branches and its handling of missing or unknown arguments.
"""

from __future__ import annotations

import asyncio
import re
from collections import deque

import litellm
import pytest
import railtracks.built_nodes.llm.llm_helpers as llm_helpers
from pydantic import BaseModel
from railtracks.built_nodes.llm.llm_helpers import (
    get_node_from_name,
    llm_prepare_called_as_tool_factory,
)
from railtracks.exceptions import (
    LLMAuthenticationError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    NodeInvocationError,
)
from railtracks.llm import Parameter
from railtracks.llm._exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    RetryError,
)
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import AssistantMessage, UserMessage
from railtracks.llm.models._model_exception_base import ModelError, ModelNotFoundError
from railtracks.llm.response import MessageInfo, Response
from railtracks.llm.tools.tool import Tool, ToolCreationError


def _fake_tool_node(name: str):
    class _FakeToolNode:
        @classmethod
        def tool_info(cls) -> Tool:
            return Tool(name=name, detail="a fake tool", parameters=[])

    return _FakeToolNode


# ---------------------------------------------------------------------------
# get_node_from_name
# ---------------------------------------------------------------------------


def test_get_node_from_name_returns_the_matching_node():
    node_a = _fake_tool_node("a")
    node_b = _fake_tool_node("b")

    result = get_node_from_name("b", [node_a, node_b])

    assert result is node_b


def test_get_node_from_name_raises_runtime_error_when_not_found():
    node_a = _fake_tool_node("a")

    with pytest.raises(RuntimeError, match="not found"):
        get_node_from_name("missing", [node_a])


def test_get_node_from_name_raises_on_duplicate_candidate_names():
    """Two tool nodes registered under the same name is a mis-configuration the
    caller should never hit -- pinned down here as a defensive assertion."""
    node_a = _fake_tool_node("dup")
    node_b = _fake_tool_node("dup")

    with pytest.raises(AssertionError, match="Multiple tool nodes found"):
        get_node_from_name("dup", [node_a, node_b])


# ---------------------------------------------------------------------------
# llm_prepare_called_as_tool_factory
# ---------------------------------------------------------------------------


def test_prepare_called_as_tool_formats_array_param_with_list_value():
    params = [Parameter(name="items", param_type="array", description="d")]
    prepare = llm_prepare_called_as_tool_factory(params)

    history = prepare(items=[1, 2, 3])

    assert "items: 1, 2, 3" in history[0].text


def test_prepare_called_as_tool_formats_object_param_with_dict_value():
    params = [Parameter(name="config", param_type="object", description="d")]
    prepare = llm_prepare_called_as_tool_factory(params)

    history = prepare(config={"a": 1, "b": 2})

    assert "config: a=1; b=2" in history[0].text


def test_prepare_called_as_tool_formats_string_param_plainly():
    params = [Parameter(name="x", param_type="string", description="d")]
    prepare = llm_prepare_called_as_tool_factory(params)

    history = prepare(x="hello")

    assert "x: hello" in history[0].text


def test_prepare_called_as_tool_missing_required_param_raises():
    params = [Parameter(name="x", param_type="string", description="d")]
    prepare = llm_prepare_called_as_tool_factory(params)

    with pytest.raises(TypeError, match="x"):
        prepare()


def test_prepare_called_as_tool_skips_missing_optional_param():
    params = [
        Parameter(name="city", param_type="string", description="d"),
        Parameter(name="units", param_type="string", description="d", required=False),
    ]
    prepare = llm_prepare_called_as_tool_factory(params)

    history = prepare(city="Paris")

    assert "city: Paris" in history[0].text
    assert "units" not in history[0].text


def test_prepare_called_as_tool_ignores_unknown_arguments():
    params = [Parameter(name="x", param_type="string", description="d")]
    prepare = llm_prepare_called_as_tool_factory(params)

    history = prepare(x="hello", made_up="ignored")

    assert "made_up" not in history[0].text


def test_prepare_called_as_tool_with_every_optional_param_omitted_still_sends_a_message():
    params = [
        Parameter(name="units", param_type="string", description="d", required=False)
    ]
    prepare = llm_prepare_called_as_tool_factory(params)

    history = prepare()

    assert len(history) == 1
    assert isinstance(history[0], UserMessage)


# ---------------------------------------------------------------------------
# llm_invoke_factory error translation
# ---------------------------------------------------------------------------
def _invoker_raising(exc: Exception):
    """A stand-in ModelInvoker whose `invoke` always raises `exc`."""

    class _ExplodingInvoker:
        @classmethod
        def create_with_llm_observe(cls, *args, **kwargs):
            return cls()

        async def invoke(self, *args, **kwargs):
            raise exc

    return _ExplodingInvoker


class _FakeNode:
    _user_model_middleware = []
    _scope_manager = None


async def test_tool_creation_error_becomes_a_fatal_node_invocation_error(monkeypatch):
    """A malformed tool ends the run, rather than being masked as an `LLMError`."""
    inner = ToolCreationError(
        message="Unable to parse Tool.parameters. It was 123",
        notes=["Tool.parameters must be a set of Parameter objects"],
    )
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(inner))

    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(NodeInvocationError) as exc:
        await invoke(_FakeNode(), "hello")

    assert exc.value.fatal is True
    assert not isinstance(exc.value, LLMError)
    assert "Unable to parse Tool.parameters" in str(exc.value)
    assert exc.value.notes == ["Tool.parameters must be a set of Parameter objects"]


async def test_provider_error_is_translated_into_llmerror(monkeypatch):
    """A `ProviderError` surfaces from a node as the node-terminating `LLMError`."""
    inner = ModelError(reason="Structured LLM call failed")
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(inner))

    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(LLMError) as exc:
        await invoke(_FakeNode(), "hello")

    # Both dispatch axes answerable from the one object.
    assert isinstance(exc.value, NodeInvocationError)
    assert isinstance(exc.value, LLMError)
    assert exc.value.reason == "Structured LLM call failed"
    assert "ModelError(" not in str(exc.value)
    assert exc.value.__cause__ is inner


async def test_unexpected_exception_keeps_its_cause(monkeypatch):
    """Even the catch-all branch chains, so `__cause__` is never dropped."""
    inner = ValueError("connection reset")
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(inner))

    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(LLMError) as exc:
        await invoke(_FakeNode(), "hello")

    assert exc.value.__cause__ is inner


async def test_existing_llmerror_is_not_wrapped_twice(monkeypatch):
    """An already-classified error passes through with its `message_history` intact."""
    history = MessageHistory([UserMessage("hi")])
    inner = LLMError(reason="stream ended early", message_history=history)
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(inner))

    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(LLMError) as exc:
        await invoke(_FakeNode(), "hello")

    assert exc.value is inner
    assert exc.value.message_history is history
    assert exc.value.reason == "stream ended early"


def _invoker_returning(response: Response):
    """A stand-in ModelInvoker whose `invoke` always returns `response`."""

    class _FixedInvoker:
        @classmethod
        def create_with_llm_observe(cls, *args, **kwargs):
            return cls()

        async def invoke(self, *args, **kwargs):
            return response

    return _FixedInvoker


async def test_response_without_text_content_raises_llmerror(monkeypatch):
    """A reply with `content=None` (audio-only, or cut off or filtered before any text)
    must surface as a node-terminating `LLMError` carrying the history."""
    response = Response(message=AssistantMessage(content=None))
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_returning(response))
    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(LLMError) as exc:
        await invoke(_FakeNode(), "hello")

    assert "no text content" in exc.value.reason
    assert exc.value.message_history is not None
    assert exc.value.message_history[-1].text == "hello"


@pytest.mark.parametrize(
    "finish_reason,cause",
    [
        ("length", "cut off at the output token limit"),
        ("content_filter", "stopped by the provider's content filter"),
    ],
)
def test_empty_early_stop_names_its_cause(finish_reason, cause):
    response = Response(
        message=AssistantMessage(content=None),
        message_info=MessageInfo(finish_reason=finish_reason),
    )

    with pytest.raises(LLMError) as exc:
        llm_helpers.process_message(
            response, None, message_history=MessageHistory([UserMessage("hi")])
        )

    assert cause in exc.value.reason
    assert repr(finish_reason) in exc.value.reason
    assert "audio" not in exc.value.reason


def test_empty_reply_without_early_stop_keeps_the_general_reason():
    response = Response(
        message=AssistantMessage(content=None),
        message_info=MessageInfo(finish_reason="stop"),
    )

    with pytest.raises(LLMError, match="audio or images"):
        llm_helpers.process_message(
            response, None, message_history=MessageHistory([UserMessage("hi")])
        )


@pytest.mark.parametrize("finish_reason", ["stop", "length", None])
async def test_agent_result_carries_the_final_finish_reason(monkeypatch, finish_reason):
    response = Response(
        message=AssistantMessage(content="partial"),
        message_info=MessageInfo(finish_reason=finish_reason),
    )
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_returning(response))
    invoke = llm_helpers.llm_invoke_factory(object(), None)

    result = await invoke(_FakeNode(), "hello")

    assert result.text == "partial"
    assert result.finish_reason == finish_reason


class _Answer(BaseModel):
    text: str


class _Unexpected(BaseModel):
    value: int


async def test_structured_agent_result_carries_the_finish_reason(monkeypatch):
    response = Response(
        message=AssistantMessage(content=_Answer(text="ok")),
        message_info=MessageInfo(finish_reason="stop"),
    )
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_returning(response))
    invoke = llm_helpers.llm_invoke_factory(object(), None, schema=_Answer)

    result = await invoke(_FakeNode(), "hello")

    assert result.structured == _Answer(text="ok")
    assert result.finish_reason == "stop"


@pytest.mark.parametrize(
    "schema,expected",
    [(None, "expected text."), (_Answer, "expected text or _Answer.")],
)
def test_unusable_content_type_raises_llmerror_naming_the_expected_types(
    schema, expected
):
    response = Response(message=AssistantMessage(content=_Unexpected(value=1)))
    history = MessageHistory([UserMessage("hello")])

    with pytest.raises(LLMError, match=re.escape(expected)) as exc:
        llm_helpers.process_message(response, schema, message_history=history)

    assert exc.value.message_history is history


# ---------------------------------------------------------------------------
# Provider failure classification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "provider_error,expected",
    [
        (ProviderTimeoutError("timed out"), LLMTimeoutError),
        (ProviderRateLimitError("slow down"), LLMRateLimitError),
        (ProviderAuthenticationError("bad key"), LLMAuthenticationError),
        (ModelError(reason="something else"), LLMError),
    ],
    ids=["timeout", "rate_limit", "auth", "unclassified"],
)
async def test_provider_failures_map_to_llmerror_subclasses(
    monkeypatch, provider_error, expected
):
    """Users branch with plain `except` clauses; the boundary picks the class."""
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(provider_error))
    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(expected) as exc:
        await invoke(_FakeNode(), "hello")

    assert type(exc.value) is expected
    # Every subclass stays catchable by the broader clauses above it.
    assert isinstance(exc.value, LLMError)
    assert isinstance(exc.value, NodeInvocationError)
    assert exc.value.__cause__ is provider_error


async def test_timeout_subclass_does_not_shadow_plain_llmerror(monkeypatch):
    """`except LLMError` must still catch a timeout -- specificity is opt-in."""
    monkeypatch.setattr(
        llm_helpers, "ModelInvoker", _invoker_raising(ProviderTimeoutError("timed out"))
    )
    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(LLMError):
        await invoke(_FakeNode(), "hello")


async def test_exhausted_retry_of_timeouts_still_surfaces_as_a_timeout(monkeypatch):
    """A `RetryError` wrapping timeouts still reaches the caller as `LLMTimeoutError`."""
    retry_error = RetryError(
        "exponential",
        "Max retries exceeded",
        [],
        [litellm.exceptions.Timeout("t", "m", "p")],
    )
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(retry_error))
    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(LLMTimeoutError) as exc:
        await invoke(_FakeNode(), "hello")

    # RetryError itself is preserved as the cause, so "we retried" is still recoverable.
    assert exc.value.__cause__ is retry_error
    assert retry_error.exception_list


async def test_tool_creation_error_debug_tips_are_rendered_once(monkeypatch):
    """The translated error re-renders the tips; the raw message must go across, not
    `str(inner)`, which already carries a rendered block of its own."""
    note = "Tool.parameters must be a set of Parameter objects"
    inner = ToolCreationError(message="Unable to parse Tool.parameters", notes=[note])
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(inner))

    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(NodeInvocationError) as exc:
        await invoke(_FakeNode(), "hello")

    rendered = str(exc.value)
    assert rendered.count("Tips to debug") == 1
    assert rendered.count(note) == 1
    # Translating must not change how the failure presents: an already-rendered
    # inner message would nest a second block inside a reset colour code.
    assert rendered == str(
        NodeInvocationError(
            message="Unable to parse Tool.parameters", notes=[note], fatal=True
        )
    )


@pytest.mark.parametrize(
    "provider_error",
    [
        ModelNotFoundError(reason="no such model", notes=["Check the model name"]),
        RetryError("exponential", "Max retries exceeded", ["Check the model name"], []),
    ],
    ids=["model_not_found", "retry_error"],
)
async def test_provider_error_notes_survive_translation(monkeypatch, provider_error):
    """Debugging tips attached by the llm layer are worth as much on the node side."""
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(provider_error))
    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(LLMError) as exc:
        await invoke(_FakeNode(), "hello")

    assert exc.value.notes == ["Check the model name"]
    assert "Check the model name" in str(exc.value)


@pytest.mark.parametrize(
    "raw_error,expected",
    [
        (litellm.exceptions.Timeout("t", "m", "p"), LLMTimeoutError),
        (
            litellm.exceptions.RateLimitError("slow down", "m", "p"),
            LLMRateLimitError,
        ),
        (
            litellm.exceptions.AuthenticationError("bad key", "m", "p"),
            LLMAuthenticationError,
        ),
        (ValueError("connection reset"), LLMError),
    ],
    ids=["timeout", "rate_limit", "auth", "unrelated"],
)
async def test_raw_provider_exceptions_are_classified_too(
    monkeypatch, raw_error, expected
):
    """Not every provider failure passes through `_call_provider` -- one raised part
    way through a stream reaches the boundary raw, and must still classify."""
    monkeypatch.setattr(llm_helpers, "ModelInvoker", _invoker_raising(raw_error))
    invoke = llm_helpers.llm_invoke_factory(object(), None)

    with pytest.raises(expected) as exc:
        await invoke(_FakeNode(), "hello")

    assert type(exc.value) is expected
    assert exc.value.__cause__ is raw_error


async def test_run_tools_preserves_reasoning_and_isolates_history(monkeypatch):
    """The rebuilt tool-call turn must carry the response's reasoning/provider metadata
    (so signed thinking survives the loop) while staying a distinct object from the
    Response, which `post_llm` middleware may still mutate."""
    from railtracks.llm import AssistantMessage, Response
    from railtracks.llm.content import ToolCall

    blocks = [{"type": "thinking", "thinking": "use the tool", "signature": "sig"}]
    message = AssistantMessage(
        content=["calling", ToolCall(identifier="c1", name="t", arguments={})]
    )
    message.raw_litellm_message = {"raw": "msg"}
    message.reasoning_content = "use the tool"
    message.thinking_blocks = blocks
    response = Response(message=message, message_info=None)

    async def _no_tools(tool_calls, tool_nodes):
        return []

    monkeypatch.setattr(llm_helpers, "invoke_tools", _no_tools)

    history = MessageHistory()
    await llm_helpers.run_tools(response, history, [_FakeNode])

    appended = history[0]
    assert appended is not response.message
    assert appended.content == [
        "calling",
        ToolCall(identifier="c1", name="t", arguments={}),
    ]
    assert appended.content[1] is not response.message.content[1]
    assert appended.reasoning_content == "use the tool"
    assert appended.thinking_blocks == blocks
    assert appended.raw_litellm_message == {"raw": "msg"}


async def test_parallel_tool_observer_runs_before_slower_sibling_finishes(monkeypatch):
    from railtracks.llm.content import ToolCall

    slow_started = asyncio.Event()
    release_slow = asyncio.Event()
    fast_observed = asyncio.Event()

    async def invoke(tool_call, tool_nodes):
        if tool_call.identifier == "slow":
            slow_started.set()
            await release_slow.wait()
            return {"id": "slow"}, "slow result"
        return {"id": "fast"}, "fast result"

    class _Observer:
        async def after_tool_call(self, tool_call, arguments, result):
            if tool_call.identifier == "fast":
                fast_observed.set()

    monkeypatch.setattr(llm_helpers, "invoke_tool_with_arguments", invoke)
    tool_calls = [
        ToolCall(identifier="slow", name="tool", arguments={}),
        ToolCall(identifier="fast", name="tool", arguments={}),
    ]
    task = asyncio.create_task(
        llm_helpers.invoke_tools(
            tool_calls, [_FakeNode], model_middleware=[_Observer()]
        )
    )

    await asyncio.wait_for(slow_started.wait(), timeout=2)
    await asyncio.wait_for(fast_observed.wait(), timeout=2)
    assert not task.done()
    release_slow.set()
    messages = await task

    assert [message.tool_call_id for message in messages] == ["slow", "fast"]
    assert [message.text for message in messages] == ["slow result", "fast result"]


async def test_cancelled_tool_batch_does_not_run_result_observer(monkeypatch):
    from railtracks.llm.content import ToolCall

    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    observer_called = asyncio.Event()

    async def invoke(_tool_call, _tool_nodes):
        tool_started.set()
        await release_tool.wait()
        return {}, "result"

    class _Observer:
        async def after_tool_call(self, _tool_call, _arguments, _result):
            observer_called.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(llm_helpers, "invoke_tool_with_arguments", invoke)
    task = asyncio.create_task(
        llm_helpers.invoke_tools(
            [ToolCall(identifier="blocked", name="tool", arguments={})],
            [_FakeNode],
            model_middleware=[_Observer()],
        )
    )

    await asyncio.wait_for(tool_started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not observer_called.is_set()
    release_tool.set()


async def test_tool_observer_and_message_share_one_result_render(monkeypatch):
    from railtracks.llm.content import ToolCall

    class _StatefulResult:
        def __init__(self):
            self.render_count = 0

        def __str__(self):
            self.render_count += 1
            return f"result render {self.render_count}"

    result = _StatefulResult()
    observed_results = []

    async def invoke(_tool_call, _tool_nodes):
        return {}, result

    class _Observer:
        async def after_tool_call(self, _tool_call, _arguments, rendered_result):
            observed_results.append(rendered_result)

    monkeypatch.setattr(llm_helpers, "invoke_tool_with_arguments", invoke)
    messages = await llm_helpers.invoke_tools(
        [ToolCall(identifier="stateful", name="tool", arguments={})],
        [_FakeNode],
        model_middleware=[_Observer()],
    )

    assert result.render_count == 1
    assert observed_results == ["result render 1"]
    assert messages[0].text == "result render 1"


def test_any_sequence_input_works_like_a_list():
    history = llm_helpers.create_message_history(deque(["Look:", "here"]))

    assert [m.content for m in history] == [["Look:", "here"]]


def test_bytes_input_is_rejected():
    with pytest.raises(ValueError, match="Invalid input type"):
        llm_helpers.create_message_history(b"hi")  # type: ignore[arg-type]


def test_memoryview_input_is_rejected():
    with pytest.raises(ValueError, match="Invalid input type"):
        llm_helpers.create_message_history(memoryview(b"hi"))  # type: ignore[arg-type]
