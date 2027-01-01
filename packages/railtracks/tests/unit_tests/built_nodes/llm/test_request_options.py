"""Model middleware setting options for one request, from `call(..., options=)` to litellm."""

import json
from unittest.mock import patch

import litellm
import pytest
import railtracks as rt
from railtracks.built_nodes.llm import model_invoker
from railtracks.built_nodes.llm.model_invoker import ModelInvoker
from railtracks.events.llm import LLMInvocationEvent
from railtracks.llm import MessageHistory, UserMessage
from railtracks.llm.models._litellm_wrapper import LiteLLMWrapper
from railtracks.llm.models._model_exception_base import (
    MutuallyExclusiveHyperparametersError,
    UnsupportedHyperparameterError,
)
from railtracks.llm.providers import ModelProvider
from railtracks.llm.response import Response
from railtracks.middleware.core import Middleware
from railtracks.observability import JsonlWriter, configure, configure_writers


class _Model(LiteLLMWrapper):
    @classmethod
    def model_gateway(cls):
        return ModelProvider.OPENAI

    def model_provider(self):
        return ModelProvider.OPENAI


class _ClassBased(Middleware):
    """A middleware written before options existed."""

    def __init__(self):
        super().__init__(self._run)

    async def _run(self, call, messages, schema, tools):
        return await call(messages, schema, tools)


def _reply(**kwargs):
    return litellm.ModelResponse(
        choices=[{"message": {"content": "ok"}, "finish_reason": "stop"}]
    )


@pytest.fixture
def completion():
    with patch(
        "railtracks.llm.models._litellm_wrapper.litellm.completion",
        side_effect=_reply,
    ) as mock:
        yield mock


@pytest.fixture
def history():
    return MessageHistory([UserMessage("hi")])


def _set(**options):
    @rt.wrap_llm
    async def set_options(call, messages, schema, tools):
        return await call(messages, schema, tools, options=options)

    return set_options


async def test_options_replace_the_constructors_for_one_request(completion, history):
    model = _Model("gpt-4o", temperature=0.1, seed=1, user="u")
    override = ModelInvoker(
        model, [_set(temperature=0.9, seed=None, tool_choice="auto")]
    )

    await override.invoke(history)
    await ModelInvoker(model).invoke(history)

    first, second = (call.kwargs for call in completion.call_args_list)
    assert (first["temperature"], first["tool_choice"]) == (0.9, "auto")
    assert first["user"] == "u"
    assert "seed" not in first
    assert (second["temperature"], second["seed"]) == (0.1, 1)
    assert "tool_choice" not in second


async def test_options_pass_through_middleware_that_ignore_them(completion, history):
    seen = []

    @rt.wrap_llm
    async def read(call, messages, schema, tools):
        seen.append(dict(call.options))
        return await call(messages, schema, tools)

    chain = [
        _set(tool_choice="none", seed=1),
        rt.pre_llm(lambda messages, schema, tools: (messages, schema, tools)),
        rt.post_llm(lambda response: response),
        _ClassBased(),
        rt.prebuilt.middleware.Retry(2),
        _set(tool_choice="required"),
        read,
    ]
    await ModelInvoker(_Model("gpt-4o"), chain).invoke(history)

    assert seen == [{"tool_choice": "required", "seed": 1}]
    sent = completion.call_args.kwargs
    assert (sent["tool_choice"], sent["seed"]) == ("required", 1)


async def test_options_reach_a_streamed_call():
    requests = []
    real = litellm.completion

    def stream(**kwargs):
        requests.append(kwargs)
        return real(model="gpt-4o", messages=[], mock_response="ok", stream=True)

    agent = rt.agent_node(
        "Agent", llm=_Model("gpt-4o"), model_middleware=[_set(temperature=0.9)]
    )
    with patch(
        "railtracks.llm.models._litellm_wrapper.litellm.completion", side_effect=stream
    ):
        chunks = [chunk async for chunk in rt.astream(agent, "hi")]

    assert "".join(chunks) == "ok"
    assert (requests[0]["stream"], requests[0]["temperature"]) == (True, 0.9)


async def test_options_are_recorded_on_the_invocation(completion, history, monkeypatch):
    events = []

    async def record(event):
        events.append(event)

    monkeypatch.setattr(model_invoker, "emit", record)
    model = _Model("gpt-4o", temperature=0.1)
    for middleware in ([_set(tool_choice="required")], []):
        await ModelInvoker.create_with_llm_observe(model, middleware).invoke(history)

    invocations = [e for e in events if isinstance(e, LLMInvocationEvent)]
    assert [e.options for e in invocations] == [{"tool_choice": "required"}, None]


async def test_options_are_saved_with_the_session(completion, tmp_path):
    configure.reset_for_tests()
    configure_writers([JsonlWriter(tmp_path)])
    agent = rt.agent_node(
        "Agent", llm=_Model("gpt-4o"), model_middleware=[_set(tool_choice="none")]
    )
    await rt.Flow("options", entry_point=agent).ainvoke("hi")
    configure.shutdown()
    configure.reset_for_tests()

    [events_file] = tmp_path.glob("*.jsonl")
    events = [json.loads(line) for line in events_file.read_text().splitlines()]
    payloads = [e["payload"] for e in events if e["event_type"] == "llm.invocation"]
    assert [p["options"] for p in payloads] == [{"tool_choice": "none"}]


@pytest.mark.parametrize("name", ["tools", "stream", "api_key", "extra_headers"])
async def test_fixed_options_are_rejected_before_they_are_recorded(
    name, completion, history, monkeypatch
):
    events = []

    async def record(event):
        events.append(event)

    monkeypatch.setattr(model_invoker, "emit", record)
    monkeypatch.setattr("railtracks.middleware.chain.emit", record)
    invoker = ModelInvoker.create_with_llm_observe(
        _Model("gpt-4o"), [_set(**{name: "sk-secret"}), _ClassBased()]
    )

    with pytest.raises(ValueError, match=name):
        await invoker.invoke(history)

    completion.assert_not_called()
    assert "sk-secret" not in repr(events)


def test_with_options_runs_the_constructors_checks():
    with pytest.raises(UnsupportedHyperparameterError):
        _Model("gpt-4o").with_options({"reasoning_effort": "low"})

    claude = rt.llm.AnthropicLLM("claude-sonnet-4-5", temperature=0.5)
    with pytest.raises(MutuallyExclusiveHyperparametersError):
        claude.with_options({"top_p": 0.9})
    assert claude.with_options({"top_p": 0.9, "temperature": None}).top_p == 0.9
    assert (claude.temperature, claude.top_p) == (0.5, None)


async def test_a_model_without_options_says_so(history):
    class Custom(rt.llm.EchoLLM):
        with_options = rt.llm.ModelBase.with_options

    with pytest.raises(NotImplementedError, match="Custom does not support"):
        await ModelInvoker(Custom(), [_set(tool_choice="none")]).invoke(history)

    echoed = await ModelInvoker(rt.llm.EchoLLM(), [_set(tool_choice="none")]).invoke(
        history
    )
    assert isinstance(echoed, Response)
