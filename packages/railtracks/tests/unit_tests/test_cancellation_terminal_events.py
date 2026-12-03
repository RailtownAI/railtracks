"""Terminal events for cancelled calls (#1844)."""

import asyncio
import importlib

import pytest
from railtracks.built_nodes.decisions import invoker as decision_invoker_module
from railtracks.built_nodes.decisions.invoker import invoke_decision
from railtracks.built_nodes.llm import model_invoker as model_invoker_module
from railtracks.built_nodes.llm.middleware import wrap_llm
from railtracks.built_nodes.llm.model_invoker import ModelInvoker
from railtracks.events import decision as decision_events
from railtracks.events import llm as llm_events
from railtracks.events import middleware as middleware_events
from railtracks.llm.history import MessageHistory
from railtracks.llm.providers import ModelProvider
from railtracks.middleware import chain as chain_module
from railtracks.middleware import core as core_middleware_module
from railtracks.middleware.core import Middleware
from railtracks.scope_manager import null_scope_manager

wrap_module = importlib.import_module(
    "railtracks.built_nodes.llm.middleware.wrap_llm",
)


class _Collector:
    def __init__(self):
        self.events = []

    async def __call__(self, event):
        self.events.append(event)


class _CancelModel:
    id = "cancel-model"

    def model_name(self):
        return "cancel-model"

    def model_provider(self):
        return ModelProvider.OPENAI

    def supports_streamed_tool_calling(self):
        return False

    def chat(self, messages):
        raise asyncio.CancelledError()

    def chat_with_tools(self, messages, tools):
        raise asyncio.CancelledError()


@pytest.mark.asyncio
async def test_cancelled_llm_call_emits_terminal_event(monkeypatch):
    collector = _Collector()
    monkeypatch.setattr(model_invoker_module, "emit", collector)
    monkeypatch.setattr(model_invoker_module, "get_stream_queue", lambda: None)
    monkeypatch.setattr(wrap_module, "emit", collector)

    invoker = ModelInvoker.create_with_llm_observe(_CancelModel())
    with pytest.raises(asyncio.CancelledError):
        await invoker.invoke(MessageHistory())

    failures = [
        event
        for event in collector.events
        if isinstance(event, llm_events.LLMFailureEvent)
    ]
    assert failures and failures[0].cancelled is True


@pytest.mark.asyncio
async def test_cancelled_decision_call_emits_terminal_event(monkeypatch):
    collector = _Collector()
    monkeypatch.setattr(decision_invoker_module, "emit", collector)
    monkeypatch.setattr(decision_invoker_module, "is_context_active", lambda: True)
    monkeypatch.setattr(
        decision_invoker_module,
        "has_enclosing_node",
        lambda scope: True,
    )
    monkeypatch.setattr(decision_invoker_module, "get_current_scope", lambda: None)
    monkeypatch.setattr(
        decision_invoker_module,
        "describe_questions",
        lambda schema: {},
    )

    class Model:
        model_name = "cancel-model"

        async def aask(self, state, schema):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await invoke_decision(Model(), "state", object())

    failures = [
        event
        for event in collector.events
        if isinstance(event, decision_events.DecisionFailureEvent)
    ]
    assert failures and failures[0].cancelled is True


@pytest.mark.asyncio
async def test_cancelled_middleware_call_emits_terminal_event(monkeypatch):
    collector = _Collector()
    monkeypatch.setattr(chain_module, "emit", collector)
    monkeypatch.setattr(core_middleware_module, "emit", collector)

    async def boom(call, *args, **kwargs):
        raise asyncio.CancelledError()

    async def inner():
        return None

    scoped = chain_module._scoped(
        Middleware(boom),
        inner,
        lambda: null_scope_manager(),
    )
    with pytest.raises(asyncio.CancelledError):
        await scoped()

    failures = [
        event
        for event in collector.events
        if isinstance(event, middleware_events.MiddlewareFailureEvent)
    ]
    assert failures and failures[0].cancelled is True


@pytest.mark.asyncio
async def test_cancelled_model_middleware_call_emits_terminal_event(monkeypatch):
    collector = _Collector()
    monkeypatch.setattr(wrap_module, "emit", collector)

    @wrap_llm
    async def cancelled(call, message_history, schema, tools):
        raise asyncio.CancelledError()

    wrapped = cancelled.wrap(None)
    with pytest.raises(asyncio.CancelledError):
        await wrapped(MessageHistory(), None, None)

    failures = [
        event
        for event in collector.events
        if isinstance(event, middleware_events.MiddlewareModelFailureEvent)
    ]
    assert failures and failures[0].cancelled is True
