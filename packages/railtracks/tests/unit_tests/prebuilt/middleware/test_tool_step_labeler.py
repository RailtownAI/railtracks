from __future__ import annotations

from contextlib import closing
from unittest.mock import AsyncMock, Mock

import pytest
import railtracks as rt
import railtracks.context.central as central
from railtracks.context.central import ContextVarScopeManager
from railtracks.llm import ToolCall
from railtracks.observability import Event, configure
from railtracks.observability.writers.jsonl import JsonlWriter
from railtracks.prebuilt.middleware import ToolStepLabeler
from railtracks.prebuilt.middleware import tool_step_labeler as labeler_module
from railtracks.query import connect


class _CollectingWriter:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def start(self) -> None:
        pass

    def write(self, event: Event) -> None:
        self.events.append(event)

    def shutdown(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _clean_state():
    central.delete_globals()
    configure.reset_for_tests()
    yield
    central.delete_globals()
    configure.reset_for_tests()


def _register_session(session_id: str = "label-test") -> None:
    central.register_globals(
        session_id=session_id,
        rt_publisher=None,
        executor_config=rt.ExecutorConfig(),
        global_context_vars={},
    )


async def test_template_formatter_is_deterministic_and_unknown_tool_falls_back():
    labeler = ToolStepLabeler(
        formatters={"set_color": "Changed the chart colour to {color}"}
    )
    args = {"color": "blue"}

    first = await labeler._label("set_color", args, "changed")
    second = await labeler._label("set_color", args, "changed")
    unknown = await labeler._label("unknown_tool", args, "result")

    assert first == second == "Changed the chart colour to blue"
    assert unknown == "unknown_tool"


async def test_formatter_selects_the_requested_locale():
    labeler = ToolStepLabeler(
        locale="fr",
        formatters={
            "set_color": {
                "en": "Changed the chart colour to {color}",
                "fr": "Couleur du graphique changée : {color}",
            }
        },
    )

    label = await labeler._label("set_color", {"color": "blue"}, "ok")

    assert label == "Couleur du graphique changée : blue"


async def test_callable_receives_safe_read_only_arguments_and_unsafe_output_falls_back():
    received: list[dict[str, object]] = []

    def formatter(arguments):
        received.append(dict(arguments))
        with pytest.raises(TypeError):
            arguments["color"] = "red"
        return f"Changed the chart colour to {arguments['color']}"

    labeler = ToolStepLabeler(formatters={"set_color": formatter})
    label = await labeler._label(
        "set_color",
        {
            "color": "blue",
            "note": "please use my secret phrase",
            "api_key": "red",
        },
        "ok",
    )
    unsafe_labeler = ToolStepLabeler(
        formatters={"unsafe": lambda _: "Opened https://private.example/path"}
    )
    unsafe_label = await unsafe_labeler._label("unsafe", {}, "ok")

    assert received == [{"color": "blue"}]
    assert label == "Changed the chart colour to blue"
    assert unsafe_label == "unsafe"


def test_model_excerpts_are_bounded_and_redact_sensitive_values():
    args_excerpt, result_excerpt = labeler_module._label_excerpts(
        {
            "url": "https://user:pass@example.test/path",
            "token": "Bearer secret-token-123",
            "query": "lots of harmless content " * 100,
        },
        "See C:\\Users\\someone\\private.txt and mail me at person@example.com. " * 50,
        64,
    )

    assert len(args_excerpt) + len(result_excerpt) <= 64
    excerpts = args_excerpt + result_excerpt
    assert "https://" not in excerpts
    assert "secret-token-123" not in excerpts
    assert "C:\\Users" not in excerpts
    assert "person@example.com" not in excerpts


async def test_model_prompt_omits_sensitive_arguments_recursively(monkeypatch):
    labeler = ToolStepLabeler(model=Mock(), input_max_chars=2_000)
    call = AsyncMock(return_value=Mock(content="Searched safely"))
    monkeypatch.setattr(labeler_module, "call_node", call)

    await labeler._label(
        "lookup",
        {
            "query": "safe search term",
            "password": "saffron bicycle orbit 731",
            "options": {
                "credential": "copper meadow telescope 842",
                "limit": 5,
            },
            "records": [{"api_token": "mint glass comet 992", "action": "read"}],
        },
        "ok",
    )

    call.assert_awaited_once()
    prompt = call.await_args.args[1]
    assert "bicycle" not in prompt
    assert "copper meadow telescope 842" not in prompt
    assert "glass" not in prompt
    assert '"password"' not in prompt
    assert '"credential"' not in prompt
    assert '"api_token"' not in prompt
    assert '"query": "safe search term"' in prompt
    assert '"limit": 5' in prompt
    assert '"action": "read"' in prompt


async def test_model_prompt_omits_camel_case_and_plural_sensitive_keys(monkeypatch):
    labeler = ToolStepLabeler(model=Mock(), input_max_chars=4_000)
    call = AsyncMock(return_value=Mock(content="Fetched the account"))
    monkeypatch.setattr(labeler_module, "call_node", call)

    await labeler._label(
        "lookup",
        {
            "query": "safe account lookup",
            "accessToken": "violet mountain mirror 642",
            "clientSecret": "amber ribbon planet 851",
            "credentials": "silver meadow telescope 274",
            "api-keys": "bronze valley comet 963",
            "APIKey": "cobalt lantern garden 185",
        },
        "ok",
    )

    call.assert_awaited_once()
    prompt = call.await_args.args[1]
    for marker in ("mountain", "ribbon", "meadow", "valley", "lantern"):
        assert marker not in prompt
    for key in ("accessToken", "clientSecret", "credentials", "api-keys", "APIKey"):
        assert key not in prompt
    assert '"query": "safe account lookup"' in prompt


async def test_model_fallback_runs_once_and_writes_a_correlatable_event(monkeypatch):
    writer = _CollectingWriter()
    configure.configure_writers([writer])
    _register_session()
    labeler = ToolStepLabeler(model=Mock(), input_max_chars=40)
    call = AsyncMock(return_value=Mock(content="Searched the knowledge base"))
    monkeypatch.setattr(labeler_module, "call_node", call)
    tool_call = ToolCall(
        identifier="call-1", name="search", arguments={"query": "rate limits"}
    )

    with ContextVarScopeManager().enter_node("agent-node"):
        await labeler.after_tool_call(tool_call, {"query": "rate limits"}, "8 results")
        await labeler.after_tool_call(tool_call, {"query": "rate limits"}, "8 results")

    call.assert_awaited_once()
    assert call.await_args.args[0] is labeler._model
    (event,) = [event for event in writer.events if event.event_type == "tool.label"]
    assert event.payload == {
        "timestamp": event.payload["timestamp"],
        "spatial_parent_type": "node",
        "spatial_parent_node_id": "agent-node",
        "tool_call_id": "call-1",
        "tool_name": "search",
        "label": "Searched the knowledge base",
    }


async def test_model_failure_uses_plain_tool_name_and_does_not_raise(monkeypatch):
    writer = _CollectingWriter()
    configure.configure_writers([writer])
    _register_session()
    labeler = ToolStepLabeler(model=Mock())
    call = AsyncMock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(labeler_module, "call_node", call)
    tool_call = ToolCall(identifier="call-2", name="search", arguments={})

    with ContextVarScopeManager().enter_node("agent-node"):
        await labeler.after_tool_call(tool_call, {}, "result")

    (event,) = [event for event in writer.events if event.event_type == "tool.label"]
    assert event.payload["label"] == "search"


async def test_agent_tool_loop_invokes_model_fallback(mock_llm):
    @rt.function_node
    def search(query: str) -> str:
        """Search the docs for a query.

        Args:
            query: Search query.
        """
        return "8 results"

    writer = _CollectingWriter()
    configure.configure_writers([writer])
    labeler = ToolStepLabeler(
        model=mock_llm(custom_response="Searched the documentation")
    )
    agent = rt.agent_node(
        "Researcher",
        llm=mock_llm(
            requested_tool_calls=[
                ToolCall(
                    identifier="call-model",
                    name="search",
                    arguments={"query": "rate limits"},
                )
            ]
        ),
        tool_nodes=[search],
        model_middleware=[labeler],
    )

    response = rt.Flow("label-model-flow", agent).invoke("Find rate limits")

    assert response.message_history[-2].text == "8 results"
    (labeler_node,) = [
        event
        for event in writer.events
        if event.event_type == "node.creation"
        and event.payload["name"] == "ToolStepLabeler"
    ]
    (label_call,) = [
        event
        for event in writer.events
        if event.event_type == "llm.response"
        and event.payload["spatial_parent_node_id"] == labeler_node.payload["node_id"]
    ]
    assert label_call.payload["output"].text == "Searched the documentation"
    (event,) = [event for event in writer.events if event.event_type == "tool.label"]
    assert event.payload["tool_call_id"] == "call-model"
    assert event.payload["label"] == "Searched the documentation"


async def test_flow_records_label_and_keeps_original_tool_history(tmp_path, mock_llm):
    @rt.function_node
    def set_color(color: str) -> str:
        """Set the chart colour.

        Args:
            color: The chart colour.
        """
        return f"set:{color}"

    labeler = ToolStepLabeler(
        formatters={"set_color": "Changed the chart colour to {color}"}
    )
    agent = rt.agent_node(
        "Designer",
        llm=mock_llm(
            requested_tool_calls=[
                ToolCall(
                    identifier="call-3",
                    name="set_color",
                    arguments={"color": "blue"},
                )
            ]
        ),
        tool_nodes=[set_color],
        model_middleware=[labeler],
    )
    configure.configure_writers([JsonlWriter(tmp_path)])

    response = rt.Flow("label-flow", agent).invoke("make it blue")

    assert response.text == "Tool set_color returned: 'set:blue'\n"
    tool_messages = [
        message for message in response.message_history if message.role.value == "tool"
    ]
    assert [message.text for message in tool_messages] == ["set:blue"]
    (record,) = list(tmp_path.glob("*.jsonl"))
    (label,) = [
        event.payload
        for event in _read_events(record)
        if event.event_type == "tool.label"
    ]
    assert label["tool_call_id"] == "call-3"
    assert label["tool_name"] == "set_color"
    assert label["label"] == "Changed the chart colour to blue"
    assert label["spatial_parent_node_id"] is not None


def test_event_query_exposes_saved_tool_labels(tmp_path):
    pytest.importorskip("duckdb")
    record = tmp_path / "labels.jsonl"
    record.write_text(
        '{"event_id":"e1","event_type":"tool.label","scope_type":"session",'
        '"scope_id":"s1","stamp":"2026-01-01T00:00:00+00:00",'
        '"parent_scope_id":null,"payload":{"tool_call_id":"call-4",'
        '"tool_name":"search","label":"Searched the docs",'
        '"spatial_parent_type":"node","spatial_parent_node_id":"agent-1"}}\n',
        encoding="utf-8",
    )
    with closing(connect(record, ["tool"])) as query:
        row = query.con.execute(
            "SELECT tool_call_id, tool_name, label, spatial_parent_node_id FROM tool"
        ).fetchone()

    assert row == ("call-4", "search", "Searched the docs", "agent-1")


def _read_events(path):
    import json

    return [
        Event(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
