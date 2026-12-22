from unittest.mock import AsyncMock

from railtracks.llm import (
    AssistantMessage,
    MessageHistory,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from railtracks.prebuilt.middleware import ToolStepLabeler
from railtracks.prebuilt.middleware import tool_step_labeler as labeler_module


def test_formatters_receive_full_arguments_and_result():
    labeler = ToolStepLabeler(
        formatters={
            "set_color": "Changed the {target} colour to {color}",
            "search": lambda args, result: f"Found {result}",
            "broken": "{missing}",
        }
    )
    assert labeler._label("set_color", {"target": "chart", "color": "blue"}, "ok") == (
        "Changed the chart colour to blue"
    )
    assert labeler._label("search", {}, "(8 results)") == "Found (8 results)"
    assert labeler._label("broken", {}, "") == "broken"
    assert labeler._label("unknown", {}, "") == "unknown"


async def test_history_labels_reused_ids_without_mutating_messages(monkeypatch):
    labeler = ToolStepLabeler(
        formatters={"search": lambda args, result: f"{args['q']}: {result}"}
    )
    cache = set()
    monkeypatch.setattr(labeler, "_labels_for_run", lambda history: cache)
    emit = AsyncMock()
    monkeypatch.setattr(labeler_module, "emit", emit)
    history = MessageHistory(
        [
            AssistantMessage(
                ToolCall(identifier="same", name="search", arguments={"q": "first"})
            ),
            ToolMessage("one", tool_call_id="same", name="search"),
            AssistantMessage(
                ToolCall(identifier="same", name="search", arguments={"q": "second"})
            ),
            ToolMessage("two", tool_call_id="same", name="search"),
        ]
    )
    original = str(history)
    call = AsyncMock(return_value="response")
    assert await labeler._middleware_fn(call, history, None, None) == "response"
    await labeler._middleware_fn(call, history, None, None)
    assert [item.args[0].label for item in emit.await_args_list] == [
        "first: one",
        "second: two",
    ]
    assert str(history) == original
    call.assert_awaited_with(history, None, None)


async def test_emit_failure_does_not_interrupt_model(monkeypatch):
    labeler = ToolStepLabeler()
    monkeypatch.setattr(
        labeler_module, "emit", AsyncMock(side_effect=RuntimeError("failed"))
    )
    history = MessageHistory([ToolMessage("error", tool_call_id="id", name="search")])
    call = AsyncMock(return_value="ok")
    assert await labeler._middleware_fn(call, history, None, None) == "ok"


def test_error_templates_fall_back_but_callables_receive_result():
    error = "There was an error during tool execution: RuntimeError('failed')"
    labeler = ToolStepLabeler(
        formatters={"change": "Changed {target}", "search": lambda args, result: result}
    )
    assert labeler._label("change", {"target": "chart"}, error) == "change"
    assert labeler._label("search", {}, error) == error


def test_label_length_is_capped_for_templates_callables_and_fallbacks():
    labeler = ToolStepLabeler(
        formatters={"search": "Searched for {q}", "read": lambda args, result: result}
    )
    for label in (
        labeler._label("search", {"q": "x" * 300}, ""),
        labeler._label("read", {}, "x" * 300),
        labeler._label("x" * 300, {}, ""),
    ):
        assert len(label) == 200
        assert label.endswith("…")
    assert labeler._label("read", {}, "x" * 200) == "x" * 200


def test_flow_emits_label_and_preserves_result(tmp_path, mock_llm):
    import json

    import railtracks as rt
    from railtracks.observability import configure
    from railtracks.observability.writers.jsonl import JsonlWriter

    @rt.function_node
    def set_color(target: str, color: str) -> str:
        """Set the colour of a target.

        Args:
            target: The target to change.
            color: The new colour.
        """
        return f"set:{color}"

    configure.configure_writers([JsonlWriter(tmp_path)])
    try:
        agent = rt.agent_node(
            "Designer",
            llm=mock_llm(
                requested_tool_calls=[
                    ToolCall(
                        identifier="call-3",
                        name="set_color",
                        arguments={"target": "chart", "color": "blue"},
                    )
                ]
            ),
            tool_nodes=[set_color],
            model_middleware=[
                ToolStepLabeler(
                    formatters={"set_color": "Changed the {target} colour to {color}"}
                )
            ],
        )
        history = MessageHistory(
            [
                UserMessage("Make the chart red"),
                AssistantMessage(
                    ToolCall(
                        identifier="call-3",
                        name="set_color",
                        arguments={"target": "chart", "color": "red"},
                    )
                ),
                ToolMessage("set:red", tool_call_id="call-3", name="set_color"),
                UserMessage("Make the chart blue"),
            ]
        )
        response = rt.Flow("label-flow", agent).invoke(history)
        assert [
            m.text for m in response.message_history if isinstance(m, ToolMessage)
        ] == ["set:red", "set:blue"]
        (record,) = tmp_path.glob("*.jsonl")
        events = [
            json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()
        ]
        (label,) = [e["payload"] for e in events if e["event_type"] == "tool.label"]
        assert label["tool_call_id"] == "call-3"
        assert label["label"] == "Changed the chart colour to blue"
        assert label["spatial_parent_node_id"] is not None
    finally:
        configure.reset_for_tests()
