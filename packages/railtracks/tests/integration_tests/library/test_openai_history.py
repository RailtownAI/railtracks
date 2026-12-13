import json

import pytest
import railtracks as rt


@pytest.mark.asyncio
async def test_continue_exported_tool_conversation(mock_llm):
    def weather() -> str:
        """Read the current weather."""
        return "sunny"

    call = rt.llm.ToolCall(identifier="call_1", name="weather", arguments={})
    agent = rt.agent_node(
        name="weather-agent",
        llm=mock_llm(requested_tool_calls=[call]),
        tool_nodes=[rt.function_node(weather)],
    )
    first = await rt.Flow("weather", agent).ainvoke("Weather?")
    saved = json.loads(json.dumps(first.to_openai()))
    assert [m["role"] for m in saved] == ["user", "assistant", "tool", "assistant"]
    assert saved[2]["tool_call_id"] == "call_1"

    history = rt.llm.MessageHistory.from_openai(saved)
    history.append(rt.llm.UserMessage("And tomorrow?"))
    follow_up = rt.agent_node(name="follow-up", llm=mock_llm(custom_response="rain"))
    second = await rt.Flow("forecast", follow_up).ainvoke(history)
    assert second.to_openai() == [
        *saved,
        {"role": "user", "content": "And tomorrow?"},
        {"role": "assistant", "content": "rain"},
    ]
    assert first.to_openai() == saved
