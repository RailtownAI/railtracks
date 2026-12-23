"""A model announces itself once per session, however many round trips it makes."""

import asyncio
from collections import Counter

import pytest
import railtracks as rt
import railtracks.built_nodes.llm.model_invoker as model_invoker
from railtracks.context.central import get_session_id
from railtracks.events._base import SessionEventBase
from railtracks.events.llm import LLMCreationEvent, LLMInvocationEvent
from railtracks.llm import ToolCall
from railtracks.llm.history import MessageHistory


@pytest.fixture
def emitted(monkeypatch) -> list[tuple[str, SessionEventBase]]:
    """Every (session id, event) pair the model invoker emits."""
    seen: list[tuple[str, SessionEventBase]] = []
    emit = model_invoker.emit

    async def record(event):
        seen.append((get_session_id(), event))
        await emit(event)

    monkeypatch.setattr(model_invoker, "emit", record)
    return seen


def _creations_per_session(
    emitted: list[tuple[str, SessionEventBase]], llm_id: str
) -> list[int]:
    counts = Counter(
        session
        for session, event in emitted
        if isinstance(event, LLMCreationEvent) and event.llm_id == llm_id
    )
    return list(counts.values())


def _round_trips(emitted: list[tuple[str, SessionEventBase]]) -> int:
    return sum(isinstance(event, LLMInvocationEvent) for _, event in emitted)


def test_tool_loop_announces_its_model_once_in_every_run(emitted, mock_llm):
    @rt.function_node
    def secret() -> str:
        """Return the secret."""
        return "42"

    llm = mock_llm(
        requested_tool_calls=[ToolCall(name="secret", identifier="id_1", arguments={})]
    )
    agent = rt.agent_node("Agent", tool_nodes=[secret], llm=llm)

    flow = rt.Flow("tool-loop", entry_point=agent)
    flow.invoke("q")
    flow.invoke("q")

    assert _round_trips(emitted) == 4
    assert _creations_per_session(emitted, llm.id) == [1, 1]


def test_concurrent_agents_sharing_a_model_announce_it_once(emitted, mock_llm):
    llm = mock_llm(custom_response="hi")
    first = rt.agent_node("First", llm=llm)
    second = rt.agent_node("Second", llm=llm)

    @rt.function_node
    async def driver() -> None:
        await asyncio.gather(
            rt.call(first, user_input="q"), rt.call(second, user_input="q")
        )

    rt.Flow("shared-model", entry_point=driver).invoke()

    assert _round_trips(emitted) == 2
    assert _creations_per_session(emitted, llm.id) == [1]


def test_each_model_in_a_run_announces_itself(emitted, mock_llm):
    llms = [mock_llm(custom_response="a"), mock_llm(custom_response="b")]
    agents = [rt.agent_node(f"Agent {i}", llm=llm) for i, llm in enumerate(llms)]

    @rt.function_node
    async def driver() -> None:
        for agent in agents:
            await rt.call(agent, user_input="q")

    rt.Flow("two-models", entry_point=driver).invoke()

    assert [_creations_per_session(emitted, llm.id) for llm in llms] == [[1], [1]]


async def test_concurrent_runs_each_announce_a_shared_model(emitted, mock_llm):
    llm = mock_llm(custom_response="hi")
    agent = rt.agent_node("Agent", llm=llm)

    await asyncio.gather(
        rt.Flow("concurrent-a", entry_point=agent).ainvoke("q"),
        rt.Flow("concurrent-b", entry_point=agent).ainvoke("q"),
    )

    assert _creations_per_session(emitted, llm.id) == [1, 1]


async def test_calling_outside_a_session_does_not_use_up_the_first_run(
    monkeypatch, mock_llm
):
    announced: list[LLMCreationEvent] = []

    async def record(event):
        if isinstance(event, LLMCreationEvent):
            announced.append(event)

    monkeypatch.setattr(model_invoker, "emit", record)
    llm = mock_llm(custom_response="hi")

    # nothing can observe an announcement outside a session, so none is made
    await model_invoker.ModelInvoker(llm).invoke(MessageHistory())
    assert announced == []

    agent = rt.agent_node("Agent", llm=llm)
    await rt.Flow("after-outside", entry_point=agent).ainvoke("q")
    assert [event.llm_id for event in announced] == [llm.id]
