"""Unit tests for the prebuilt ConversationMemory middleware."""

from __future__ import annotations

import asyncio

import pytest
import railtracks as rt
from railtracks.built_nodes.llm.llm_helpers import create_message_history
from railtracks.built_nodes.llm.response import StringResponse
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import (
    AssistantMessage,
    Message,
    Role,
    ToolMessage,
    UserMessage,
)
from railtracks.llm.response import Response
from railtracks.middleware import Middleware, wrap_node
from railtracks.prebuilt.middleware.conversation_memory import (
    ConversationMemory,
    _continues,
)


def test_conversation_memory_is_a_plain_middleware():
    assert isinstance(ConversationMemory(), Middleware)


def test_conversation_memory_exported_flat_without_global_store():
    import railtracks.prebuilt.middleware as pm
    from railtracks.prebuilt.middleware import (
        ConversationMemory as PublicMemory,
    )

    assert PublicMemory is ConversationMemory
    assert not hasattr(pm, "GLOBAL_CONVERSATION_STORE")


@pytest.mark.asyncio
async def test_first_call_stores_response_history_in_session_context():
    memory = ConversationMemory()

    async def mock_node(user_input: str):
        history = MessageHistory([UserMessage(user_input), AssistantMessage("Hello!")])
        return StringResponse("Hello!", history)

    wrapped = memory.wrap(mock_node)

    with rt.Session() as s:
        result = await wrapped("Hi there")
        assert result.text == "Hello!"

        # Verify history is injected into the session variable
        session_hist = s.context.get(memory.context_key)
        assert session_hist is not None
        assert len(session_hist) == 2
        assert session_hist[0].text == "Hi there"
        assert session_hist[1].text == "Hello!"

        # Verify get_history helper returns the session history
        assert memory.get_history() == session_hist


@pytest.mark.asyncio
async def test_subsequent_calls_append_to_history():
    memory = ConversationMemory()
    received_inputs: list[object] = []

    async def mock_node(user_input):
        received_inputs.append(user_input)
        if isinstance(user_input, str):
            history = MessageHistory(
                [UserMessage(user_input), AssistantMessage(f"Echo: {user_input}")]
            )
        else:
            history = MessageHistory([*user_input, AssistantMessage("Second reply")])
        return StringResponse("Reply", history)

    wrapped = memory.wrap(mock_node)

    with rt.Session() as s:
        # Turn 1
        await wrapped("What is your name?")
        assert received_inputs[0] == "What is your name?"

        # Turn 2
        await wrapped("What did I just ask?")
        turn_2_input = received_inputs[1]
        assert isinstance(turn_2_input, MessageHistory)
        assert len(turn_2_input) == 3
        assert turn_2_input[0].text == "What is your name?"
        assert turn_2_input[1].text == "Echo: What is your name?"
        assert turn_2_input[2].text == "What did I just ask?"

        # Check session context after turn 2
        session_hist = s.context.get(memory.context_key)
        assert len(session_hist) == 4
        assert session_hist[3].text == "Second reply"


@pytest.mark.asyncio
async def test_custom_context_key():
    memory = ConversationMemory(context_key="my_chat")

    async def mock_node(user_input: str):
        history = MessageHistory([UserMessage(user_input), AssistantMessage("ack")])
        return StringResponse("ack", history)

    wrapped = memory.wrap(mock_node)

    with rt.Session() as s:
        await wrapped("Msg 1")
        assert s.context.get("my_chat") is not None
        assert len(s.context.get("my_chat")) == 2
        assert "conversation_history" not in s.context.keys()


@pytest.mark.asyncio
async def test_default_instance_ignores_bare_conversation_history_key():
    """A default instance owns its generated key and never reads the bare one."""
    memory = ConversationMemory()
    seen: list[object] = []

    async def mock_node(user_input):
        seen.append(user_input)
        return StringResponse("ack", MessageHistory([AssistantMessage("ack")]))

    wrapped = memory.wrap(mock_node)

    stray = MessageHistory([UserMessage("not mine"), AssistantMessage("not mine")])
    with rt.Session(context={"conversation_history": stray}):
        await wrapped("Hi")

    assert seen == ["Hi"]


@pytest.mark.asyncio
async def test_preloaded_session_context():
    preloaded = MessageHistory(
        [
            UserMessage("Preloaded question"),
            AssistantMessage("Preloaded answer"),
        ]
    )
    memory = ConversationMemory(context_key="seeded_chat")
    received_inputs: list[object] = []

    async def mock_node(user_input):
        received_inputs.append(user_input)
        history = MessageHistory([*user_input, AssistantMessage("ack")])
        return StringResponse("ack", history)

    wrapped = memory.wrap(mock_node)

    # Seeding requires an explicit context_key: a default instance's generated key
    # is not addressable from outside.
    with rt.Session(context={"seeded_chat": preloaded}):
        await wrapped("New question")
        first_input = received_inputs[0]
        assert isinstance(first_input, MessageHistory)
        assert len(first_input) == 3
        assert first_input[0].text == "Preloaded question"
        assert first_input[1].text == "Preloaded answer"
        assert first_input[2].text == "New question"


@pytest.mark.asyncio
async def test_clear_method():
    memory = ConversationMemory()

    async def mock_node(user_input: str):
        history = MessageHistory([UserMessage(user_input), AssistantMessage("ack")])
        return StringResponse("ack", history)

    wrapped = memory.wrap(mock_node)

    with rt.Session() as s:
        await wrapped("Hi")
        assert s.context.get(memory.context_key) is not None

        memory.clear()
        assert memory.context_key not in s.context.keys()
        assert memory.get_history() is None


@pytest.mark.asyncio
async def test_max_messages_limit():
    memory = ConversationMemory(max_messages=2)

    async def mock_node(user_input):
        history = MessageHistory(
            [
                UserMessage("1"),
                AssistantMessage("2"),
                UserMessage("3"),
                AssistantMessage("4"),
            ]
        )
        return StringResponse("4", history)

    wrapped = memory.wrap(mock_node)

    with rt.Session() as s:
        await wrapped("input")
        session_hist = s.context.get(memory.context_key)
        assert len(session_hist) == 2
        assert session_hist[0].text == "3"
        assert session_hist[1].text == "4"


@pytest.mark.asyncio
async def test_keyword_arguments_support():
    memory = ConversationMemory()

    async def mock_node(user_input):
        if isinstance(user_input, str):
            history = MessageHistory(
                [UserMessage(user_input), AssistantMessage(f"Echo: {user_input}")]
            )
        else:
            history = MessageHistory([*user_input, AssistantMessage("Echo")])
        return StringResponse("Reply", history)

    wrapped = memory.wrap(mock_node)

    with rt.Session() as s:
        await wrapped(user_input="First message")
        assert len(s.context.get(memory.context_key)) == 2

        await wrapped(user_input="Second message")
        assert len(s.context.get(memory.context_key)) == 4


class _FakeEchoModel:
    def __init__(self):
        self.seen_messages: list[MessageHistory] = []

    def chat(self, messages):
        self.seen_messages.append(MessageHistory(messages))
        last = messages[-1].text
        return Response(
            message=Message(role=Role.assistant, content=f"Processed: {last}")
        )

    id = "fake-echo-model"

    def model_name(self):
        return "fake-echo-model"

    def model_provider(self):
        return "fake-provider"


@pytest.mark.asyncio
async def test_end_to_end_agent_node_with_conversation_memory():
    fake_model = _FakeEchoModel()
    memory = ConversationMemory()

    chat_agent = rt.agent_node(
        "ChatAgent",
        llm=fake_model,
        middleware=[memory],
    )

    flow = rt.Flow("chat-flow", entry_point=chat_agent)

    # Turn 1
    res1 = await flow.ainvoke("What is your name?")
    assert res1.text == "Processed: What is your name?"
    assert len(fake_model.seen_messages[0]) == 1  # UserMessage

    # Turn 2
    res2 = await flow.ainvoke("What did I just ask?")
    assert res2.text == "Processed: What did I just ask?"
    # The second model call should have seen Turn 1's user msg, assistant msg, and Turn 2's user msg
    turn2_messages = fake_model.seen_messages[1]
    assert len(turn2_messages) == 3
    assert turn2_messages[0].text == "What is your name?"
    assert turn2_messages[1].text == "Processed: What is your name?"
    assert turn2_messages[2].text == "What did I just ask?"


@pytest.mark.asyncio
async def test_flow_connection_reaches_injected_session_context():
    fake_model = _FakeEchoModel()
    memory = ConversationMemory()

    chat_agent = rt.agent_node(
        "ChatAgentConn",
        llm=fake_model,
        middleware=[memory],
    )

    flow = rt.Flow("chat-flow-conn", entry_point=chat_agent)
    conn = flow.connect()

    res = await conn.ainvoke("Hello from connection")
    assert res.text == "Processed: Hello from connection"

    # Context is reachable on the FlowConnection as session variable
    hist = conn.context.get(memory.context_key)
    assert hist is not None
    assert len(hist) == 2
    assert hist[0].text == "Hello from connection"


def test_sync_flow_invoke_with_conversation_memory():
    fake_model = _FakeEchoModel()
    memory = ConversationMemory()

    sync_chat_agent = rt.agent_node(
        "SyncChatAgent",
        llm=fake_model,
        middleware=[memory],
    )

    flow = rt.Flow("sync-chat-flow", entry_point=sync_chat_agent)

    res1 = flow.invoke("Hello")
    assert res1.text == "Processed: Hello"

    res2 = flow.invoke("World")
    assert res2.text == "Processed: World"
    assert len(fake_model.seen_messages[1]) == 3


@pytest.mark.asyncio
async def test_two_agents_in_one_flow_have_different_memory():
    fake_model = _FakeEchoModel()
    memory_researcher = ConversationMemory()
    memory_writer = ConversationMemory()

    researcher = rt.agent_node(
        "Researcher",
        llm=fake_model,
        middleware=[memory_researcher],
    )
    writer = rt.agent_node(
        "Writer",
        llm=fake_model,
        middleware=[memory_writer],
    )

    # Verify each memory instance has its own unique context key
    assert memory_researcher.context_key != memory_writer.context_key

    # Run both agents within the same session
    with rt.Session() as s:
        # Researcher turn 1 and turn 2
        await rt.call(researcher, "Find market trends")
        await rt.call(researcher, "Summarize what you found")

        # Writer turn 1 inside the same session context
        await rt.call(writer, "Write an intro")

        # Researcher should have its own 4 messages
        researcher_hist = s.context.get(memory_researcher.context_key)
        assert len(researcher_hist) == 4
        assert researcher_hist[0].text == "Find market trends"

        # Writer should have only its OWN 2 messages
        writer_hist = s.context.get(memory_writer.context_key)
        assert len(writer_hist) == 2
        assert writer_hist[0].text == "Write an intro"

        # Verify they did not collide or share memory
        assert researcher_hist != writer_hist


@pytest.mark.asyncio
async def test_two_agents_can_share_memory_with_explicit_context_key():
    fake_model = _FakeEchoModel()
    mem1 = ConversationMemory(context_key="shared_chat")
    mem2 = ConversationMemory(context_key="shared_chat")

    assert mem1.context_key == "shared_chat"
    assert mem2.context_key == "shared_chat"

    rt.agent_node("AgentA", llm=fake_model, middleware=[mem1])
    rt.agent_node("AgentB", llm=fake_model, middleware=[mem2])

    # Because context_key was explicit, binding agent name does not overwrite it
    assert mem1.context_key == "shared_chat"
    assert mem2.context_key == "shared_chat"


def test_blank_context_key_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        ConversationMemory(context_key="")
    with pytest.raises(ValueError, match="non-empty"):
        ConversationMemory(context_key="   ")


def test_negative_max_messages_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        ConversationMemory(max_messages=-1)


def test_zero_max_messages_means_no_limit():
    memory = ConversationMemory(max_messages=0)
    existing = MessageHistory([UserMessage("q1"), AssistantMessage("a1")])

    combined = memory._combine_history(existing, "q2")
    assert [m.text for m in combined] == ["q1", "a1", "q2"]


@pytest.mark.asyncio
async def test_refed_history_is_not_duplicated():
    memory = ConversationMemory()

    async def mock_node(user_input):
        history = MessageHistory(
            [UserMessage(user_input)] if isinstance(user_input, str) else user_input
        )
        history.append(AssistantMessage("ok"))
        return StringResponse("ok", history)

    wrapped = memory.wrap(mock_node)

    with rt.Session():
        await wrapped("first turn")
        assert len(memory.get_history()) == 2

        # A caller re-feeding the history it just read back must not double it.
        await wrapped(memory.get_history())
        assert len(memory.get_history()) == 3


@pytest.mark.asyncio
async def test_lock_outermost_serializes_concurrent_turns():
    """One instance assumes sequential turns; Lock is the documented way to share one."""
    from railtracks.prebuilt.middleware.lock import Lock

    async def mock_node(user_input):
        history = MessageHistory(
            [UserMessage(user_input)] if isinstance(user_input, str) else user_input
        )
        await asyncio.sleep(0)
        history.append(AssistantMessage("ack"))
        return StringResponse("ack", history)

    unlocked = ConversationMemory()
    locked = ConversationMemory()

    with rt.Session():
        bare = unlocked.wrap(mock_node)
        await asyncio.gather(bare("A"), bare("B"))
        # Without serialization both turns read the same prior history and one write wins.
        assert len(unlocked.get_history()) == 2

        guarded = Lock().wrap(locked.wrap(mock_node))
        await asyncio.gather(guarded("A"), guarded("B"))
        assert len(locked.get_history()) == 4


@pytest.mark.asyncio
async def test_coupled_agent_keeps_the_callers_memory_handle():
    fake_model = _FakeEchoModel()
    memory = ConversationMemory()
    agent = rt.agent_node("ChatAgent", llm=fake_model, middleware=[memory])

    @wrap_node
    async def passthrough(call, *args, **kwargs):
        return await call(*args, **kwargs)

    coupled = rt.couple(agent, middleware=[passthrough])
    flow = rt.Flow("coupled-memory-flow", entry_point=coupled)

    await flow.ainvoke("first")
    await flow.ainvoke("second")

    assert coupled._user_middleware[1] is memory
    assert len(fake_model.seen_messages[1]) == 3
    assert [m.text for m in memory.get_history()] == [
        "first",
        "Processed: first",
        "second",
        "Processed: second",
    ]


@pytest.mark.asyncio
async def test_a_mixed_list_is_rejected_on_every_turn():
    memory = ConversationMemory()

    async def mock_node(user_input):
        history = create_message_history(user_input)
        history.append(AssistantMessage("ok"))
        return StringResponse("ok", history)

    wrapped = memory.wrap(mock_node)
    mixed = [UserMessage("and"), "this"]

    with rt.Session():
        with pytest.raises(ValueError, match="only Messages"):
            await wrapped(mixed)
        await wrapped("Hello")
        with pytest.raises(ValueError, match="only Messages"):
            await wrapped(mixed)
        assert [m.text for m in memory.get_history()] == ["Hello", "ok"]


def test_tool_results_for_different_calls_are_not_the_same_turn():
    stored = MessageHistory([ToolMessage("OK", tool_call_id="c1", name="f")])

    assert _continues(stored, [ToolMessage("OK", tool_call_id="c1", name="f")])
    assert not _continues(stored, [ToolMessage("OK", tool_call_id="c2", name="f")])
    assert not _continues(stored, [ToolMessage("OK", tool_call_id="c1", name="g")])
