"""An `rt.astream` closes its run however the reader leaves it: read to the end, broken
out of, or cancelled. Each case must leave the caller's context clear and no task running."""

import asyncio
import threading

import pytest
import railtracks as rt
from railtracks.context.central import is_context_active, is_context_present
from railtracks.context.stream import StreamTasks, bind_stream
from railtracks.llm.message import AssistantMessage
from railtracks.llm.response import Response
from railtracks.observability import Event, configure, configure_writers


class _Collecting:
    def __init__(self):
        self.events: list[Event] = []

    def start(self):
        pass

    def write(self, event: Event):
        self.events.append(event)

    def shutdown(self):
        pass


@pytest.fixture
def writer():
    w = _Collecting()
    configure_writers([w])
    yield w
    configure.reset_for_tests()


@pytest.fixture
def slow_llm(mock_llm):
    """An LLM that streams "a", pauses, then streams "b" and its final response."""

    class _SlowLLM(mock_llm):
        async def _astream_chat(self, messages, **kwargs):
            yield "a"
            await asyncio.sleep(0.2)
            yield "b"
            yield Response(
                message=AssistantMessage(content="ab"),
                message_info=self.mocked_message_info,
            )

    return _SlowLLM


def _completed(events: list[Event]) -> list[Event]:
    return [e for e in events if e.event_type == "session.completed"]


async def _settle(timeout: float = 2.0) -> list[asyncio.Task]:
    """Waits for every task but the current one to finish; returns any still running."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if not others or loop.time() >= deadline:
            return others
        await asyncio.sleep(0.01)


def _agent(llm: rt.llm.ModelBase):
    return rt.agent_node(name="Streamer", system_message="stream", llm=llm)


async def test_a_fully_read_stream_closes_its_run(writer, mock_llm):
    stream = rt.astream(_agent(mock_llm(custom_response="Echo")), user_input="go")
    chunks = [chunk async for chunk in stream]

    assert chunks == ["E", "c", "h", "o"]
    assert stream.result.text == "Echo"
    assert not is_context_present()
    assert await _settle() == []
    assert [e.payload["status"] for e in _completed(writer.events)] == ["success"]


async def test_aclose_before_iteration_does_not_start_a_run(writer, mock_llm):
    stream = rt.astream(_agent(mock_llm()), user_input="go")
    await stream.aclose()
    await stream.aclose()
    assert [chunk async for chunk in stream] == []
    with pytest.raises(asyncio.CancelledError):
        await stream
    assert not writer.events


@pytest.mark.parametrize("already_cancelled", [True, False])
async def test_parent_cancels_child_before_driver_starts(
    already_cancelled, writer, mock_llm
):
    parent = StreamTasks()
    child = rt.astream(_agent(mock_llm()), user_input="go")
    with bind_stream(parent):
        if already_cancelled:
            parent.cancel()
        else:
            # Queue cancellation ahead of the driver's first step.
            asyncio.get_running_loop().call_soon(parent.cancel)
        assert [chunk async for chunk in child] == []

    with pytest.raises(asyncio.CancelledError):
        await child
    with pytest.raises(asyncio.CancelledError):
        _ = child.result
    assert not writer.events


async def test_aclose_after_completion_preserves_result(writer, mock_llm):
    async with rt.astream(_agent(mock_llm(custom_response="ok")), "go") as stream:
        result = await stream
    await stream.aclose()
    assert stream.result is result
    assert [e.payload["status"] for e in _completed(writer.events)] == ["success"]


async def test_aclose_wakes_a_reader_waiting_for_the_first_chunk(mock_llm):
    started = asyncio.Event()

    class Waiting(mock_llm):
        async def _astream_chat(self, messages):
            started.set()
            await asyncio.Event().wait()
            yield "unreachable"

    stream = rt.astream(_agent(Waiting()), "go")
    pending = asyncio.create_task(anext(stream, None))
    await asyncio.wait_for(started.wait(), timeout=2)
    await stream.aclose()
    assert await asyncio.wait_for(pending, timeout=2) is None
    assert await _settle() == []


async def test_close_does_not_read_past_a_late_chunk(mock_llm):
    closed = asyncio.Event()
    resumed = asyncio.Event()

    class LateChunk(mock_llm):
        async def _astream_chat(self, messages):
            try:
                yield "first"
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "late"
                resumed.set()
            finally:
                await asyncio.sleep(0)
                closed.set()

    stream = rt.astream(_agent(LateChunk()), "go")
    assert await anext(stream) == "first"
    await stream.aclose()
    assert closed.is_set()
    assert not resumed.is_set()


@pytest.mark.parametrize("explicit", [True, False], ids=["aclose", "context-exit"])
async def test_close_stops_the_provider_before_tool_dispatch(
    writer, mock_llm, explicit
):
    released = asyncio.Event()
    stopped = asyncio.Event()
    calls = []

    class Controlled(mock_llm):
        async def _astream_chat_with_tools(self, messages, tools):
            calls.append("model")
            try:
                yield "first"
                yield "buffered"
                try:
                    await released.wait()
                except asyncio.CancelledError:
                    if not explicit:
                        raise
                    # A provider can return a late tool call even after cancellation.
                call = rt.llm.ToolCall(identifier="1", name="mark", arguments={})
                yield Response(message=AssistantMessage([call]))
            finally:
                stopped.set()

    @rt.function_node
    def mark() -> str:
        """Record a tool invocation."""
        calls.append("tool")
        return "ok"

    agent = rt.agent_node("Controlled", llm=Controlled(), tool_nodes=[mark])
    try:
        async with rt.astream(agent, "go") as stream:
            assert await anext(stream) == "first"
            if explicit:
                await asyncio.gather(stream.aclose(), stream.aclose())
                assert stopped.is_set()
        assert stopped.is_set()
        assert [chunk async for chunk in stream] == []
        with pytest.raises(asyncio.CancelledError):
            await stream
        completed = _completed(writer.events)
        assert len(completed) == 1
        assert completed[0].payload["status"] == "failure"
        assert "cancel" in completed[0].payload["error"].lower()
    finally:
        released.set()
    assert await _settle() == []
    assert calls == ["model"]


async def test_close_during_a_tool_stops_the_next_model_turn(mock_llm):
    started = asyncio.Event()
    stopped = asyncio.Event()
    calls = []

    @rt.function_node
    async def pause() -> str:
        """Wait for the caller to stop this tool."""
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return "done"

    class ToolModel(mock_llm):
        async def _astream_chat_with_tools(self, messages, tools):
            calls.append("model")
            yield "calling"
            call = rt.llm.ToolCall(identifier="1", name="pause", arguments={})
            yield Response(message=AssistantMessage([call]))

    agent = rt.agent_node("ToolModel", llm=ToolModel(), tool_nodes=[pause])
    stream = rt.astream(agent, "go")
    assert await anext(stream) == "calling"
    await asyncio.wait_for(started.wait(), timeout=2)
    await stream.aclose()
    assert stopped.is_set()
    assert await _settle() == []
    assert calls == ["model"]


async def test_closing_a_nested_stream_leaves_sibling_running(slow_llm):
    agent = _agent(slow_llm())

    @rt.function_node
    async def entry() -> str:
        one = rt.astream(agent, "first")
        two = rt.astream(agent, "second")
        assert await asyncio.gather(anext(one), anext(two)) == ["a", "a"]
        await one.aclose()
        return (await two).text

    assert await rt.call(entry) == "ab"
    assert await _settle() == []


async def test_sync_tool_can_finish_without_sending_its_result(mock_llm):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    calls = []

    @rt.function_node
    def wait_for_release() -> str:
        """Hold the worker thread until the test releases it."""
        started.set()
        release.wait(5)
        finished.set()
        return "late result"

    class ToolModel(mock_llm):
        async def _astream_chat_with_tools(self, messages, tools):
            calls.append("model")
            yield "calling"
            call = rt.llm.ToolCall(
                identifier="1", name="wait_for_release", arguments={}
            )
            yield Response(message=AssistantMessage([call]))

    agent = rt.agent_node("ToolModel", llm=ToolModel(), tool_nodes=[wait_for_release])
    stream = rt.astream(agent, "go")
    try:
        assert await anext(stream) == "calling"
        assert await asyncio.to_thread(started.wait, 2)
        await asyncio.wait_for(stream.aclose(), timeout=2)
        assert not finished.is_set()
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 2)
    assert await _settle() == []
    assert calls == ["model"]


async def test_cancelling_the_loop_body_closes_the_stream(mock_llm):
    reading = asyncio.Event()
    closed = asyncio.Event()

    class Paused(mock_llm):
        async def _astream_chat(self, messages):
            try:
                yield "first"
                await asyncio.Event().wait()
            finally:
                closed.set()

    async def read():
        async with rt.astream(_agent(Paused()), "go") as stream:
            async for _ in stream:
                reading.set()
                await asyncio.Event().wait()

    reader = asyncio.create_task(read())
    await asyncio.wait_for(reading.wait(), timeout=2)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert closed.is_set()
    assert await _settle() == []


async def test_breaking_out_of_a_stream_still_closes_its_run(writer, mock_llm):
    stream = rt.astream(_agent(mock_llm(custom_response="abcdef")), user_input="go")
    async for _ in stream:
        break

    assert not is_context_present()
    assert not is_context_active()
    assert await _settle() == []
    # the run is not cancelled by the break: it finishes and records its real outcome
    assert [e.payload["status"] for e in _completed(writer.events)] == ["success"]


async def test_a_stream_abandoned_inside_a_node_ends_with_its_session(slow_llm):
    @rt.function_node
    async def entry() -> str:
        """Returns the first streamed chunk."""
        async for chunk in rt.astream(_agent(slow_llm()), user_input="go"):
            return chunk

    flow = rt.Flow("abandoned_inside_a_node", entry, timeout=None)
    assert await flow.ainvoke() == "a"

    assert not is_context_present()
    assert await _settle() == []


async def test_cancelling_the_reader_cancels_and_closes_the_run(writer, slow_llm):
    first_chunk = asyncio.Event()
    reader_context: dict[str, bool] = {}

    async def reader():
        try:
            async for _ in rt.astream(_agent(slow_llm()), user_input="go"):
                first_chunk.set()
        except asyncio.CancelledError:
            reader_context["present"] = is_context_present()
            raise

    task = asyncio.create_task(reader())
    await asyncio.wait_for(first_chunk.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert reader_context == {"present": False}
    assert not is_context_present()
    assert await _settle() == []
    assert [e.payload["status"] for e in _completed(writer.events)] == ["failure"]


async def test_a_cancelled_reader_sees_the_run_closed_first(writer, slow_llm):
    first_chunk = asyncio.Event()
    completed_on_cancel: list[int] = []

    async def reader():
        try:
            async for _ in rt.astream(_agent(slow_llm()), user_input="go"):
                first_chunk.set()
        except asyncio.CancelledError:
            completed_on_cancel.append(len(_completed(writer.events)))
            raise

    task = asyncio.create_task(reader())
    await asyncio.wait_for(first_chunk.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert completed_on_cancel == [1]


async def test_a_failing_run_end_still_closes_the_session(mock_llm, monkeypatch):
    async def _failing_end_top_level(start_time, error):
        raise RuntimeError("end_top_level failed")

    monkeypatch.setattr(
        "railtracks.interaction._astream.end_top_level", _failing_end_top_level
    )
    stream = rt.astream(_agent(mock_llm(custom_response="Echo")), user_input="go")
    async for _ in stream:
        pass

    assert not is_context_present()
    assert await _settle() == []
