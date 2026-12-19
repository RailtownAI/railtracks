"""Keep the caller's loop alive while checking the attempt's terminal record."""

import asyncio
import threading

import pytest
import railtracks as rt
from railtracks._attempt import run_in_worker
from railtracks.events.context import ContextPut
from railtracks.events.send import emit_nowait
from railtracks.exceptions import (
    ContextError,
    FatalError,
    GlobalTimeOutError,
    LLMRateLimitError,
)
from railtracks.observability import Event, configure, configure_writers


class _Records:
    def __init__(self):
        self.events: list[Event] = []

    def start(self):
        pass

    def write(self, event: Event):
        self.events.append(event)

    def shutdown(self):
        pass

    def terminal(self, outcome):
        [event] = [
            event for event in self.events if event.event_type == "session.completed"
        ]
        assert event.payload["outcome"] == outcome
        attempt_id = event.payload["attempt_id"]
        assert attempt_id
        events = [
            event for event in self.events if event.payload["attempt_id"] == attempt_id
        ]
        assert events[0].event_type == "session.started"
        assert events[-1] is event
        return events


@pytest.fixture
def records():
    writer = _Records()
    configure_writers([writer])
    yield writer
    configure.reset_for_tests()


def _dispositions(events):
    return sorted(
        event.payload["status"]
        for event in events
        if event.event_type == "node.destruction"
    )


def _legacy_dispositions(payload):
    return sorted(
        edge["details"]["status"] for run in payload["runs"] for edge in run["edges"]
    )


@pytest.mark.parametrize("outcome", ["budget_exceeded", "cancelled"])
async def test_running_root_stops_before_invocation_exits(records, outcome):
    started = asyncio.Event()
    stopped = asyncio.Event()
    release = asyncio.Event()
    committed = False

    @rt.function_node
    async def tool() -> None:
        """Commit only when released."""
        nonlocal committed
        try:
            started.set()
            await release.wait()
            committed = True
        finally:
            stopped.set()

    payloads = []
    flow = rt.Flow(
        "Stop root",
        tool,
        timeout=0.1 if outcome == "budget_exceeded" else None,
        payload_callback=payloads.append,
    )
    caller = asyncio.create_task(flow.ainvoke())
    await asyncio.wait_for(started.wait(), timeout=2)
    if outcome == "cancelled":
        caller.cancel("caller cancellation")
        with pytest.raises(asyncio.CancelledError, match="caller cancellation"):
            await caller
    else:
        with pytest.raises(GlobalTimeOutError):
            await caller

    assert stopped.is_set()
    release.set()
    await asyncio.sleep(0)
    assert not committed
    events = records.terminal(outcome)
    assert _dispositions(events) == ["cancelled"]
    assert _legacy_dispositions(payloads[0]) == ["Cancelled"]
    assert payloads[0]["runs"][0]["attempt_id"] == events[-1].payload["attempt_id"]
    assert payloads[0]["runs"][0]["end_time"] is not None


@pytest.mark.parametrize("handled", [False, True])
async def test_sibling_failure_only_stops_work_at_the_root_boundary(records, handled):
    started = asyncio.Event()
    stopped = asyncio.Event()
    release = asyncio.Event()
    committed = False

    @rt.function_node
    async def sibling() -> str:
        """Commit only when released."""
        nonlocal committed
        try:
            started.set()
            await release.wait()
            committed = True
            return "done"
        finally:
            stopped.set()

    @rt.function_node
    async def fail() -> None:
        """Fail after the sibling starts."""
        await started.wait()
        raise ValueError("child failed")

    @rt.function_node
    async def root() -> str:
        """Run both children and optionally recover from failure."""
        active = asyncio.create_task(rt.call(sibling))
        try:
            await asyncio.gather(active, rt.call(fail))
        except ValueError:
            if not handled:
                raise
            release.set()
        return await active

    if handled:
        assert await rt.call(root) == "done"
        assert _dispositions(records.terminal("success")) == [
            "failure",
            "success",
            "success",
        ]
    else:
        with pytest.raises(ValueError, match="child failed"):
            await rt.call(root)
        assert stopped.is_set()
        release.set()
        await asyncio.sleep(0)
        assert not committed
        assert _dispositions(records.terminal("failure")) == [
            "cancelled",
            "failure",
            "failure",
        ]


async def test_success_seals_before_a_late_completion_can_write(records, caplog):
    started = asyncio.Event()
    release = asyncio.Event()
    attempted = asyncio.Event()
    rejections = []

    @rt.function_node
    async def grandchild() -> str:
        """Return a value if admitted."""
        return "unexpected"

    @rt.function_node
    async def stubborn() -> str:
        """Survive cancellation and try to use the old invocation."""
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
        try:
            for operation in (
                lambda: rt.context.put("value", "late"),
                lambda: rt.context.update({"value": "late"}),
                lambda: rt.context.mutate("value", lambda _: "late"),
                lambda: rt.context.delete("value"),
            ):
                with pytest.raises(ContextError):
                    operation()
            with pytest.raises(ContextError):
                await rt.call(grandchild)
            rejections.append("fenced")
            emit_nowait(ContextPut(keys=["late"], values={"late": True}))
            return "late result"
        finally:
            attempted.set()

    child = None

    @rt.function_node
    async def root() -> list[str]:
        """Return with a child still running."""
        nonlocal child
        child = asyncio.create_task(rt.call(stubborn))
        await started.wait()
        return ["original"]

    with rt.Session(
        flow_name="Late completion", context={"value": "initial"}, save_state=False
    ) as session:
        try:
            result = await rt.call(root)
            events = records.terminal("success")
            assert _dispositions(events) == ["abandoned", "success"]
            assert "recorded as abandoned" in caplog.text
            before = session.payload()["runs"]
            assert _legacy_dispositions({"runs": before}) == ["Abandoned", "Completed"]
            result.append("caller mutation")
        finally:
            release.set()
        await asyncio.wait_for(attempted.wait(), timeout=2)
        assert child is not None
        with pytest.raises(asyncio.CancelledError):
            await child
        assert rejections == ["fenced"]
        assert rt.context.get("value") == "initial"
        assert session.payload()["runs"] == before
        assert records.terminal("success") == events


async def test_running_sync_worker_is_abandoned_and_fenced(records):
    started = asyncio.Event()
    release = threading.Event()
    exited = asyncio.Event()
    loop = asyncio.get_running_loop()
    write_rejected = []

    @rt.function_node
    def sync_tool() -> str:
        """Continue on a thread after the invocation ends."""
        loop.call_soon_threadsafe(started.set)
        try:
            assert release.wait(timeout=5)
            try:
                rt.context.put("worker", "late")
            except ContextError:
                write_rejected.append(True)
            return "late"
        finally:
            loop.call_soon_threadsafe(exited.set)

    with rt.Session(
        flow_name="Sync worker", context={"worker": "initial"}, save_state=False
    ) as session:
        caller = asyncio.create_task(rt.call(sync_tool))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(caller, timeout=2)
            assert not exited.is_set()
            assert _dispositions(records.terminal("cancelled")) == ["abandoned"]
            assert _legacy_dispositions(session.payload()) == ["Abandoned"]
        finally:
            release.set()
        await asyncio.wait_for(exited.wait(), timeout=2)
        assert write_rejected == [True]
        assert rt.context.get("worker") == "initial"
        assert _legacy_dispositions(session.payload()) == ["Abandoned"]


async def test_fatal_failure_stops_only_its_own_root_in_a_shared_session(records):
    second_started = asyncio.Event()
    release_second = asyncio.Event()

    @rt.function_node
    async def second() -> str:
        """Wait for the other attempt to seal before returning."""
        second_started.set()
        await release_second.wait()
        return "survived"

    fatal = FatalError("fatal child failure")

    @rt.function_node
    async def fail() -> None:
        """Stop the attempt with a fatal failure."""
        await second_started.wait()
        raise fatal

    @rt.function_node
    async def first() -> None:
        """Run the fatal child."""
        await rt.call(fail)

    with rt.Session(flow_name="Two roots", save_state=False) as session:
        other = asyncio.create_task(rt.call(second))
        try:
            with pytest.raises(FatalError) as info:
                await rt.call(first)
            assert info.value is fatal
            assert not other.done()
            failed = records.terminal("failure")
            assert failed[-1].payload["fatal"]
            assert _dispositions(failed) == ["cancelled", "failure"]
        finally:
            release_second.set()
        assert await other == "survived"
        terminal = [e for e in records.events if e.event_type == "session.completed"]
        assert len(terminal) == 2
        assert {e.scope_id for e in terminal} == {session.identifier}
        assert len({e.payload["attempt_id"] for e in terminal}) == 2
        assert [e.payload["outcome"] for e in terminal] == ["failure", "success"]
        assert _legacy_dispositions(session.payload()) == [
            "Cancelled",
            "Completed",
            "Failed",
        ]


async def test_shutdown_rejects_a_request_already_in_the_bus(records):
    bus_blocked = asyncio.Event()
    bus_drained = asyncio.Event()
    open_bus = asyncio.Event()
    called = False
    queued = None

    async def pause_bus(item):
        if item == "drained":
            bus_drained.set()
            return
        bus_blocked.set()
        await open_bus.wait()

    @rt.function_node
    async def child() -> None:
        """Run only if admitted before its attempt closes."""
        nonlocal called
        called = True

    @rt.function_node
    async def root() -> None:
        """Leave a child submission queued behind the broadcast callback."""
        nonlocal queued
        await rt.broadcast("hold the bus")
        await bus_blocked.wait()
        queued = asyncio.create_task(rt.call(child))
        await asyncio.sleep(0)
        assert not queued.done()

    with rt.Session(
        flow_name="Queued request", broadcast_callback=pause_bus, save_state=False
    ):
        try:
            await rt.call(root)
        finally:
            open_bus.set()
        assert queued is not None
        with pytest.raises(asyncio.CancelledError):
            await queued
        await rt.broadcast("drained")
        await asyncio.wait_for(bus_drained.wait(), timeout=2)
        assert _dispositions(records.terminal("success")) == ["success"]
        assert not called


async def test_second_cancellation_does_not_interrupt_cleanup(records):
    started = asyncio.Event()
    unwinding = asyncio.Event()
    release = asyncio.Event()
    stopped = asyncio.Event()

    @rt.function_node
    async def root() -> None:
        """Finish async cleanup when released."""
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            unwinding.set()
            await release.wait()
            stopped.set()

    caller = asyncio.create_task(rt.call(root))
    await asyncio.wait_for(started.wait(), timeout=2)
    caller.cancel("first")
    await asyncio.wait_for(unwinding.wait(), timeout=2)
    caller.cancel("second")
    try:
        await asyncio.sleep(0)
        assert not caller.done()
    finally:
        release.set()

    with pytest.raises(asyncio.CancelledError, match="first"):
        await caller
    assert stopped.is_set()
    assert _dispositions(records.terminal("cancelled")) == ["cancelled"]


async def test_session_exit_seals_a_leftover_root_before_serialization(records):
    started = asyncio.Event()

    @rt.function_node
    async def root() -> None:
        """Remain in flight when the owning session exits."""
        started.set()
        await asyncio.Event().wait()

    payloads = []
    with rt.Session(
        flow_name="Leftover root", save_state=False, payload_callback=payloads.append
    ):
        caller = asyncio.create_task(rt.call(root))
        await asyncio.wait_for(started.wait(), timeout=2)

    with pytest.raises(asyncio.CancelledError):
        await caller
    assert _dispositions(records.terminal("cancelled")) == ["abandoned"]
    assert _legacy_dispositions(payloads[0]) == ["Abandoned"]


async def test_provider_failure_gets_an_infrastructure_outcome(records):
    error = LLMRateLimitError("provider throttled the request")

    @rt.function_node
    async def root() -> None:
        """Surface a provider error from the node."""
        raise error

    with pytest.raises(LLMRateLimitError) as raised:
        await rt.call(root)
    assert raised.value is error
    assert _dispositions(records.terminal("infra_error")) == ["failure"]


async def test_returned_result_can_have_a_worker_that_remains_abandoned(records):
    release = threading.Event()
    exited = asyncio.Event()
    worker_started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def external_operation() -> None:
        loop.call_soon_threadsafe(worker_started.set)
        try:
            assert release.wait(timeout=5)
        finally:
            loop.call_soon_threadsafe(exited.set)

    @rt.function_node
    async def root() -> str:
        """Handle cancellation of a blocking worker's awaiter and return."""
        worker = asyncio.create_task(run_in_worker(external_operation))
        await worker_started.wait()
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        return "finished"

    with rt.Session(flow_name="Detached worker", save_state=False) as session:
        try:
            assert await rt.call(root) == "finished"
            assert _dispositions(records.terminal("success")) == ["abandoned"]
            assert _legacy_dispositions(session.payload()) == ["Abandoned"]
        finally:
            release.set()
        await asyncio.wait_for(exited.wait(), timeout=2)
