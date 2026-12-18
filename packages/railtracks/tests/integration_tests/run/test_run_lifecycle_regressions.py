"""Behavior that must survive changes to how a run ends (#1859).

Each test asserts through the public API, so it stays valid when the engine is rewritten.
"""

import asyncio
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, ParamSpec, TypeVar

import pytest
import railtracks as rt
from railtracks.evaluations import extract_agent_data_points
from railtracks.exceptions import GlobalTimeOutError
from railtracks.prebuilt.middleware import Timeout

# Lets a broken engine fail a test instead of hanging it. No passing test comes close.
_RUN_TIMEOUT = 10

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _request_to(payload: dict[str, Any], node_name: str) -> dict[str, Any]:
    """Return the details of the only request made to `node_name` in a session payload."""
    [run] = payload["runs"]
    [node_id] = [n["identifier"] for n in run["nodes"] if n["name"] == node_name]
    [edge] = [e for e in run["edges"] if e["target"] == node_id]
    return edge["details"]


async def test_broadcasts_are_delivered_before_the_result():
    items = ["first", "second", "third"]
    delivered: list[str] = []
    node_finished = asyncio.Event()
    release_callback = asyncio.Event()

    async def slow_callback(item: str) -> None:
        await release_callback.wait()
        delivered.append(item)

    @rt.function_node
    async def broadcaster() -> str:
        for item in items:
            await rt.broadcast(item)
        node_finished.set()
        return "done"

    flow = rt.Flow(
        "broadcasts",
        broadcaster,
        timeout=_RUN_TIMEOUT,
        broadcast_callback=slow_callback,
    )

    async def run() -> tuple[str, list[str]]:
        result = await flow.ainvoke()
        return result, list(delivered)

    running = asyncio.create_task(run())
    try:
        await asyncio.wait_for(node_finished.wait(), timeout=_RUN_TIMEOUT)
        # An engine that does not wait for the callback returns during this window.
        # One that does cannot, so a slow machine never fails this test.
        await asyncio.wait({running}, timeout=0.25)
    finally:
        release_callback.set()

    result, delivered_at_return = await running
    assert result == "done"
    assert delivered_at_return == items


# The watchdog starts after the slow imports. It prints every thread's stack and exits
# even if a worker thread is stuck, which a normal interpreter exit would wait for.
_CALL_FROM_ANOTHER_LOOP = """
import asyncio
import faulthandler

import railtracks as rt


@rt.function_node
async def double(x: int) -> int:
    return x * 2


@rt.function_node
def sync_tool(x: int) -> int:
    return asyncio.run(rt.call(double, x))


faulthandler.dump_traceback_later(10, exit=True)
print("result:", rt.Flow("another-loop", sync_tool).invoke(21))
"""


# The limit for the whole test has to outlast the subprocess, imports included.
@pytest.mark.timeout(120)
def test_call_from_another_event_loop(tmp_path):
    # A lost completion leaves the worker thread waiting forever, and no in-process
    # timeout can stop it, so this runs in a process that can be killed.
    try:
        process = subprocess.run(
            [sys.executable, "-c", _CALL_FROM_ANOTHER_LOOP],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=90,
        )
    except subprocess.TimeoutExpired as error:
        # On POSIX the captured output stays bytes on a timeout, even with text=True.
        stderr = error.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        pytest.fail(f"The process never finished. stderr:\n{stderr}")

    assert process.returncode == 0, process.stderr
    assert "result: 42" in process.stdout


async def test_work_cancelled_in_the_thread_queue_never_runs():
    executed: list[str] = []
    thread_busy = threading.Event()
    free_thread = threading.Event()

    def occupy_thread() -> None:
        thread_busy.set()
        free_thread.wait()

    @rt.function_node(middleware=[Timeout(0.05)])
    def queued_tool() -> None:
        executed.append("ran")

    @rt.function_node
    async def parent() -> str:
        loop = asyncio.get_running_loop()
        try:
            await rt.call(queued_tool)
        except TimeoutError:
            # Free the thread while the run is still active. The queue is first in, first
            # out, so anything left in it has run once this last job completes.
            free_thread.set()
            await loop.run_in_executor(None, lambda: None)
            return "timed out"
        return "completed"

    flow = rt.Flow("queued-work", parent, timeout=_RUN_TIMEOUT, end_on_error=False)

    with ThreadPoolExecutor(max_workers=1) as executor:
        asyncio.get_running_loop().set_default_executor(executor)
        executor.submit(occupy_thread)
        try:
            assert thread_busy.wait(timeout=_RUN_TIMEOUT)
            result = await flow.ainvoke()
        finally:
            free_thread.set()

    assert result == "timed out"
    assert executed == []


class _StartedOnSubmit(ThreadPoolExecutor):
    """Return from `submit` only once the function is running.

    The event loop cannot fire a timeout until `submit` returns, so a timeout always finds
    a running thread, however slow the machine is.
    """

    def submit(
        self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> Future[_T]:
        running = threading.Event()

        def run() -> _T:
            running.set()
            return fn(*args, **kwargs)

        future = super().submit(run)
        running.wait(timeout=_RUN_TIMEOUT)
        return future


async def test_timeout_error_is_kept_while_its_thread_still_runs():
    payloads: list[dict[str, Any]] = []
    started = threading.Event()
    finished = threading.Event()
    release_thread = threading.Event()

    @rt.function_node(middleware=[Timeout(0.05)])
    def stuck_tool() -> None:
        started.set()
        release_thread.wait()
        finished.set()

    @rt.function_node
    async def parent() -> str:
        try:
            await rt.call(stuck_tool)
        except TimeoutError:
            return "handled"
        return "completed"

    flow = rt.Flow(
        "kept-error",
        parent,
        timeout=_RUN_TIMEOUT,
        end_on_error=False,
        payload_callback=payloads.append,
    )

    with _StartedOnSubmit(max_workers=4) as executor:
        asyncio.get_running_loop().set_default_executor(executor)
        try:
            result = await flow.ainvoke()
            assert started.is_set() and not finished.is_set()
        finally:
            release_thread.set()

    assert result == "handled"
    [payload] = payloads
    request = _request_to(payload, "stuck_tool")
    assert request["status"] == "Failed"
    assert request["output"]["type"] == "TimeoutError"


async def test_session_that_timed_out_during_a_model_call_loads_in_evaluations(
    mock_llm,
):
    payloads: list[dict[str, Any]] = []
    model_called = threading.Event()
    release_model = threading.Event()

    class StuckLLM(mock_llm):
        def _chat(self, messages, **kwargs):
            model_called.set()
            release_model.wait()
            return super()._chat(messages, **kwargs)

    agent = rt.agent_node("Stuck Agent", llm=StuckLLM())

    try:
        # Retry with a longer timeout if a slow machine never reached the model call.
        for timeout in (0.2, 2, 10):
            payloads.clear()
            flow = rt.Flow(
                "timed-out-agent",
                agent,
                timeout=timeout,
                payload_callback=payloads.append,
            )
            with pytest.raises(GlobalTimeOutError):
                await flow.ainvoke("hello")
            if model_called.is_set():
                break
        assert model_called.is_set()
    finally:
        release_model.set()

    [payload] = payloads
    [data_point] = extract_agent_data_points([payload])
    assert data_point.agent_name == "Stuck Agent"
    assert str(data_point.session_id) == payload["session_id"]


async def test_caught_failure_does_not_affect_a_concurrent_sibling():
    payloads: list[dict[str, Any]] = []
    sibling_started = asyncio.Event()
    failure_caught = asyncio.Event()

    @rt.function_node
    async def failing() -> None:
        await sibling_started.wait()
        raise ValueError("child failed")

    @rt.function_node
    async def sibling() -> str:
        sibling_started.set()
        await failure_caught.wait()
        return "sibling result"

    @rt.function_node
    async def parent() -> str:
        sibling_call = asyncio.create_task(rt.call(sibling))
        try:
            await rt.call(failing)
        except ValueError as error:
            failure_caught.set()
            return f"{error}, {await sibling_call}"
        return "nothing failed"

    flow = rt.Flow(
        "caught-failure",
        parent,
        timeout=_RUN_TIMEOUT,
        end_on_error=False,
        payload_callback=payloads.append,
    )
    result = await flow.ainvoke()

    assert result == "child failed, sibling result"
    [payload] = payloads
    assert _request_to(payload, "failing")["status"] == "Failed"
    assert _request_to(payload, "sibling")["status"] == "Completed"
    assert _request_to(payload, "parent")["status"] == "Completed"


async def test_payload_callback_runs_once_before_the_result():
    order: list[str] = []
    payloads: list[dict[str, Any]] = []

    def payload_callback(payload: dict[str, Any]) -> None:
        order.append("payload")
        payloads.append(payload)

    @rt.function_node
    async def node() -> str:
        order.append("node")
        return "done"

    flow = rt.Flow(
        "payload-once",
        node,
        timeout=_RUN_TIMEOUT,
        payload_callback=payload_callback,
    )
    result = await flow.ainvoke()
    order.append("result")

    assert result == "done"
    assert order == ["node", "payload", "result"]
    request = _request_to(payloads[0], "node")
    assert request["status"] == "Completed"
    assert request["output"] == "done"
