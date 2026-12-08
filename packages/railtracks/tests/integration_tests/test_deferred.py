"""``rt.defer`` through real flows: jobs run after the run closes."""

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import railtracks as rt
from railtracks import _session, deferred
from railtracks.cli.viz_api import queries
from railtracks.exceptions import ContextError
from railtracks.observability import Event, configure, configure_writers
from railtracks.observability.node_internals import NodeInternalsCollector
from railtracks.observability.writers.jsonl import JsonlWriter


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


@pytest.fixture(autouse=True)
def _state_is_empty_afterwards():
    yield
    assert deferred.drain(10) is True
    assert deferred._queued == {}


def _deferred_types(writer, session_id):
    return [
        e.event_type
        for e in writer.events
        if e.scope_id == session_id and e.event_type.startswith("deferred.")
    ]


def _internals_buffer() -> dict:
    collector = next(
        v for v in vars(_session).values() if isinstance(v, NodeInternalsCollector)
    )
    return collector._events


def _make_flow(name, body):
    @rt.function_node
    def entry(q: str) -> str:
        """Run the body, then answer.

        Args:
            q: The question.
        Returns:
            The answer.
        """
        body(q)
        return "42"

    return rt.Flow(name, entry_point=entry)


def test_invoke_returns_before_a_slow_job_and_drain_waits(writer):
    done = threading.Event()

    def slow():
        time.sleep(1.5)
        done.set()

    flow = _make_flow("fast", lambda q: rt.defer(slow))
    conn = flow.connect()

    start = time.perf_counter()
    assert conn.invoke("q") == "42"
    assert time.perf_counter() - start < 1.0, "the caller must not wait for the job"
    assert not done.is_set()

    assert deferred.drain(timeout=10) is True
    assert done.is_set()
    assert _deferred_types(writer, conn.session_id) == [
        "deferred.started",
        "deferred.completed",
    ]


def test_a_job_starts_only_after_the_run_body_finished():
    order = []

    def body(q):
        rt.defer(lambda: order.append("job"))
        time.sleep(0.3)
        order.append("run-end")

    flow = _make_flow("order", body)
    flow.invoke("q")
    deferred.drain(10)

    assert order == ["run-end", "job"]


def test_a_job_still_runs_when_the_run_fails():
    hit = []

    @rt.function_node
    def failing(q: str) -> str:
        """Always fails.

        Args:
            q: Unused.
        Returns:
            Never returns.
        """
        rt.defer(lambda: hit.append("ran"))
        raise ValueError("run failed")

    flow = rt.Flow("failing", entry_point=failing)
    with pytest.raises(ValueError):
        flow.invoke("q")
    deferred.drain(10)

    assert hit == ["ran"]


def test_ainvoke_answers_before_the_job_and_drain_runs_off_the_loop():
    hit = []
    flow = _make_flow(
        "ainv", lambda q: rt.defer(lambda: (time.sleep(0.5), hit.append(1)))
    )

    async def main():
        assert await flow.ainvoke("q") == "42"
        assert hit == []
        assert await asyncio.to_thread(deferred.drain, 10)

    asyncio.run(main())
    assert hit == [1]


def test_a_failing_job_is_reported_and_the_caller_is_unaffected(writer, caplog):
    def broken():
        raise RuntimeError("heal failed")

    flow = _make_flow("fail", lambda q: rt.defer(broken))
    conn = flow.connect()
    with caplog.at_level(logging.WARNING):
        assert conn.invoke("q") == "42"
        assert deferred.drain(10) is True

    failed = [
        e
        for e in writer.events
        if e.scope_id == conn.session_id and e.event_type == "deferred.failure"
    ]
    assert len(failed) == 1
    assert failed[0].payload["exception_name"] == "RuntimeError"
    assert "heal failed" in failed[0].payload["exception_message"]
    assert "RuntimeError('heal failed')" in caplog.text


def test_a_deferred_job_cannot_revive_or_leak_the_closed_session(writer):
    @rt.function_node
    def helper(x: str) -> str:
        """Upper-case some text.

        Args:
            x: The text.
        Returns:
            The upper-cased text.
        """
        return x.upper()

    inner = rt.Flow("inner", entry_point=helper)
    results = []
    flow = _make_flow(
        "parent", lambda q: rt.defer(lambda: results.append(inner.invoke("late")))
    )
    conn = flow.connect()
    conn.invoke("q")
    deferred.drain(10)

    assert results == ["LATE"], "a deferred job can run a whole new flow"
    assert not conn.session.publisher.is_running()
    assert conn.session_id not in _internals_buffer()
    starts = [
        e
        for e in writer.events
        if e.scope_id == conn.session_id and e.event_type == "session.started"
    ]
    assert len(starts) == 1


def test_a_deferred_job_cannot_see_rt_context():
    seen = []

    def job():
        try:
            rt.context.get("user")
        except ContextError:
            seen.append("no-context")

    def body(q):
        rt.context.put("user", "alice")
        rt.defer(job)

    flow = _make_flow("ctx", body)
    flow.invoke("q")
    deferred.drain(10)

    assert seen == ["no-context"]


def test_passing_a_context_value_as_an_argument_works():
    seen = []

    def body(q):
        rt.context.put("user", "alice")
        rt.defer(seen.append, rt.context.get("user"))

    flow = _make_flow("ctx-arg", body)
    flow.invoke("q")
    deferred.drain(10)

    assert seen == ["alice"]


def test_defer_inside_a_deferred_job_fails_clearly_instead_of_hanging(writer):
    flow = _make_flow("again", lambda q: rt.defer(lambda: rt.defer(print)))
    conn = flow.connect()
    conn.invoke("q")

    assert deferred.drain(10) is True
    assert _deferred_types(writer, conn.session_id)[-1] == "deferred.failure"
    failed = writer.events[-1].payload
    assert failed["exception_name"] == "ContextError"


def test_drain_inside_a_deferred_job_is_refused(writer):
    flow = _make_flow("self-drain", lambda q: rt.defer(lambda: deferred.drain(1)))
    conn = flow.connect()
    conn.invoke("q")

    assert deferred.drain(10) is True
    assert _deferred_types(writer, conn.session_id)[-1] == "deferred.failure"


def test_drain_with_nothing_deferred_returns_true():
    flow = _make_flow("quiet", lambda q: None)
    flow.invoke("q")

    assert deferred.drain() is True
    assert deferred.drain(timeout=0.01) is True


def test_defer_from_a_tool_called_by_an_agent(mock_llm):
    hit = []

    @rt.function_node
    def lookup(key: str) -> str:
        """Look up a value and schedule a follow-up.

        Args:
            key: The key to look up.
        Returns:
            The value.
        """
        rt.defer(hit.append, key)
        return "value"

    llm = mock_llm(
        requested_tool_calls=[
            rt.llm.ToolCall(identifier="id_1", name="lookup", arguments={"key": "k"})
        ]
    )
    agent = rt.agent_node(name="agent", llm=llm, tool_nodes=[lookup])
    flow = rt.Flow("agent-tool", agent)
    flow.invoke(user_input="go")

    assert deferred.drain(10) is True
    assert hit == ["k"]


def test_defer_from_a_node_middleware():
    hit = []

    @rt.wrap_node
    async def schedule(next_node, *args, **kwargs):
        rt.defer(hit.append, "from-middleware")
        return await next_node(*args, **kwargs)

    @rt.function_node(middleware=[schedule])
    def entry(q: str) -> str:
        """Answer.

        Args:
            q: The question.
        Returns:
            The answer.
        """
        return "42"

    flow = rt.Flow("mw", entry_point=entry)
    assert flow.invoke("q") == "42"
    assert deferred.drain(10) is True

    assert hit == ["from-middleware"]


def test_many_deferrals_in_one_run_all_run():
    hit = []
    lock = threading.Lock()

    def job(i):
        with lock:
            hit.append(i)

    def body(q):
        for i in range(100):
            rt.defer(job, i)

    flow = _make_flow("many", body)
    flow.invoke("q")

    assert deferred.drain(30) is True
    assert sorted(hit) == list(range(100))


def test_many_concurrent_runs_all_run():
    hit = []
    lock = threading.Lock()

    def job(i):
        with lock:
            hit.append(i)

    flow = _make_flow("concurrent", lambda q: rt.defer(job, q))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(flow.invoke, [str(i) for i in range(40)]))

    assert deferred.drain(30) is True
    assert sorted(hit) == sorted(str(i) for i in range(40))


def test_a_raising_payload_callback_is_logged_and_does_not_break_the_run(caplog):
    def broken(payload):
        raise RuntimeError("callback broke")

    @rt.function_node
    def entry(q: str) -> str:
        """Answer.

        Args:
            q: The question.
        Returns:
            The answer.
        """
        return "42"

    flow = rt.Flow("cb", entry_point=entry, payload_callback=broken, save_state=False)
    with caplog.at_level(logging.WARNING):
        assert flow.invoke("q") == "42"

    assert "RuntimeError('callback broke')" in caplog.text


def test_defer_from_an_async_node():
    hit = []

    @rt.function_node
    async def entry(q: str) -> str:
        """Defer from an async node.

        Args:
            q: The question.
        Returns:
            The answer.
        """
        rt.defer(hit.append, "async-node")
        return "42"

    flow = rt.Flow("async-node", entry_point=entry)
    assert flow.invoke("q") == "42"
    assert deferred.drain(10) is True

    assert hit == ["async-node"]


def test_defer_from_a_tool_called_by_another_node_with_rt_call():
    hit = []

    @rt.function_node
    def inner(x: str) -> str:
        """Defer from a node that another node calls.

        Args:
            x: The input.
        Returns:
            The output.
        """
        rt.defer(hit.append, x)
        return x.upper()

    @rt.function_node
    async def outer(q: str) -> str:
        """Call the inner node.

        Args:
            q: The question.
        Returns:
            The inner node's answer.
        """
        return await rt.call(inner, q)

    flow = rt.Flow("called", entry_point=outer)
    assert flow.invoke("abc") == "ABC"
    assert deferred.drain(10) is True

    assert hit == ["abc"]


def test_defer_from_payload_callback_runs_after_the_run_closes():
    hit = []

    def callback(payload):
        rt.defer(hit.append, payload["session_id"])

    @rt.function_node
    def entry(q: str) -> str:
        """Answer.

        Args:
            q: The question.
        Returns:
            The answer.
        """
        return "42"

    flow = rt.Flow(
        "cb-defer", entry_point=entry, payload_callback=callback, save_state=False
    )
    conn = flow.connect()
    assert conn.invoke("q") == "42"
    assert deferred.drain(10) is True

    assert hit == [conn.session_id]


def test_defer_from_a_task_that_outlives_the_run_is_rejected():
    outcome = []

    @rt.function_node
    async def entry(q: str) -> str:
        """Leave a task running past the end of the run.

        Args:
            q: The question.
        Returns:
            The answer.
        """

        async def later():
            await asyncio.sleep(0.3)
            try:
                rt.defer(print, "x")
            except ContextError as e:
                outcome.append(e)

        asyncio.get_running_loop().create_task(later())
        return "42"

    flow = rt.Flow("late", entry_point=entry)

    async def main():
        assert await flow.ainvoke("q") == "42"
        await asyncio.sleep(0.6)

    asyncio.run(main())

    assert len(outcome) == 1
    assert "after its run finished" in str(outcome[0])
    assert "no run in progress" not in str(outcome[0])
    assert deferred._queued == {}


def test_a_failed_job_shows_up_as_a_failure_in_the_viz_query_layer(tmp_path):
    def broken():
        raise RuntimeError("heal failed")

    writer = JsonlWriter(tmp_path)
    configure_writers([writer])
    flow = _make_flow("viz", lambda q: rt.defer(broken))
    conn = flow.connect()
    try:
        assert conn.invoke("q") == "42"
        assert deferred.drain(10) is True

        query = queries.get_query(tmp_path)
        assert query is not None
        rows = queries.list_event_rows(
            query.con, limit=100, offset=0, session_id=conn.session_id
        )
        failures = queries.list_event_rows(
            query.con,
            limit=100,
            offset=0,
            session_id=conn.session_id,
            failures_only=True,
        )
    finally:
        queries.close_query()
        configure.reset_for_tests()

    by_type = {row["event_type"]: row for row in rows}
    assert by_type["deferred.failure"]["is_failure"] is True
    assert by_type["deferred.started"]["is_failure"] is False
    assert [row["event_type"] for row in failures] == ["deferred.failure"]


def test_defer_in_a_session_before_any_run_says_no_run_is_in_progress():
    with rt.Session():
        with pytest.raises(ContextError, match="no run in progress") as raised:
            rt.defer(print, "x")

    assert "after its run finished" not in str(raised.value)
    assert deferred._queued == {}


def test_defer_outside_any_session_keeps_the_context_error():
    with pytest.raises(ContextError, match="Context is not available"):
        rt.defer(print, "x")


def test_a_full_queue_drops_jobs_without_blocking_or_failing_the_run(
    writer, monkeypatch
):
    monkeypatch.setenv(deferred.MAX_WORKERS_ENV, "1")
    monkeypatch.setenv(deferred.MAX_PENDING_ENV, "1")
    deferred._reset()
    release = threading.Event()
    ran = []

    def body(q):
        rt.defer(release.wait, 30)
        rt.defer(ran.append, "dropped")

    flow = _make_flow("full", body)
    conn = flow.connect()
    try:
        start = time.perf_counter()
        assert conn.invoke("q") == "42"
        assert time.perf_counter() - start < 5
    finally:
        release.set()
        assert deferred.drain(10) is True
        deferred._reset()

    assert ran == []
    failures = [
        e
        for e in writer.events
        if e.scope_id == conn.session_id and e.event_type == "deferred.failure"
    ]
    assert [e.payload["exception_name"] for e in failures] == ["DeferredQueueFull"]
    assert deferred.MAX_PENDING_ENV in failures[0].payload["exception_message"]


def _node_ids_by_name(conn) -> dict[str, str]:
    forest = conn.session.info.node_forest
    return {forest.get_node_type(i).name(): i for i in forest.heap()}


def _deferred_node_ids(writer, session_id) -> list[str | None]:
    return [
        e.payload["node_id"]
        for e in writer.events
        if e.scope_id == session_id and e.event_type.startswith("deferred.")
    ]


def test_deferred_events_name_the_node_that_deferred_them(writer):
    def broken():
        raise RuntimeError("boom")

    flow = _make_flow("traced", lambda q: (rt.defer(print, ""), rt.defer(broken)))
    conn = flow.connect()
    conn.invoke("q")
    assert deferred.drain(10) is True

    (entry_id,) = _node_ids_by_name(conn).values()
    assert _deferred_node_ids(writer, conn.session_id) == [entry_id] * 4


def test_each_job_is_traced_to_its_own_node_not_its_caller(writer):
    @rt.function_node
    def inner(x: str) -> str:
        """Defer from a node that another node calls.

        Args:
            x: input.
        Returns:
            output.
        """
        rt.defer(print, "inner")
        return x

    @rt.function_node
    async def outer(q: str) -> str:
        """Defer, then call the inner node.

        Args:
            q: question.
        Returns:
            inner node's answer.
        """
        rt.defer(print, "outer")
        return await rt.call(inner, q)

    conn = rt.Flow("nested-trace", entry_point=outer).connect()
    conn.invoke("q")
    assert deferred.drain(10) is True

    ids = _node_ids_by_name(conn)
    started = {
        e.payload["node_id"]
        for e in writer.events
        if e.scope_id == conn.session_id and e.event_type == "deferred.started"
    }
    assert started == {ids["outer"], ids["inner"]}


def test_a_job_deferred_by_node_middleware_is_traced_to_that_node(writer):
    @rt.wrap_node
    async def schedule(next_node, *args, **kwargs):
        rt.defer(print, "")
        return await next_node(*args, **kwargs)

    @rt.function_node(middleware=[schedule])
    def entry(q: str) -> str:
        """Answer.

        Args:
            q: question.
        Returns:
            answer.
        """
        return "42"

    conn = rt.Flow("mw-trace", entry_point=entry).connect()
    conn.invoke("q")
    assert deferred.drain(10) is True

    (entry_id,) = _node_ids_by_name(conn).values()
    assert set(_deferred_node_ids(writer, conn.session_id)) == {entry_id}


def test_a_job_deferred_from_payload_callback_has_no_node(writer):
    flow = rt.Flow(
        "cb-trace",
        entry_point=_make_flow("unused", lambda q: None).entry_point,
        payload_callback=lambda payload: rt.defer(print, ""),
        save_state=False,
    )
    conn = flow.connect()
    conn.invoke("q")
    assert deferred.drain(10) is True

    assert _deferred_node_ids(writer, conn.session_id) == [None, None]


def test_the_viz_node_filter_finds_the_jobs_a_node_deferred(tmp_path):
    writer = JsonlWriter(tmp_path)
    configure_writers([writer])
    conn = _make_flow("viz-node", lambda q: rt.defer(print, "")).connect()
    try:
        conn.invoke("q")
        assert deferred.drain(10) is True
        (entry_id,) = _node_ids_by_name(conn).values()

        query = queries.get_query(tmp_path)
        assert query is not None
        rows = queries.list_event_rows(
            query.con,
            limit=100,
            offset=0,
            session_id=conn.session_id,
            node_id=entry_id,
        )
    finally:
        queries.close_query()
        configure.reset_for_tests()

    types = {row["event_type"] for row in rows}
    assert {"deferred.started", "deferred.completed"} <= types
