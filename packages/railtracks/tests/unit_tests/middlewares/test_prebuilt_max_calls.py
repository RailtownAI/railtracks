"""Unit tests for the prebuilt MaxCalls middleware."""

from __future__ import annotations

import asyncio
import gc
import json
import weakref

import pytest
import railtracks as rt
from railtracks.exceptions import LLMError
from railtracks.middleware import Middleware
from railtracks.prebuilt.middleware.lock import Lock
from railtracks.prebuilt.middleware.max_calls import MaxCalls, MaxCallsExceededError
from railtracks.utils.json.encoder import RTJSONEncoder


def test_max_calls_is_a_plain_middleware():
    assert isinstance(MaxCalls(1), Middleware)


def test_max_calls_is_named_after_its_class():
    assert MaxCalls(1).name == "MaxCalls"


def test_function_middleware_keeps_its_function_name():
    async def my_middleware(call, *args, **kwargs):
        return await call(*args, **kwargs)

    assert Middleware(my_middleware).name == "my_middleware"


def test_explicit_name_overrides_class_name():
    class Named(Middleware):
        def __init__(self):
            super().__init__(self._middleware_fn, name="custom")

        async def _middleware_fn(self, call, *args, **kwargs):
            return await call(*args, **kwargs)

    assert Named().name == "custom"


def test_max_calls_exceeded_error_is_exported_flat():
    from railtracks.prebuilt.middleware import MaxCallsExceededError as PublicError

    assert PublicError is MaxCallsExceededError


@pytest.mark.asyncio
async def test_calls_within_the_limit_succeed():
    async def add(x, *, y):
        return x + y

    max_calls = MaxCalls(2)

    assert await max_calls.wrap(add)(2, y=3) == 5
    assert await max_calls.wrap(add)(4, y=5) == 9


@pytest.mark.asyncio
async def test_call_beyond_the_limit_raises():
    async def add(x, y):
        return x + y

    max_calls = MaxCalls(1)
    await max_calls.wrap(add)(1, 2)

    with pytest.raises(MaxCallsExceededError, match="Maximum number of calls exceeded"):
        await max_calls.wrap(add)(1, 2)


@pytest.mark.asyncio
async def test_custom_message_is_used_when_limit_exceeded():
    async def noop():
        return None

    max_calls = MaxCalls(0, custom_message="budget exhausted")

    with pytest.raises(MaxCallsExceededError, match="budget exhausted"):
        await max_calls.wrap(noop)()


@pytest.mark.asyncio
async def test_count_is_not_incremented_once_limit_is_hit():
    async def noop():
        return None

    max_calls = MaxCalls(0)

    for _ in range(3):
        with pytest.raises(
            MaxCallsExceededError, match="Maximum number of calls exceeded"
        ):
            await max_calls.wrap(noop)()

    assert max_calls.call_count == 0


@pytest.mark.asyncio
async def test_wrapped_exception_propagates_and_still_counts_the_call():
    async def broken():
        raise ValueError("broken")

    max_calls = MaxCalls(2)

    with pytest.raises(ValueError, match="broken"):
        await max_calls.wrap(broken)()

    assert max_calls.call_count == 1


def test_node_middleware_slot_enforces_limit_inside_single_run():
    @rt.function_node(middleware=[MaxCalls(2, custom_message="tool budget hit")])
    def limited(x: str) -> str:
        return x

    @rt.function_node
    async def driver(n: int) -> list[str]:
        out = []
        for i in range(n):
            try:
                out.append(await rt.call(limited, x=str(i)))
            except Exception as e:
                out.append(type(e).__name__)
        return out

    flow = rt.Flow("node-slot-repro", entry_point=driver)
    results = flow.invoke(n=4)
    assert results == ["0", "1", "MaxCallsExceededError", "MaxCallsExceededError"]


def test_node_middleware_slot_starts_fresh_on_subsequent_run():
    @rt.function_node(middleware=[MaxCalls(2, custom_message="tool budget hit")])
    def limited(x: str) -> str:
        return x

    @rt.function_node
    async def driver(n: int) -> list[str]:
        out = []
        for i in range(n):
            try:
                out.append(await rt.call(limited, x=str(i)))
            except Exception as e:
                out.append(type(e).__name__)
        return out

    flow = rt.Flow("node-slot-fresh-run", entry_point=driver)
    assert flow.invoke(n=2) == ["0", "1"]
    assert flow.invoke(n=2) == ["0", "1"]


def test_multiple_nodes_share_combined_budget():
    shared_budget = MaxCalls(3, custom_message="shared cap hit")

    @rt.function_node(middleware=[shared_budget])
    def tool_a(x: str) -> str:
        return f"A:{x}"

    @rt.function_node(middleware=[shared_budget])
    def tool_b(x: str) -> str:
        return f"B:{x}"

    @rt.function_node
    async def driver() -> list[str]:
        out = []
        for f, arg in [(tool_a, "1"), (tool_a, "2"), (tool_b, "3"), (tool_b, "4")]:
            try:
                out.append(await rt.call(f, x=arg))
            except Exception as e:
                out.append(type(e).__name__)
        return out

    flow = rt.Flow("shared-budget-flow", entry_point=driver)
    assert flow.invoke() == ["A:1", "A:2", "B:3", "MaxCallsExceededError"]
    assert flow.invoke() == ["A:1", "A:2", "B:3", "MaxCallsExceededError"]


@pytest.mark.asyncio
async def test_call_count_property_and_reset():
    async def noop():
        return None

    max_calls = MaxCalls(3)
    assert max_calls.call_count == 0

    await max_calls.wrap(noop)()
    await max_calls.wrap(noop)()
    assert max_calls.call_count == 2

    max_calls.reset()
    assert max_calls.call_count == 0

    await max_calls.wrap(noop)()
    assert max_calls.call_count == 1


def test_agent_node_middleware_slot_enforces_limit(mock_llm):
    agent = rt.agent_node(
        "Agent",
        llm=mock_llm(custom_response="hello"),
        middleware=[MaxCalls(2, custom_message="agent limit hit")],
    )

    @rt.function_node
    async def driver(n: int) -> list[str]:
        out = []
        for i in range(n):
            try:
                res = await rt.call(agent, user_input=f"query {i}")
                out.append(res.content)
            except Exception as e:
                out.append(type(e).__name__)
        return out

    flow = rt.Flow("agent-node-slot", entry_point=driver)
    results = flow.invoke(n=3)
    assert results == ["hello", "hello", "MaxCallsExceededError"]


def test_agent_model_middleware_slot_enforces_limit_across_invocations(mock_llm):
    """Each agent invocation builds a new model invoker; the budget must not reset with it."""
    budget = MaxCalls(2, custom_message="model limit hit")
    agent = rt.agent_node(
        "Agent", llm=mock_llm(custom_response="hello"), model_middleware=[budget]
    )

    @rt.function_node
    async def driver(n: int) -> list[str]:
        out = []
        for i in range(n):
            try:
                res = await rt.call(agent, user_input=f"query {i}")
                out.append(res.content)
            except LLMError as e:
                # model middleware errors surface as LLMError, chained from the original
                out.append(type(e.__cause__).__name__)
        return out

    flow = rt.Flow("agent-model-slot", entry_point=driver)
    assert flow.invoke(n=3) == ["hello", "hello", "MaxCallsExceededError"]
    assert budget.call_count == 2


def test_agents_share_one_model_middleware_budget(mock_llm):
    shared = MaxCalls(2, custom_message="shared model cap hit")
    agent_a = rt.agent_node(
        "AgentA", llm=mock_llm(custom_response="a"), model_middleware=[shared]
    )
    agent_b = rt.agent_node(
        "AgentB", llm=mock_llm(custom_response="b"), model_middleware=[shared]
    )

    @rt.function_node
    async def driver() -> list[str]:
        out = []
        for agent in (agent_a, agent_b, agent_a):
            try:
                res = await rt.call(agent, user_input="hi")
                out.append(res.content)
            except LLMError as e:
                # model middleware errors surface as LLMError, chained from the original
                out.append(type(e.__cause__).__name__)
        return out

    flow = rt.Flow("shared-model-budget", entry_point=driver)
    assert flow.invoke() == ["a", "b", "MaxCallsExceededError"]
    # A new run is a new session, so the budget starts fresh.
    assert flow.invoke() == ["a", "b", "MaxCallsExceededError"]


def test_agent_model_middleware_lock_runs_without_copying(mock_llm):
    shared_lock = Lock()
    agent = rt.agent_node(
        "Agent", llm=mock_llm(custom_response="hello"), model_middleware=[shared_lock]
    )

    flow = rt.Flow("agent-model-lock", entry_point=agent)
    assert flow.invoke(user_input="hi").content == "hello"
    assert agent._user_model_middleware[0] is shared_lock


def test_lock_middleware_shared_across_nodes_preserves_reference():
    """Lock instances survive Node.safe_copy() via MiddlewareChain.__deepcopy__."""
    shared_lock = Lock()

    @rt.function_node(middleware=[shared_lock])
    def t1(x: int) -> int:
        return x

    @rt.function_node(middleware=[shared_lock])
    def t2(x: int) -> int:
        return x

    node1 = t1.node_type()
    node2 = t2.node_type()

    # safe_copy must preserve the Lock reference
    copied_node = node1.safe_copy()
    assert copied_node.middleware.middleware[0] is shared_lock

    # Both nodes share the same Lock
    assert node1.middleware.middleware[0] is node2.middleware.middleware[0]


def test_separate_flows_get_independent_budgets():
    """Two sequential runs sharing a MaxCalls instance each start fresh."""
    shared = MaxCalls(2, custom_message="cap hit")

    @rt.function_node(middleware=[shared])
    def tool(x: str) -> str:
        return x

    @rt.function_node
    async def driver(n: int) -> list[str]:
        out = []
        for i in range(n):
            try:
                out.append(await rt.call(tool, x=str(i)))
            except Exception as e:
                out.append(type(e).__name__)
        return out

    flow_a = rt.Flow("session-a", entry_point=driver)
    flow_b = rt.Flow("session-b", entry_point=driver)

    assert flow_a.invoke(n=3) == ["0", "1", "MaxCallsExceededError"]
    assert flow_b.invoke(n=3) == ["0", "1", "MaxCallsExceededError"]


def test_overlapping_sessions_get_independent_budgets():
    """Two runs executing at the same time do not spend each other's budget."""
    shared = MaxCalls(2, custom_message="cap hit")

    @rt.function_node(middleware=[shared])
    async def tool(x: str) -> str:
        # Yield so the two runs genuinely interleave rather than running
        # start-to-finish one after the other.
        await asyncio.sleep(0)
        return x

    @rt.function_node
    async def driver(n: int) -> list[str]:
        out = []
        for i in range(n):
            try:
                out.append(await rt.call(tool, x=str(i)))
            except Exception as e:
                out.append(type(e).__name__)
        return out

    async def run_both() -> list[list[str]]:
        flow_a = rt.Flow("overlap-a", entry_point=driver)
        flow_b = rt.Flow("overlap-b", entry_point=driver)
        return await asyncio.gather(flow_a.ainvoke(n=3), flow_b.ainvoke(n=3))

    results = asyncio.run(run_both())
    assert results == [
        ["0", "1", "MaxCallsExceededError"],
        ["0", "1", "MaxCallsExceededError"],
    ]


def test_call_count_readable_after_the_run_finishes():
    budget = MaxCalls(5)

    @rt.function_node(middleware=[budget])
    def tool(x: str) -> str:
        return x

    @rt.function_node
    async def driver(n: int) -> int:
        for i in range(n):
            await rt.call(tool, x=str(i))
        return budget.call_count

    flow = rt.Flow("post-run-inspection", entry_point=driver)
    assert flow.invoke(n=3) == 3

    # Outside the run the budget still reports what that run spent.
    assert budget.call_count == 3

    budget.reset()
    assert budget.call_count == 0


def test_a_run_that_only_reads_keeps_the_last_spend_visible():
    budget = MaxCalls(5)

    @rt.function_node(middleware=[budget])
    def tool() -> str:
        return "ok"

    @rt.function_node
    async def spend() -> None:
        for _ in range(3):
            await rt.call(tool)

    @rt.function_node
    async def read() -> int:
        return budget.call_count

    rt.Flow("spend", entry_point=spend).invoke()
    assert rt.Flow("read-only", entry_point=read).invoke() == 0
    assert budget.call_count == 3


def test_reset_all_resets_every_run_still_in_progress():
    budget = MaxCalls(2)
    spent = {"first": asyncio.Event(), "second": asyncio.Event()}
    resumed = asyncio.Event()

    @rt.function_node(middleware=[budget])
    def tool() -> str:
        return "ok"

    @rt.function_node
    async def long_run(name: str, calls: int) -> int:
        for _ in range(calls):
            await rt.call(tool)
        spent[name].set()
        await resumed.wait()
        await rt.call(tool)  # over budget unless reset_all reached this run
        return budget.call_count

    async def main() -> list[int]:
        first = asyncio.create_task(
            rt.Flow("first", entry_point=long_run).ainvoke(name="first", calls=2)
        )
        await spent["first"].wait()
        # the second run makes the latest call, so reset() alone would miss the first
        second = asyncio.create_task(
            rt.Flow("second", entry_point=long_run).ainvoke(name="second", calls=1)
        )
        await spent["second"].wait()
        budget.reset_all()
        resumed.set()
        return list(await asyncio.gather(first, second))

    assert asyncio.run(main()) == [1, 1]


def test_finished_runs_leave_nothing_on_the_instance():
    """Each session's counter ends with its session, so a long-lived budget never grows."""
    budget = MaxCalls(1)

    @rt.function_node(middleware=[budget])
    def tool() -> str:
        return "ok"

    @rt.function_node
    async def driver() -> str:
        return await rt.call(tool)

    assert rt.Flow("first-run", entry_point=driver).invoke() == "ok"
    first_count = weakref.ref(budget._last)

    for i in range(3):
        assert rt.Flow(f"run-{i}", entry_point=driver).invoke() == "ok"

    gc.collect()
    assert first_count() is None
    # The most recent run stays readable.
    assert budget.call_count == 1


def test_agent_nodes_share_one_budget_instance():
    """agent_node keeps the caller's middleware instance, so budgets combine."""
    shared = MaxCalls(3)

    agent_a = rt.agent_node("AgentA", llm=None, middleware=[shared])
    agent_b = rt.agent_node("AgentB", llm=None, middleware=[shared])

    assert agent_a._user_middleware[0] is shared
    assert agent_a._user_middleware[0] is agent_b._user_middleware[0]


def test_agent_nodes_share_one_lock_instance():
    """The same applies to Lock, which is useless unless shared by reference."""
    shared_lock = Lock()

    agent_a = rt.agent_node("AgentA", llm=None, middleware=[shared_lock])
    agent_b = rt.agent_node("AgentB", llm=None, middleware=[shared_lock])

    assert agent_a._user_middleware[0] is shared_lock
    assert agent_a._user_middleware[0] is agent_b._user_middleware[0]


def test_agent_node_model_middleware_keeps_caller_instance():
    budget = MaxCalls(2)

    agent = rt.agent_node("Agent", llm=None, model_middleware=[budget])

    assert agent._user_model_middleware[0] is budget


def test_bare_top_level_calls_each_open_their_own_session():
    """A top-level rt.call outside any session is its own run, so it starts fresh."""
    budget = MaxCalls(2, custom_message="cap hit")

    @rt.function_node(middleware=[budget])
    def tool(x: str) -> str:
        return x

    async def call_four_times() -> list[str]:
        out = []
        for i in range(4):
            try:
                out.append(await rt.call(tool, x=str(i)))
            except Exception as e:
                out.append(type(e).__name__)
        return out

    assert asyncio.run(call_four_times()) == ["0", "1", "2", "3"]


def test_reading_the_count_adds_nothing_to_the_context():
    budget = MaxCalls(2)

    @rt.function_node
    async def read() -> tuple[int, list[str]]:
        return budget.call_count, list(rt.context.keys())

    assert rt.Flow("read-only-keys", entry_point=read).invoke() == (0, [])


def test_the_count_is_recorded_as_plain_data():
    budget = MaxCalls(5)

    @rt.function_node(middleware=[budget])
    def tool() -> str:
        return "ok"

    @rt.function_node
    async def driver() -> list[object]:
        await rt.call(tool)
        await rt.call(tool)
        return [
            json.loads(json.dumps(rt.context.get(key), cls=RTJSONEncoder))
            for key in rt.context.keys()
        ]

    assert rt.Flow("plain-data", entry_point=driver).invoke() == [{"calls": 2}]


def test_runs_of_a_seeded_flow_keep_separate_budgets():
    budget = MaxCalls(1)
    seed = {"user": "alice"}

    @rt.function_node(middleware=[budget])
    def tool() -> str:
        return "ok"

    @rt.function_node
    async def driver() -> str:
        return await rt.call(tool)

    flow = rt.Flow("seeded", entry_point=driver, context=seed)

    assert [flow.invoke() for _ in range(2)] == ["ok", "ok"]
    assert seed == {"user": "alice"}
