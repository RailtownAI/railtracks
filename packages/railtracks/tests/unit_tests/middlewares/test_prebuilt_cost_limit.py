"""Unit tests for the prebuilt CostLimit middleware."""

from __future__ import annotations

import asyncio

import pytest
import railtracks as rt
from railtracks.exceptions import LLMError
from railtracks.llm import AssistantMessage, MessageHistory, Response
from railtracks.llm.middleware import ModelOnlyMiddleware
from railtracks.llm.response import MessageInfo
from railtracks.prebuilt.middleware import CostLimit, CostLimitExceededError
from railtracks.prebuilt.middleware.cost_limit import _MAX_TRACKED_SESSIONS


def _response(total_cost: float | None) -> Response:
    return Response(
        message=AssistantMessage("ok"),
        message_info=MessageInfo(total_cost=total_cost),
    )


class _StubModel:
    """Stands in for the model call and records every request it actually receives."""

    def __init__(self, total_cost: float | None = 0.25):
        self.total_cost = total_cost
        self.sent = 0

    async def __call__(self, message_history, schema, tools):
        self.sent += 1
        return _response(self.total_cost)


def _history() -> MessageHistory:
    return MessageHistory([])


def test_cost_limit_is_a_model_only_middleware():
    assert isinstance(CostLimit(1.0), ModelOnlyMiddleware)


def test_cost_limit_is_named_after_its_class():
    assert CostLimit(1.0).name == "CostLimit"


def test_cost_limit_exceeded_error_is_exported_flat():
    from railtracks.prebuilt.middleware import CostLimitExceededError as PublicError

    assert PublicError is CostLimitExceededError


def test_max_cost_is_exposed():
    assert CostLimit(0.5).max_cost == 0.5


@pytest.mark.parametrize("bad", [0, -1, -0.01, float("nan"), float("inf"), True, "1"])
def test_invalid_max_cost_is_rejected(bad):
    with pytest.raises(ValueError, match="max_cost"):
        CostLimit(bad)


@pytest.mark.asyncio
async def test_calls_under_the_cap_are_sent_and_accounted():
    model = _StubModel(total_cost=0.25)
    limit = CostLimit(1.0)

    response = await limit.wrap(model)(_history(), None, None)

    assert response.message.content == "ok"
    assert model.sent == 1
    assert limit.spent == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_call_is_refused_before_send_once_cap_is_reached():
    model = _StubModel(total_cost=0.25)
    limit = CostLimit(0.5, custom_message="budget gone")

    await limit.wrap(model)(_history(), None, None)
    await limit.wrap(model)(_history(), None, None)
    assert model.sent == 2

    with pytest.raises(CostLimitExceededError, match="budget gone"):
        await limit.wrap(model)(_history(), None, None)

    # The refused request never reached the model, and spend did not move.
    assert model.sent == 2
    assert limit.spent == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_default_message_when_cap_is_reached():
    model = _StubModel(total_cost=1.0)
    limit = CostLimit(1.0)

    await limit.wrap(model)(_history(), None, None)
    with pytest.raises(CostLimitExceededError, match="Maximum cost exceeded"):
        await limit.wrap(model)(_history(), None, None)


@pytest.mark.asyncio
async def test_failed_call_records_no_spend():
    async def broken(message_history, schema, tools):
        raise ValueError("broken")

    limit = CostLimit(1.0)

    with pytest.raises(ValueError, match="broken"):
        await limit.wrap(broken)(_history(), None, None)

    assert limit.spent == 0


@pytest.mark.asyncio
async def test_missing_cost_fails_closed():
    model = _StubModel(total_cost=None)
    limit = CostLimit(1.0)

    with pytest.raises(CostLimitExceededError, match="no total_cost"):
        await limit.wrap(model)(_history(), None, None)

    # Nothing was counted as free spend.
    assert limit.spent == 0


@pytest.mark.asyncio
async def test_missing_cost_is_not_counted_as_zero_spend():
    limit = CostLimit(1.0)

    priced = _StubModel(total_cost=0.3)
    await limit.wrap(priced)(_history(), None, None)

    unpriced = _StubModel(total_cost=None)
    with pytest.raises(CostLimitExceededError, match="no total_cost"):
        await limit.wrap(unpriced)(_history(), None, None)

    # Only the priced call moved the ledger.
    assert limit.spent == pytest.approx(0.3)


@pytest.mark.asyncio
async def test_reset_clears_the_active_session_spend():
    model = _StubModel(total_cost=0.25)
    limit = CostLimit(1.0)

    await limit.wrap(model)(_history(), None, None)
    assert limit.spent == pytest.approx(0.25)

    limit.reset()
    assert limit.spent == 0


def test_cost_limit_refuses_inside_single_run(mock_llm):
    llm = mock_llm(custom_response="hello")
    llm.mocked_message_info = MessageInfo(total_cost=0.4)
    budget = CostLimit(1.0, custom_message="cost cap hit")
    agent = rt.agent_node("Agent", llm=llm, model_middleware=[budget])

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

    flow = rt.Flow("cost-limit-single-run", entry_point=driver)
    # Spend before each call: 0, 0.4, 0.8 (all under 1.0), then 1.2 (refused).
    assert flow.invoke(n=4) == ["hello", "hello", "hello", "CostLimitExceededError"]
    assert budget.spent == pytest.approx(1.2)


def test_each_run_gets_a_fresh_budget(mock_llm):
    llm = mock_llm(custom_response="hello")
    llm.mocked_message_info = MessageInfo(total_cost=0.4)
    budget = CostLimit(0.5)
    agent = rt.agent_node("Agent", llm=llm, model_middleware=[budget])

    @rt.function_node
    async def driver(n: int) -> list[str]:
        out = []
        for i in range(n):
            try:
                out.append((await rt.call(agent, user_input=f"q{i}")).content)
            except LLMError as e:
                out.append(type(e.__cause__).__name__)
        return out

    flow = rt.Flow("cost-limit-fresh-run", entry_point=driver)
    expected = ["hello", "hello", "CostLimitExceededError"]
    assert flow.invoke(n=3) == expected
    assert flow.invoke(n=3) == expected


def test_overlapping_sessions_get_independent_budgets(mock_llm):
    llm = mock_llm(custom_response="hello")
    llm.mocked_message_info = MessageInfo(total_cost=0.4)
    shared = CostLimit(0.5)
    agent = rt.agent_node("Agent", llm=llm, model_middleware=[shared])

    @rt.function_node
    async def driver() -> list[str]:
        out = []
        for i in range(3):
            try:
                out.append((await rt.call(agent, user_input=f"q{i}")).content)
            except LLMError as e:
                out.append(type(e.__cause__).__name__)
        return out

    async def run_both():
        flow_a = rt.Flow("cost-overlap-a", entry_point=driver)
        flow_b = rt.Flow("cost-overlap-b", entry_point=driver)
        return await asyncio.gather(flow_a.ainvoke(), flow_b.ainvoke())

    expected = ["hello", "hello", "CostLimitExceededError"]
    assert asyncio.run(run_both()) == [expected, expected]


def test_retained_session_spend_is_bounded(mock_llm):
    llm = mock_llm(custom_response="hello")
    llm.mocked_message_info = MessageInfo(total_cost=0.1)
    budget = CostLimit(1.0)
    agent = rt.agent_node("Agent", llm=llm, model_middleware=[budget])

    @rt.function_node
    async def driver() -> str:
        return (await rt.call(agent, user_input="hi")).content

    for i in range(_MAX_TRACKED_SESSIONS + 10):
        assert rt.Flow(f"cost-run-{i}", entry_point=driver).invoke() == "hello"

    assert len(budget._session_spend) == _MAX_TRACKED_SESSIONS
    # The most recent run is never the one evicted.
    assert budget.spent == pytest.approx(0.1)
