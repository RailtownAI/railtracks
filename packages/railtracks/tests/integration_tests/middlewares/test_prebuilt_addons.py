"""Integration tests for the prebuilt middleware (`rt.prebuilt.middleware.Retry`,
`rt.prebuilt.middleware.ContextInjection`, `rt.prebuilt.middleware.ToolProgress`)
wired through real nodes.

ContextInjection's session/config gating is covered in
test_middleware_integration.py (TestContextInjection) and unit_tests/prompt;
here the focus is Retry in both slots — the acceptance criterion of #1273 — and
ToolProgress's start/finish broadcasts — the acceptance criterion of #1946.
"""

from __future__ import annotations

import litellm
import pytest
import railtracks as rt
from railtracks.built_nodes.llm.response import StringResponse
from railtracks.llm.retries import FixedRetry


def _rate_limit_error() -> litellm.exceptions.RateLimitError:
    return litellm.exceptions.RateLimitError(
        message="rate limited", llm_provider="openai", model="gpt-4o"
    )


def _fast_retry(max_tries: int = 3, **kwargs) -> rt.prebuilt.middleware.Retry:
    return rt.prebuilt.middleware.Retry(
        approach=FixedRetry(max_tries=max_tries, delay=0.0), **kwargs
    )


@pytest.mark.asyncio
async def test_retry_in_model_middleware_recovers_from_transient_llm_error(mock_llm):
    llm = mock_llm(custom_response="recovered", errors=[_rate_limit_error])

    agent = rt.agent_node(
        name="retry-model",
        llm=llm,
        model_middleware=[_fast_retry()],
    )

    out = await rt.Flow(
        "test_retry_in_model_middleware_recovers_from_transient_llm_error", agent
    ).ainvoke("hi")

    assert isinstance(out, StringResponse)
    assert "recovered" in out.text


@pytest.mark.asyncio
async def test_retry_in_node_middleware_retries_a_flaky_function():
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("transient")
        return "done"

    node = rt.function_node(
        flaky,
        middleware=[_fast_retry(retry_on=(Exception,))],
    )

    out = await rt.Flow(
        "test_retry_in_node_middleware_retries_a_flaky_function", node
    ).ainvoke()

    assert out == "done"
    assert calls["n"] == 3


@pytest.mark.asyncio
async def test_retry_exhaustion_surfaces_after_max_tries(mock_llm):
    llm = mock_llm(
        custom_response="never reached",
        errors=[_rate_limit_error, _rate_limit_error, _rate_limit_error],
    )

    agent = rt.agent_node(
        name="retry-exhausted",
        llm=llm,
        model_middleware=[_fast_retry(max_tries=2)],
    )

    with pytest.raises(Exception):
        await rt.Flow("test_retry_exhaustion_surfaces_after_max_tries", agent).ainvoke(
            "hi"
        )


@pytest.mark.asyncio
async def test_tool_progress_broadcasts_start_then_finish():
    def send_email() -> str:
        return "sent"

    node = rt.function_node(
        send_email,
        middleware=[rt.prebuilt.middleware.ToolProgress("Sending email")],
    )

    messages: list[str] = []
    out = await rt.Flow(
        "test_tool_progress_broadcasts_start_then_finish",
        node,
        broadcast_callback=messages.append,
    ).ainvoke()

    assert out == "sent"
    assert messages == ["Sending email...", "Sending email done"]


@pytest.mark.asyncio
async def test_tool_progress_custom_finish_message():
    def noop() -> None:
        return None

    node = rt.function_node(
        noop,
        middleware=[
            rt.prebuilt.middleware.ToolProgress(
                "Indexing", finish_message="Index ready"
            )
        ],
    )

    messages: list[str] = []
    await rt.Flow(
        "test_tool_progress_custom_finish_message",
        node,
        broadcast_callback=messages.append,
    ).ainvoke()

    assert messages == ["Indexing...", "Index ready"]


@pytest.mark.asyncio
async def test_tool_progress_skips_finish_message_when_call_raises():
    def flaky() -> None:
        raise ValueError("boom")

    node = rt.function_node(
        flaky,
        middleware=[rt.prebuilt.middleware.ToolProgress("Flaky tool")],
    )

    messages: list[str] = []
    with pytest.raises(Exception):
        await rt.Flow(
            "test_tool_progress_skips_finish_message_when_call_raises",
            node,
            broadcast_callback=messages.append,
        ).ainvoke()

    assert messages == ["Flaky tool..."]
