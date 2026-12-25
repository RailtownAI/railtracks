"""Fallback across real agent nodes, without provider credentials."""

import pytest
import railtracks as rt
from railtracks.exceptions import LLMError
from railtracks.guardrails import GuardrailBlockedError, GuardrailDecision
from railtracks.middleware.verdict import Verdict, VerifierRejectedError
from railtracks.prebuilt.middleware import (
    Fallback,
    MaxCalls,
    MaxCallsExceededError,
    Timeout,
    post_verifier,
    pre_verifier,
)


@pytest.mark.asyncio
async def test_exhausted_model_budget_never_calls_backup():
    budget = MaxCalls(1)
    attempts = MaxCalls(2)
    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM(), model_middleware=[attempts])

    primary = rt.agent_node(
        "Primary",
        llm=rt.llm.EchoLLM(),
        model_middleware=[budget],
        middleware=[Fallback(backup)],
    )

    @rt.function_node
    async def twice():
        await rt.call(primary, "first")
        return await rt.call(primary, "second")

    with pytest.raises(LLMError) as error:
        await rt.call(twice)
    assert isinstance(error.value.__cause__, MaxCallsExceededError)
    assert attempts.call_count == 0


def unavailable():
    return RuntimeError("provider down")


@pytest.mark.asyncio
async def test_agent_backups_share_a_budget(mock_llm):
    budget = MaxCalls(3)

    def agent(name, model, *backups):
        return rt.agent_node(
            name,
            llm=model,
            model_middleware=[budget],
            middleware=[Fallback(*backups)] if backups else [],
        )

    last = agent("Last", mock_llm(custom_response="recovered"))
    first = agent("First", mock_llm(errors=[unavailable]))
    primary = agent("Primary", mock_llm(errors=[unavailable]), first, last)
    assert (await rt.call(primary, "hello")).text == "recovered"
    assert budget.call_count == 3


@pytest.mark.asyncio
async def test_model_timeout_does_not_trigger_backup():
    attempts = MaxCalls(1)
    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM(), model_middleware=[attempts])
    primary = rt.agent_node(
        "Primary",
        llm=rt.llm.EchoLLM(),
        model_middleware=[Timeout(0)],
        middleware=[Fallback(backup)],
    )
    with pytest.raises(LLMError) as error:
        await rt.call(primary, "hello")
    assert isinstance(error.value.__cause__, TimeoutError)
    assert attempts.call_count == 0


@pytest.mark.asyncio
async def test_streamed_run_propagates_failure():
    class BrokenStream(rt.llm.EchoLLM):
        async def _astream_chat(self, messages):
            yield "partial"
            raise RuntimeError("stream failed")

    attempts = MaxCalls(1)
    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM(), model_middleware=[attempts])
    primary = rt.agent_node(
        "Primary", llm=BrokenStream(), middleware=[Fallback(backup)]
    )
    chunks = []
    with pytest.raises(LLMError, match="stream failed"):
        async for chunk in rt.astream(primary, "hello"):
            chunks.append(chunk)
    assert chunks == ["partial"]
    assert attempts.call_count == 0


@pytest.mark.asyncio
async def test_strict_run_stops_at_primary(mock_llm):
    attempts = MaxCalls(1)
    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM(), model_middleware=[attempts])
    primary = rt.agent_node(
        "Primary", llm=mock_llm(errors=[unavailable]), middleware=[Fallback(backup)]
    )
    with rt.Session(end_on_error=True):
        with pytest.raises(LLMError):
            await rt.call(primary, "hello")
    assert attempts.call_count == 0


@pytest.mark.asyncio
async def test_guardrail_rejection_survives_broad_filter():
    @rt.input_guard
    def block(event):
        return GuardrailDecision.block("blocked")

    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM())
    primary = rt.agent_node(
        "Primary",
        llm=rt.llm.EchoLLM(),
        model_middleware=[block],
        middleware=[Fallback(backup, on=(Exception,))],
    )
    with pytest.raises(GuardrailBlockedError):
        await rt.call(primary, "hello")


@pytest.mark.asyncio
async def test_backup_cannot_bypass_output_guard(mock_llm):
    @rt.output_guard
    def block(event):
        return GuardrailDecision.block("blocked")

    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM())
    primary = rt.agent_node(
        "Primary",
        llm=mock_llm(errors=[unavailable]),
        model_middleware=[block],
        middleware=[Fallback(backup)],
    )
    with pytest.raises(ValueError, match="guardrails"):
        await rt.call(primary, "hello")


@pytest.mark.asyncio
async def test_verifier_rejection_is_terminal():
    @pre_verifier
    def deny(user_input):
        return Verdict(accepted=False, comment="denied")

    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM())
    primary = rt.agent_node(
        "Primary",
        llm=rt.llm.EchoLLM(),
        middleware=[Fallback(backup, on=(Exception,)), deny],
    )
    with pytest.raises(VerifierRejectedError, match="denied"):
        await rt.call(primary, "hello")


@pytest.mark.asyncio
async def test_outer_verifier_reviews_backup_response(mock_llm):
    @post_verifier
    def review(result, user_input):
        return Verdict(accepted=False, comment=result.text)

    backup = rt.agent_node("Backup", llm=mock_llm(custom_response="reviewed"))
    primary = rt.agent_node(
        "Primary",
        llm=mock_llm(errors=[unavailable]),
        middleware=[review, Fallback(backup)],
    )
    with pytest.raises(VerifierRejectedError, match="reviewed"):
        await rt.call(primary, "hello")


@pytest.mark.asyncio
async def test_exhausted_shared_budget_stops_remaining_backups(mock_llm):
    budget = MaxCalls(1)
    attempts = MaxCalls(2)
    last = rt.agent_node("Last", llm=rt.llm.EchoLLM(), model_middleware=[attempts])
    first = rt.agent_node("First", llm=rt.llm.EchoLLM(), model_middleware=[budget])
    primary = rt.agent_node(
        "Primary",
        llm=mock_llm(errors=[unavailable]),
        model_middleware=[budget],
        middleware=[Fallback(first, last)],
    )
    with pytest.raises(LLMError) as error:
        await rt.call(primary, "hello")
    assert isinstance(error.value.__cause__, MaxCallsExceededError)
    assert attempts.call_count == 0


@pytest.mark.asyncio
async def test_inner_verifier_cannot_be_skipped(mock_llm):
    @post_verifier
    def review(result, user_input):
        return Verdict(accepted=False)

    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM())
    primary = rt.agent_node(
        "Primary",
        llm=mock_llm(errors=[unavailable]),
        middleware=[Fallback(backup), review],
    )
    with pytest.raises(ValueError, match="Place Fallback last"):
        await rt.call(primary, "hello")


@pytest.mark.asyncio
async def test_model_slot_rejected():
    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM())
    primary = rt.agent_node(
        "Primary", llm=rt.llm.EchoLLM(), model_middleware=[Fallback(backup)]
    )
    with pytest.raises(LLMError) as error:
        await rt.call(primary, "hello")
    assert isinstance(error.value.__cause__, TypeError)
    assert "model_middleware" in str(error.value.__cause__)


@pytest.mark.asyncio
async def test_shared_output_guard_checks_backup(mock_llm):
    @rt.output_guard
    def block(event):
        return GuardrailDecision.block("blocked")

    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM(), model_middleware=[block])
    primary = rt.agent_node(
        "Primary",
        llm=mock_llm(errors=[unavailable]),
        model_middleware=[block],
        middleware=[Fallback(backup)],
    )
    with pytest.raises(GuardrailBlockedError):
        await rt.call(primary, "hello")


@pytest.mark.asyncio
async def test_agent_in_another_node_has_an_independent_fallback(mock_llm):
    backup = rt.agent_node("Backup", llm=rt.llm.EchoLLM())
    fallback = Fallback(backup)
    child = rt.agent_node(
        "Child", llm=mock_llm(errors=[unavailable]), middleware=[fallback]
    )

    @rt.function_node(middleware=[fallback])
    async def parent(value: str):
        return await rt.call(child, user_input="child " + value)

    result = await rt.call(parent, "input")
    assert "child input" in result.text
