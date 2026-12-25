"""Fallback configuration, routing and control flow."""

import asyncio
from types import SimpleNamespace

import pytest
import railtracks as rt
from railtracks.exceptions import LLMError, LLMRateLimitError
from railtracks.nodes.nodes import Node
from railtracks.prebuilt.middleware import Fallback


@rt.function_node
def echo(value: str) -> str:
    """Return the input unchanged."""
    return value


def test_invalid_backup():
    with pytest.raises(ValueError, match="at least one"):
        Fallback()
    for invalid in (Node, "node", SimpleNamespace(node_type=echo.node_type)):
        with pytest.raises(TypeError, match="concrete"):
            Fallback(invalid)


@pytest.mark.parametrize(
    "on", [(), [LLMError], (None,), (BaseException,), (asyncio.CancelledError,)]
)
def test_invalid_on(on):
    with pytest.raises(TypeError, match="tuple"):
        Fallback(echo, on=on)


@pytest.mark.asyncio
async def test_primary_success_and_nonmatching_errors_skip_backups():
    fallback = Fallback(echo, on=(LLMRateLimitError,))

    async def primary(value):
        if value == "bad":
            raise LLMError(reason="different error")
        return "primary"

    assert await fallback.wrap(primary)("ok") == "primary"
    with pytest.raises(LLMError, match="different error"):
        await fallback.wrap(primary)("bad")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [asyncio.CancelledError(), LLMError(reason="fatal", fatal=True)]
)
async def test_control_flow_always_propagates(failure):
    async def primary(value):
        raise failure

    with pytest.raises(type(failure)) as caught:
        await Fallback(echo, on=(Exception,)).wrap(primary)("hello")
    assert caught.value is failure


@pytest.mark.asyncio
async def test_order_forwarding_and_terminal_error():
    attempts = []

    @rt.function_node
    def first(value: int, *, scale: int) -> int:
        """Fail the first backup."""
        attempts.append("first")
        raise ValueError("first failed")

    @rt.function_node
    def last(value: int, *, scale: int) -> int:
        """Multiply a positive value."""
        attempts.append("last")
        if value < 0:
            raise ValueError("last failed")
        return value * scale

    @rt.function_node(middleware=[Fallback(first, first, last, on=(ValueError,))])
    def primary(value: int, *, scale: int) -> int:
        """Always fail."""
        attempts.append("primary")
        raise ValueError("primary failed")

    assert await rt.call(primary, 2, scale=3) == 6
    assert attempts == ["primary", "first", "last"]
    with pytest.raises(ValueError, match="last failed"):
        await rt.call(primary, -1, scale=3)


@pytest.mark.asyncio
async def test_cycle_skips_primary_before_dispatch():
    attempts = []

    @rt.function_node
    def first() -> str:
        """Start the cycle."""
        attempts.append("first")
        raise LLMError(reason="first failed")

    @rt.function_node(middleware=[Fallback(first)])
    def second() -> str:
        """Point back to the first node."""
        attempts.append("second")
        raise LLMError(reason="second failed")

    first.node_type._user_middleware.append(Fallback(second))
    with pytest.raises(LLMError, match="second failed"):
        await rt.call(first)
    assert attempts == ["first", "second"]


@pytest.mark.asyncio
async def test_parent_and_child_can_share_fallback():
    fallback = Fallback(echo)

    @rt.function_node(middleware=[fallback])
    def child(value: str) -> str:
        """Fail so the child's backup handles its input."""
        raise LLMError(reason="down")

    @rt.function_node(middleware=[fallback])
    async def parent(value: str) -> str:
        """Call a child with different input from the parent."""
        return await rt.call(child, "child " + value)

    assert await rt.call(parent, "input") == "child input"


@pytest.mark.asyncio
async def test_backup_with_same_instance_cannot_call_itself():
    attempts = []

    @rt.function_node
    def backup(value: str) -> str:
        """Fail instead of recovering."""
        attempts.append(value)
        raise LLMError(reason="backup failed")

    fallback = Fallback(backup)
    backup.node_type._user_middleware.append(fallback)

    @rt.function_node(middleware=[fallback])
    def primary(value: str) -> str:
        """Start a fallback attempt."""
        raise LLMError(reason="primary failed")

    with pytest.raises(LLMError, match="backup failed"):
        await rt.call(primary, "once")
    assert attempts == ["once"]


@pytest.mark.asyncio
async def test_nested_and_outer_lists_share_attempts_for_one_request():
    attempts = []

    @rt.function_node
    def last() -> str:
        """Fail the backup shared by both lists."""
        attempts.append("last")
        raise LLMError(reason="last failed")

    @rt.function_node(middleware=[Fallback(last)])
    def second() -> str:
        """Try the shared backup first."""
        attempts.append("second")
        raise LLMError(reason="second failed")

    @rt.function_node(middleware=[Fallback(second, last)])
    def primary() -> str:
        """Try the same backup after the second node."""
        attempts.append("primary")
        raise LLMError(reason="primary failed")

    for _ in range(2):
        with pytest.raises(LLMError, match="last failed"):
            await rt.call(primary)
    assert attempts == ["primary", "second", "last"] * 2
