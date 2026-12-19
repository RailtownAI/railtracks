import asyncio

import pytest
import railtracks as rt
from railtracks.exceptions import GlobalTimeOutError


async def test_call_passes_arguments_to_node():
    @rt.function_node
    async def combine(text: str, suffix: str = "!") -> str:
        """Append a suffix to text."""
        return text + suffix

    assert await rt.call(combine, "hello", suffix="?") == "hello?"


async def test_root_call_uses_session_timeout():
    @rt.function_node
    async def slow() -> None:
        """Wait for cancellation."""
        await asyncio.Event().wait()

    with rt.Session(flow_name="timeout", timeout=0.01, save_state=False):
        with pytest.raises(GlobalTimeOutError) as exc:
            await rt.call(slow)

    assert exc.value.timeout == 0.01


async def test_root_call_preserves_node_timeout_error():
    @rt.function_node
    async def raises_timeout() -> None:
        """Raise a timeout from inside the node."""
        raise TimeoutError("node timeout")

    with pytest.raises(TimeoutError, match="node timeout"):
        await rt.call(raises_timeout)
