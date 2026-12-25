"""Blocking LiteLLM calls and streams share the configured model workers."""

import asyncio
import threading

import pytest
from railtracks.llm import _workers


@pytest.fixture(autouse=True)
def isolated_pool(monkeypatch):
    monkeypatch.setattr(_workers, "_pool", None)
    monkeypatch.setenv("RAILTRACKS_MODEL_CALL_WORKERS", "1")
    yield
    if _workers._pool is not None:
        _workers._pool.shutdown()


@pytest.mark.parametrize("value", ["0", "-1", "many"])
async def test_invalid_worker_count_fails_before_starting_stream(
    monkeypatch, mock_litellm_wrapper, message_history, value
):
    monkeypatch.setenv("RAILTRACKS_MODEL_CALL_WORKERS", value)
    stream = mock_litellm_wrapper().astream_chat(message_history)
    with pytest.raises(ValueError, match="RAILTRACKS_MODEL_CALL_WORKERS"):
        await asyncio.wait_for(anext(stream), timeout=5)


async def test_worker_limit_applies_to_concurrent_calls(monkeypatch):
    monkeypatch.setenv("RAILTRACKS_MODEL_CALL_WORKERS", "2")
    pair = threading.Barrier(2, timeout=5)

    def rendezvous():
        pair.wait()
        return threading.current_thread()

    workers = await asyncio.gather(
        *(_workers.submit_model_call(rendezvous) for _ in range(6))
    )
    assert len(set(workers)) == 2


def test_single_model_worker_is_reused_across_event_loops():
    async def get_worker():
        return await _workers.submit_model_call(threading.current_thread)

    assert asyncio.run(get_worker()) is asyncio.run(get_worker())


async def test_cancelled_stream_never_opens_behind_busy_chat(
    mock_litellm_wrapper, message_history, monkeypatch
):
    model = mock_litellm_wrapper()
    opened = threading.Event()
    release = threading.Event()
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    chat = model._chat

    def blocking_chat(messages):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(10)
        return chat(messages)

    def open_stream():
        opened.set()
        yield "unexpected"

    monkeypatch.setattr(model, "_chat", blocking_chat)
    pending = asyncio.create_task(model.achat(message_history))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        stream = model._bridge_sync_stream(open_stream)
        reader = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)  # Let the bridge submit to the occupied pool.
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
    finally:
        release.set()
        await pending

    # A later job on the sole worker cannot finish until the queue has drained.
    await _workers.submit_model_call(lambda: None)
    assert not opened.is_set()
