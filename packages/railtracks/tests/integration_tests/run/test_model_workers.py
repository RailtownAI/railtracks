"""Blocking agent calls must leave the event loop's executor available to tools."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import railtracks as rt
from railtracks.llm import EchoLLM, MessageHistory, Response


async def test_agent_uses_separate_worker_and_keeps_session():
    calls = []
    payloads = []

    class Probe(EchoLLM):
        def _chat(self, messages: MessageHistory) -> Response:
            calls.append((threading.current_thread(), rt.session_id()))
            return super()._chat(messages)

    agent = rt.agent_node("Probe", llm=Probe(), system_message="Echo the request.")
    flow = rt.Flow("probe", agent, payload_callback=payloads.append)
    with ThreadPoolExecutor(max_workers=1) as default:
        asyncio.get_running_loop().set_default_executor(default)
        other_worker = await asyncio.to_thread(threading.current_thread)
        await flow.ainvoke("hello")

    [(model_worker, session_id)] = calls
    assert model_worker is not other_worker
    assert session_id == payloads[0]["session_id"]
