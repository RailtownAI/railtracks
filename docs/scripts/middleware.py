# --8<-- [start: wrappers]
import railtracks as rt


@rt.wrap_node
async def retry(call, *args, **kwargs):
    """Retry the inner call up to 3 times."""
    last = None
    for _ in range(3):
        try:
            return await call(*args, **kwargs)
        except Exception as e:
            last = e

    raise RuntimeError(f"All retries exhausted: {last}") from last

# you can add the middleware to a node at creation time.
RetryAgent = rt.agent_node(name="Agent", llm=rt.llm.OpenAILLM("gpt-6-luna"), middleware=[retry])
# --8<-- [end: wrappers]


# --8<-- [start: wrappers_timed]
@rt.wrap_node
async def timed(call, *args, **kwargs):
    import time

    start = time.perf_counter()
    result = await call(*args, **kwargs)
    print(f"[timed] {(time.perf_counter() - start) * 1000:.1f} ms")
    return result
# --8<-- [end: wrappers_timed]


# --8<-- [start: post_node_demo]
@rt.post_node
def log_result(result):
    print("node finished:", result)
    return result


@rt.wrap_node
async def log_result_async(call, *args, **kwargs):
    result = await call(*args, **kwargs)
    print("node finished:", result)
    return result
# --8<-- [end: post_node_demo]


# --8<-- [start: model_middleware_demo]
@rt.pre_llm
def print_message(message_history: rt.llm.MessageHistory, schema, tools):
    print(message_history)
    return message_history, schema, tools


@rt.post_llm
def print_response(response: rt.llm.Response):
    print(response.message)
    return response


@rt.wrap_llm
async def periodic_failure(llm_call, message_history, schema, tools):
    import random

    if random.random() < 0.5:
        raise Exception("Random failure")
    return await llm_call(message_history, schema, tools)
# --8<-- [end: model_middleware_demo]


# --8<-- [start: request_options]
@rt.wrap_llm
async def tool_on_first_step(llm_call, message_history, schema, tools):
    if not tools or message_history[-1].role != "user":
        return await llm_call(message_history, schema, tools)
    return await llm_call(
        message_history, schema, tools, options={"tool_choice": "required"}
    )
# --8<-- [end: request_options]


# --8<-- [start: attach_creation]
CreationTimeAgent = rt.agent_node(
    name="Agent",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    middleware=[retry, log_result],  # runs once per agent call
    model_middleware=[print_message, print_response],  # runs once per model call
)
# --8<-- [end: attach_creation]


# --8<-- [start: attach_after_creation]
BaseAgent = rt.agent_node(name="Agent", llm=rt.llm.OpenAILLM("gpt-6-luna"))

ExtendedAgent = rt.couple(BaseAgent, middleware=[retry, log_result])

# --8<-- [end: attach_after_creation]


# couple() returns a NEW Node subclass; BaseAgent itself is untouched.
ExtendedAgent = rt.couple(BaseAgent, middleware=[retry, log_result])
# --8<-- [end: attach_after_creation]


# --8<-- [start: couple_name_demo]
LoggedAgent = rt.couple(BaseAgent, middleware=[log_result], name="Logged Agent")

BaseAgent.name()  # "Agent"
LoggedAgent.name()  # "Logged Agent"
# --8<-- [end: couple_name_demo]


# --8<-- [start: couple_toolset_demo]
todos = rt.prebuilt.tools.ToDoToolSet()

PlannerAgent = rt.agent_node(
    name="Planner",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    tool_nodes=[rt.couple(tool, middleware=[retry]) for tool in todos.tool_set()],
    system_message=rt.prebuilt.tools.ToDoToolSet.prompt(),
)
# --8<-- [end: couple_toolset_demo]


# --8<-- [start: function_node_demo]
# The same middleware works unchanged on a function_node. Only the node-level
# `middleware=` slot applies, since a function node never calls a model.
@rt.function_node(middleware=[retry])
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b
# --8<-- [end: function_node_demo]



# --8<-- [start: ordering_demo]
@rt.wrap_node
async def outer(call, *args, **kwargs):
    print("outer: before")
    result = await call(*args, **kwargs)
    print("outer: after")
    return result


@rt.wrap_node
async def inner(call, *args, **kwargs):
    print("inner: before")
    result = await call(*args, **kwargs)
    print("inner: after")
    return result


OrderedAgent = rt.agent_node(
    name="Agent", llm=rt.llm.OpenAILLM("gpt-6-luna"), middleware=[outer, inner]
)
# calling OrderedAgent prints, in order:
#   outer: before
#   inner: before
#   inner: after
#   outer: after
# --8<-- [end: ordering_demo]


# --8<-- [start: ordering_couple_demo]
# couple() adds its middleware as the new outermost layer, so calling it twice
# nests in reverse call order: whatever you couple() last wraps everything
# coupled before it, regardless of what the middleware happens to be named.
StepOne = rt.couple(BaseAgent, middleware=[outer])
StepTwo = rt.couple(StepOne, middleware=[inner])
# calling StepTwo prints, in order:
#   inner: before
#   outer: before
#   outer: after
#   inner: after
# --8<-- [end: ordering_couple_demo]



# --8<-- [start: prebuilt_model_middleware_demo]
from railtracks.prebuilt.guardrails import PIIRedactInputGuard, PIIRedactOutputGuard

GuardedAgent = rt.agent_node(
    name="pii-redact-demo",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    system_message="You are a concise assistant.",
    model_middleware=[PIIRedactInputGuard(), PIIRedactOutputGuard()],
)
# --8<-- [end: prebuilt_model_middleware_demo]

# --8<-- [start: prebuilt_contributions_timeout]
import asyncio

from railtracks.middleware.core import Middleware


class Timeout(Middleware):
    """Fail the wrapped call if it runs longer than ``seconds``."""

    def __init__(self, seconds: float):
        self._seconds = seconds
        super().__init__(self._middleware_fn)

    async def _middleware_fn(self, call, *args, **kwargs):
        return await asyncio.wait_for(call(*args, **kwargs), timeout=self._seconds)
# --8<-- [end: prebuilt_contributions_timeout]


# --8<-- [start: per_run_state]
@rt.wrap_node
async def count_calls(call, *args, **kwargs):
    """Count the calls a node makes in each run; every run starts from zero."""
    rt.context.put("count_calls", rt.context.get("count_calls", 0) + 1)
    return await call(*args, **kwargs)


CountedAgent = rt.agent_node(
    name="Agent", llm=rt.llm.OpenAILLM("gpt-6-luna"), middleware=[count_calls]
)
# --8<-- [end: per_run_state]
