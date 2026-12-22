# MaxCalls

`MaxCalls` is a middleware that limits the number of calls to a node or model. This can be useful if you want tools to be called just once per workflow, or in general if you want to limit the number of calls to a tool.

```python
import railtracks as rt
from railtracks.prebuilt.middleware import MaxCalls, MaxCallsExceededError


def some_api_call() -> str:
    return "API response"


# MaxCalls is slot-agnostic: use it as node middleware, model middleware, or both.
LimitedApiCall = rt.function_node(
    some_api_call,
    middleware=[MaxCalls(max_calls=3, custom_message="API call budget exhausted")],
)


@rt.function_node
async def use_the_budget() -> list[str]:
    """Four calls against a budget that covers three."""
    results = []
    for _ in range(4):
        try:
            results.append(await rt.call(LimitedApiCall))
        except MaxCallsExceededError as exc:
            results.append(str(exc))
    return results


print(rt.Flow("max-calls-demo", entry_point=use_the_budget).invoke())
# ['API response', 'API response', 'API response', 'API call budget exhausted']
```

Because it only controls the wrapped call, `MaxCalls` works in both `middleware=` (capping whole-node invocations) and `model_middleware=` (capping raw model calls inside the agent tool loop). The limit is enforced on the complete call in the selected slot.

### Workflow Run Scoping

The budget is scoped to the session, not to the node. Every call made during one session spends the same budget, however deeply nested, and each new session starts fresh. `flow.invoke()` opens a session per invocation, so a node budgeted at 3 gets 3 calls per run rather than 3 for the life of the process.

A bare top-level `rt.call()` is its own run

Called outside any flow, `rt.call()` opens a short-lived session for that single call, so a budget shared across several top-level calls resets on each and never fires. Put the calls behind one entry point and invoke it once to hold a single budget across all of them:

```python
@rt.function_node
async def spend_the_budget() -> None:
    """Both calls draw on the same budget."""
    await rt.call(tool, x="a")
    await rt.call(tool, x="b")


rt.Flow("budgeted-run", entry_point=spend_the_budget).invoke()
```

Inside a flow, `rt.call()` joins the running session and spends its budget as expected. This only bites bare top-level calls.

### Shared Budgets Across Nodes

A single `MaxCalls` instance shared across multiple nodes enforces a combined budget:

```python
shared_budget = MaxCalls(max_calls=5)

ToolA = rt.function_node(func_a, middleware=[shared_budget])
ToolB = rt.function_node(func_b, middleware=[shared_budget])
```

Calls to either `ToolA` or `ToolB` accumulate against the same budget of 5.

A single instance may be shared by `function_node` and `agent_node` alike, in either the `middleware` or the `model_middleware` slot, and `rt.couple` carries it over to the node it returns. All of them keep the instance you pass rather than a copy of it, so `call_count` and `reset()` on your handle act on the budget the nodes are actually spending.

### Inspecting and Resetting

You can inspect the current call count and reset the counter programmatically:

```python
budget = MaxCalls(max_calls=3)

# Inspect current spend (scoped to the active session)
print(budget.call_count)

# Reset the counter that call_count reads
budget.reset()

# Reset every counter: each run still in progress, and calls made outside a run
budget.reset_all()
```

Read `call_count` outside a run and it reports the run that last made a call, so you can check what a flow spent once `invoke()` returns. `reset()` resets that count, or the active session's when called inside a run. `reset_all()` also reaches every run still in progress, so you can lift the budget of runs you don't hold a handle to.

### Where the count lives

The count is kept in [`rt.context`](https://docs.railtracks.org/documentation/advanced/context/index.md) under a key made for each instance (it starts with `max_calls_`), which is why every run starts from zero and two instances never share a budget. The count ends with its session, so a long-lived `MaxCalls` keeps only the count of the most recent run. This is the same pattern described in [Middleware state](https://docs.railtracks.org/documentation/agent_design/middleware/custom/#middleware-state), and a good reference when writing your own.
