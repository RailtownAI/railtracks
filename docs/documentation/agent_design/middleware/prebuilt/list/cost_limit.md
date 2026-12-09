# CostLimit

`CostLimit` is a model middleware that caps how much a session can spend on model calls. Before each model call it checks the session's accumulated spend against `max_cost`; once the cap is reached the request is refused and never sent. After each call it adds the response's `total_cost`.

```python
--8<-- "docs/scripts/prebuilt_middleware.py:cost_limit"
```

`CostLimit` is model-only: attach it with `model_middleware=`. It runs once per model round trip, including each step of an agent's tool loop, so a tool-heavy run is stopped as soon as it spends past the cap.

### Workflow Run Scoping

Spend is tracked per session, the same way [MaxCalls](max_calls.md) scopes its count. Every model call in one session adds to the same total, and each new session starts at zero. `flow.invoke()` opens a session per invocation.

### Shared Budgets Across Agents

A single `CostLimit` instance shared by several agents enforces one combined budget for the session:

```python
shared_budget = CostLimit(max_cost=0.50)

planner = rt.agent_node("Planner", llm=llm, model_middleware=[shared_budget])
writer = rt.agent_node("Writer", llm=llm, model_middleware=[shared_budget])
```

### Units

`max_cost` is compared against `total_cost` as the provider reports it, so both must be in the same currency unit. `max_cost` must be a finite number greater than zero; anything else raises `ValueError` when the middleware is constructed.

### Failure Behavior

- **Cap reached:** the call is refused before it is sent and `CostLimitExceededError` is raised. Inside an agent this surfaces as an `LLMError` chained from the original error, as with other model middleware.
- **Missing cost:** some backends do not report `total_cost`. The middleware fails closed and raises `CostLimitExceededError` rather than counting that call as free. Use a backend that reports cost, or drop the middleware for that model.
- **Failed calls:** a call that raises records no spend, because its cost is not reported.
- **Overshoot:** the check happens before a call and the cost is added after it. Calls already in flight when the cap is reached can finish and push the total past `max_cost` by up to their own cost.

### Inspecting and Resetting

```python
budget = CostLimit(max_cost=1.00)

# Spend in the active session, or the run that just finished
print(budget.spent)

# Reset the spend for the current session
budget.reset()

# Reset spend for all sessions
budget.reset_all()
```

!!! warning "Only the 64 most recent sessions stay readable"

    Finished runs' spend is kept so it can be inspected afterwards, but a single `CostLimit` retains at most the 64 most recently used sessions. Reading `spent` for an evicted session reports `0`.
