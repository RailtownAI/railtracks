# Fallback

Use `Fallback` when another node can handle the same request. For example, if one provider rate limits your agent, a backup agent can answer using a different provider. To try the same node again, use [Retry](retry.md).

The example below simulates a rate limit with two offline models.

```python
--8<-- "docs/scripts/prebuilt_middleware.py:fallback"
```

Pass one or more backups in order. Each backup runs through `rt.call` with the original arguments and appears as its own node in the session. The first success supplies the result. Backups must accept the same arguments and return the same kind of result. A failure outside `on` propagates immediately. If all attempts fail with matching errors, you get the last error.

## Choosing when to switch

`on` defaults to `(LLMError,)`. Supply a tuple of exception classes to narrow or replace that default. Cancellation, fatal errors, exhausted `MaxCalls` budgets, local deadlines, guardrail blocks and verifier rejections stop the attempt even with `on=(Exception,)`. A provider timeout can still trigger fallback. Use a narrow filter if you only want to handle rate limits.

A backup starts without the primary's partial conversation. Tools can run again, including tools that send a message or write data. Only use fallback when repeating that work is safe. Each fallback chain tries a given node once, even if two backups point to it or a cycle leads back to the primary. Calls made from inside a node body have their own fallback chain.

## Middleware order and budgets

Put `Fallback` last in `middleware` so input verifiers can approve or rewrite the arguments before dispatch and output verifiers can check the winning result. A backup must carry the primary's model guardrail instances. Other model middleware is local to each agent.

To cap total model calls, pass the same [MaxCalls](max_calls.md) instance in each agent's `model_middleware`. Separate instances give each agent its own budget. A node-level cap outside `Fallback` counts calls to the wrapped node.

Streaming and sessions with `end_on_error=True` propagate the primary error without starting a backup. A nested `rt.call` cannot continue a stream, and a strict session can stop as soon as a child fails.
