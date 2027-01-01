# Custom Middleware

The middleware system is designed to support the custom creation of middleware to fit your needs. Each decorator below wraps a plain function into a `Middleware` object. Node-level decorators can be passed to `middleware=` on either an [agent node](../overview.md#agent-node) or a [function node](../tools/function_tools.md#what-a-function-node-is). Model-level decorators can only be passed to `model_middleware=` on `rt.agent_node`. A `function_node` never calls a model, so it has no `model_middleware=` slot (the parameter doesn't exist on `function_node`, so passing one is a type/argument error, not a silent no-op).

| Decorator | Scope | Runs
|---|---|---|
| `rt.wrap_node` | Node | Wraps the whole node call. You decide if/how many times the inner call runs |
| `rt.post_node` | Node | Once, after the node completes successfully (skipped if it raises) | 
| `rt.wrap_llm` | Model | Wraps the whole model call. You decide if/how many times the inner call runs ||
| `rt.pre_llm` | Model | Once, before each model call, to transform the inputs |
| `rt.post_llm` | Model | Once, after each successful model call |

`wrap_node` and `wrap_llm` are the general-purpose forms. Every other decorator is a thin convenience built on top of one of them (`post_node` and `post_llm` only get to run the inner call once and act on its result; `pre_llm` only gets to transform the inputs before the inner call runs). 

!!! note "`wrap_node` / `wrap_llm` functions must be `async def`"
    `wrap_node` and `wrap_llm` re-invoke the inner call directly, so the function you decorate must be defined with `async def`. A plain `def` raises `TypeError` immediately for `wrap_node`, or fails with a confusing "can't be used in 'await' expression" error at call time for `wrap_llm`. `post_node`, `pre_llm`, and `post_llm` are more forgiving: they accept either a plain `def` or an `async def`.

## Node middleware

```python
--8<-- "docs/scripts/middleware.py:wrappers"
```

```python
--8<-- "docs/scripts/middleware.py:post_node_demo"
```

The same middleware attaches to a `function_node` exactly the same way, via `middleware=`:

```python
--8<-- "docs/scripts/middleware.py:function_node_demo"
```

## Model middleware

```python
--8<-- "docs/scripts/middleware.py:model_middleware_demo"
```

### Options for one request

A `wrap_llm` middleware can change the model's options for a single request by passing `options=` to the inner call. This one requires a tool on the first step after a user message, then leaves the choice to the model:

```python
--8<-- "docs/scripts/middleware.py:request_options"
```

Any option you could pass when creating the model works, such as `reasoning_effort`, and gets the same support checks. The value replaces the model's own for that request only, and `None` removes it. If several middleware set the same option, the one closest to the model wins. `llm_call.options` holds what earlier middleware set.

To limit which tools can be used without losing the prompt cache, leave `tools` alone and change only `tool_choice`, for example to OpenAI's `allowed_tools` form.

Options are saved in the run's record, on the `llm.invocation` event. For that reason, `api_key`, `api_base`, `base_url`, `client`, `headers` and `extra_headers` can't be set this way, and neither can what Railtracks sets itself: `messages`, `model`, `tools`, `response_format` and `stream`.

!!! note "Custom models"
    A model that subclasses `ModelBase` directly needs a `with_options` method for this. Without one, a request with options raises `NotImplementedError`.

## Middleware state

A middleware object is shared, never copied. Every node you attach it to (in either slot), every node `rt.couple` builds from those, and every run of every Flow, including runs happening at the same time, call the same instance. Where the middleware keeps its state decides how far that state reaches:

| State kept in | Shared by | Use it for |
|---|---|---|
| The instance (`self.count`) or a closure variable | Every run in the process, including concurrent ones | Process-wide resources: a client, a connection pool, a semaphore |
| `rt.context`, under a key the middleware owns | One run, since each run gets its own copy of the context dictionary | Per-run counters, budgets, and conversation state |

This counter keeps its count in `rt.context`, so each run starts from zero and concurrent runs never see each other's count:

```python
--8<-- "docs/scripts/middleware.py:per_run_state"
```

A fixed key is fine for a middleware defined once; name it after the middleware, as `"count_calls"` is here, so it doesn't clash with your other context keys. If you create several instances and each needs its own count, give each instance its own key: a class-based middleware can make one in `__init__` from a `uuid` or take it as a constructor argument, and a decorator one can be built by a factory function that does the same. When your own code is the caller, passing the value as an argument is often simpler still.

The prebuilt middleware follow the same split and are good references: [`MaxCalls`](prebuilt/list/max_calls.md) keeps its budget in `rt.context` under a key made per instance, [`ConversationMemory`](prebuilt/list/conversation_memory.md) stores its history in `rt.context`, and [`Lock`](prebuilt/list/lock.md) serializes the calls that share it.

!!! warning "Instance state is shared across concurrent runs"
    A per-run value kept on `self` mixes runs together: two runs in flight at once both read and write it, and a run sees whatever the previous one left behind. Keep per-run state in `rt.context`. When runs genuinely need to coordinate on shared state, put a [`Lock`](prebuilt/list/lock.md) outside the middleware that uses it.



