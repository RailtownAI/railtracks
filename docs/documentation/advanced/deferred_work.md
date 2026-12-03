# Deferred Work

Some work does not belong in the answer's critical path: refreshing a cache, writing an audit record, sending a notification. `rt.defer` hands a callable to Railtracks from inside a node, and it runs after the flow has returned its result, so the caller never waits for it.

## Quick Start

```python
--8<-- "docs/scripts/deferred_work.py:defer_basics"
```

`rt.defer(fn, *args, **kwargs)` can be called from a node, a tool, or middleware while a run is active. The job starts once the run has finished, whether it succeeded or failed.

`flow.drain(timeout=None)` waits for the deferred work of that flow's finished runs and returns `True` once none is left, or `False` if the timeout expired first. You rarely need it: it exists for scripts and tests that want the result of a job before moving on.

## Async Jobs

`rt.defer` accepts sync and async callables. A coroutine function is run to completion on its own event loop, separate from the one `ainvoke` ran on. `drain` blocks, so call it with `asyncio.to_thread` from async code.

```python
--8<-- "docs/scripts/deferred_work.py:defer_async"
```

## Passing Values to a Job

A deferred job runs without the run's context, because the run has already closed. `rt.context` raises a `ContextError` inside it, so read what the job needs while the run is still active and pass it as an argument. Arguments are handed to the job as they are, without being copied.

```python
--8<-- "docs/scripts/deferred_work.py:defer_context"
```

## When a Job Fails

An exception in a job is never raised into the caller and never stops other jobs. It is logged as a warning and recorded as a `deferred.failed` event with the exception name and message. Jobs that succeed record `deferred.started` and `deferred.completed`, with the duration. These events are written to the session the job was deferred from, next to the rest of that run's events.

Jobs are not retried. A job that needs to retry should do so itself.

## Process Exit

Jobs that are still pending when the process exits are finished first, so a short script that never calls `drain` does not lose its deferred work. Calling `drain` is only about ordering, not about whether the job runs.

## Limits

* `rt.defer` must be called while the run is in progress. Outside a run, or from a task that outlives the run, it raises a `ContextError`, and a non-callable raises a `TypeError`.
* A job cannot call `rt.defer` itself, since it has no run. It can invoke a flow, and that flow's own runs can defer in turn.
* `flow.drain` raises a `RuntimeError` when called from inside a deferred job, since the job would be waiting for itself.
* `drain` waits only for the flow it is called on, and only for runs that have finished. Work deferred by a run that is still in progress has not been released yet.
* Jobs share a small pool of worker threads, so many slow jobs run a few at a time rather than all at once.
