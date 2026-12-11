# Deferred Work

Some work does not belong in the answer's critical path: refreshing a cache, writing an audit record, sending a notification. `rt.defer` hands a callable to Railtracks from inside a node, and it runs after the flow has returned its result, so the caller never waits for it.

## Quick Start

```python
--8<-- "docs/scripts/deferred_work.py:defer_basics"
```

`rt.defer(fn, *args, **kwargs)` can be called from a node, a tool, or middleware while a run is active. The job starts once the run has finished, whether it succeeded or failed.

A job's name in its events and logs is the function's qualified name. Arguments are never part of it, so a secret passed as an argument, including through `functools.partial`, is not leaked into the record.

## Defer After the Work Commits

A queued job runs even if the node that queued it is later cancelled or fails, including when the whole run fails or times out. Once `rt.defer` has been called, the job is no longer tied to how the node ends. So call `rt.defer` after the work it follows up on has committed: a node that defers after its own commit never queues a job for work that was cut off.

```python
--8<-- "docs/scripts/deferred_work.py:defer_after_commit"
```

## Async Jobs

`rt.defer` accepts sync and async callables. A coroutine function is run to completion on its own event loop, separate from the one `ainvoke` ran on.

```python
--8<-- "docs/scripts/deferred_work.py:defer_async"
```

## Passing Values to a Job

A deferred job runs without the run's context, because the run has already closed. `rt.context` raises a `ContextError` inside it, so read what the job needs while the run is still active and pass it as an argument. Arguments are handed to the job as they are, without being copied.

```python
--8<-- "docs/scripts/deferred_work.py:defer_context"
```

## When a Job Fails

An exception in a job is never raised into the caller and never stops other jobs. It is logged as a warning and recorded as a `deferred.failure` event with the exception name and message, so it appears in the visualizer's Failures view. A job that is cancelled, or that calls `sys.exit()`, is recorded the same way rather than vanishing. Jobs that succeed record `deferred.started` and `deferred.completed`, with the duration. These events are written to the session the job was deferred from, next to the rest of that run's events. Each one also carries `node_id`, the id of the node that called `rt.defer` (for middleware, the node it wraps), so a job can be traced back to where it was queued and found under that node in the visualizer. It is `None` when the job was deferred outside any node, such as from a `payload_callback`.

Jobs are not retried. A job that needs to retry should do so itself.

## Configuration

Deferred jobs share one pool for the whole process, so it is configured with environment variables, read once when the first job is released.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAILTRACKS_DEFERRED_MAX_WORKERS` | `4` | How many jobs run at once. An integer of at least 1. |
| `RAILTRACKS_DEFERRED_MAX_PENDING` | `1000` | How many released jobs may be waiting or running. An integer of at least 1. |
| `RAILTRACKS_DEFERRED_EXIT_TIMEOUT` | `30` | Seconds to wait for unfinished jobs when the process exits. A number of at least 0, where `0` does not wait. |

A value that is not valid is ignored with a warning and the default is used.

## Full Queue

When `RAILTRACKS_DEFERRED_MAX_PENDING` jobs are already waiting or running, a job that is released is dropped: it is never run, a warning is logged, and a `deferred.failure` event named `DeferredQueueFull` is recorded. The run is never blocked or failed by it.

## Process Exit

Jobs that are still pending when the process exits are given up to `RAILTRACKS_DEFERRED_EXIT_TIMEOUT` seconds to finish, so a short script does not lose its deferred work. A job still running after that is abandoned and a warning logged with the number of jobs left, so a hung job cannot keep the process from exiting. Raise the timeout if your jobs are slow.

## Limits

* `rt.defer` must be called while the run is in progress. Outside a run, before a run has started inside a `rt.Session`, or from a task that outlives the run, it raises a `ContextError`, and a non-callable raises a `TypeError`.
* A job cannot call `rt.defer` itself, since it has no run. It can invoke a flow, and that flow's own runs can defer in turn.
* Jobs are run by a fixed number of worker threads, so many slow jobs run a few at a time rather than all at once.
* Work deferred by a run that is still in progress has not been released yet, and a job that was dropped, abandoned at exit, or interrupted along with the process is not retried or persisted.
* Queued and running jobs live only in memory. A hard crash, such as running out of memory or a `SIGKILL`, loses them without a trace: no `deferred.failure` is recorded for them.
