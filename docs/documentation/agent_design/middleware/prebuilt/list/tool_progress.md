# ToolProgress

`ToolProgress` reports when a wrapped call starts and finishes, so a live UI can show progress for a slow tool instead of going quiet while it runs. It is node middleware: use `middleware=` on a `function_node` or `agent_node`.

```python
--8<-- "docs/scripts/prebuilt_middleware.py:tool_progress"
```

`ToolProgress` broadcasts its messages with [`rt.broadcast`](../../../../advanced/context.md), so they reach whatever `broadcast_callback` you passed to `rt.Flow` (or `rt.Session`, or `rt.set_config`). The default start message is `"{label}..."` and the default finish message is `"{label} done"`; pass `finish_message` to use something else.

The finish message is only broadcast once the wrapped call returns. A call that raises skips it, so the UI never reports completion for a tool that actually failed.
