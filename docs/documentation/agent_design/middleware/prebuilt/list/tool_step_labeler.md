# ToolStepLabeler

`ToolStepLabeler` records a human-readable `tool.label` event for each completed tool call before the next model call. Attach it with `model_middleware=`. Events include the tool-call ID, tool name, label, and parent agent node ID. `EventQuery` exposes these records through the `tool` namespace.

Provide a format string using tool arguments or a callable receiving the argument mapping and result text. Unconfigured tools and failed formatters use the tool name. Templates also use the tool name when tool execution fails, while callables can inspect the error text. Labels are limited to 200 characters and leave tool inputs, results, and returned history unchanged.

Place the labeler before `MaxCalls` or `Timeout` in `model_middleware=` so the last tool batch gets a label if either middleware stops the next model call.

```python
from railtracks.prebuilt.middleware import ToolStepLabeler

labeler = ToolStepLabeler(
    formatters={
        "set_color": "Changed the {target} colour to {color}",
        "search": lambda args, result: f"Search returned {result}",
    },
)

Designer = rt.agent_node(
    "Designer",
    llm=agent_model,
    tool_nodes=[set_color, search],
    model_middleware=[labeler],
)
```

Templates and callables receive the tool arguments directly. Choose fields appropriate for the activity feed. Labels are recorded once per tool result in an agent invocation.
