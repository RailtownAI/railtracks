# ToolStepLabeler

`ToolStepLabeler` records a short label for people to show alongside each completed tool call. Attach it with `model_middleware=`; it does not rewrite tool inputs, results, or the agent's returned history. Each label is written as a `tool.label` event with `tool_call_id`, `tool_name`, `label`, and the parent agent's node ID, so live observers and saved session records can join the label to the corresponding tool call by identifier. `EventQuery` exposes these records through the `tool` namespace.

Use deterministic templates or callables for common tools. They run before any model fallback, and receive read-only prepared arguments filtered to numbers, booleans, and common categorical values such as colors or on/off states. Free-form strings, paths, URLs, and secrets are omitted so they cannot be interpolated into a label. Pass `locale="fr"` and provide locale-keyed formatter mappings to localize templates; English is the default.

```python
from railtracks.prebuilt.middleware import ToolStepLabeler

labeler = ToolStepLabeler(
    model=cheap_model,
    formatters={
        "set_color": "Changed the chart colour to {color}",
        "take_screenshot": "Took a screenshot of the dashboard",
    },
)

Designer = rt.agent_node(
    "Designer",
    llm=agent_model,
    tool_nodes=[set_color, take_screenshot],
    model_middleware=[labeler],
)
```

For tools without a formatter, the optional label model receives bounded excerpts of the prepared arguments and result. The excerpts redact paths, URLs, email addresses, and common token patterns, and the prompt treats the remaining content as untrusted data. The label model runs through `rt.call`, so its work appears in the session record. Each tool-call identifier is labeled once per agent invocation. If a formatter or model fails or produces an unsafe label, the label is the tool's name and the agent continues.

Labels are annotations only; the model still receives the original tool result and the returned message history keeps it unchanged. Keep templates in the past tense for a consistent activity feed.
