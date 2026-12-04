# Tool and API Cost

Railtracks records cost for the model calls it makes itself. Anything a tool
spends on its own is not recorded, so a session's cost is the model-call cost,
not necessarily the whole bill.

## What is counted

- LLM calls made through an `rt` model, including calls made by agents and
  nodes. The provider reports tokens and cost, and the current visualizer
  rolls those rows into node, session, and LLM-trace totals.
- Decision models (`rt.decision_node`), through their own response events.

## What is not counted

- A function node calling a paid HTTP API, such as a search, scraping, image,
  speech, or map service.
- A tool calling a provider SDK directly instead of going through an `rt` model.
- Retrieval embedding calls. Their cost is available to the caller, but is not
  added to the session total (see [#1671](https://github.com/RailtownAI/railtracks/issues/1671)).

The visualizer has no field for these costs yet, so a session can look complete
while it is missing the tool part of the bill.

## Current workaround

Track spend in the run's context inside the tool, and read the total from the
connection after the run:

```python title="Track tool spend yourself"
--8<-- "docs/scripts/documentation/tool_cost.py:tool_cost"
```

`rt.context` is scoped to one invocation, so concurrent runs do not share the
number and a second run starts from zero. See
[Context](../../documentation/advanced/context.md) for the rest of the API.

The visualizer still does not include this number in its node or session totals,
so do not treat the visualizer total as the full cost of a run that calls paid
tools.

## Reporting API

A public reporting API (for example `rt.report_cost(0.005, source="search_api")`)
is requested in [#1860](https://github.com/RailtownAI/railtracks/issues/1860).
It needs a cost event and visualizer columns before it can feed the same totals
as LLM cost, so it is not available yet. When it lands, it should also respect
the null handling in [#1584](https://github.com/RailtownAI/railtracks/issues/1584)
and be visible to the cost-limiting middleware in
[#1409](https://github.com/RailtownAI/railtracks/issues/1409).
