# viz_api

The HTTP API behind `railtracks viz --beta`, served under `/api/v2` and wired up in `../viz_server.py`. The visualizer UI is built in a separate repo and renders what this package serves. This package owns the contract: `models.py` is the source of truth, and the visualizer's types follow it, never the other way round.

`queries/` and `routes/` hold one module per area: `sessions`, `llm_traces`, `events`, `middleware`, plus `nodes` and `guardrails` on the query side. SQL shared between areas (`_in_clause`, `_window_predicates`, `_order_clause`, the `_SESSION_JOIN_CTE` / `_NODE_JOIN_CTE` / `_MIDDLEWARE_NAME_CTE` blocks) lives in `queries/_common.py`; a CTE only one area uses stays in that area's module.

## Requests from the visualizer

Requests for new data come in as issues on this repo. They say what a screen needs, not how to build it, so the endpoint, the query and the model are decided here, under the rules below. When a change alters a model, list the changed fields in the PR description, since the visualizer's types have to catch up with it.

## The logic goes on the server

The v2 migration moved derivation out of the browser. When adding a feature, the default is that the server computes it and the client renders it:

- **Filtering, sorting and aggregation are server-side, applied before paging.** Filtering the loaded page narrows only what happened to land on it; sorting it answers "the priciest of the 50 most recent", not "the priciest calls". Both are wrong in the same way.
- **Anything summarising a set takes the same filter params as the endpoint listing that set**, and shares the SQL `WHERE` clause with it. A summary computed over a different predicate than the table beneath it is a lie the moment a dropdown is touched.
- **Dropdown options come from the server too**, computed over the whole stream. Options derived from loaded rows can only ever offer what the active filter already matched, so a selection could never be widened.
- **Derive a value once.** Session status roll-up lives in SQL rather than Python because it has to be filterable and aggregatable; a second copy of that `CASE` would eventually disagree with the first.

## Three traps in the query layer

1. **Group every denormalizing join by its join key.** The stream can carry repeated `llm.creation`, `session.started` or `node.creation` events, and an ungrouped `LEFT JOIN` fans one row out into as many as it matched. This once had `/api/llm-traces` reporting 44 rows for a 30-call stream. `_LLM_TRACE_JOIN_CTES` and `_EVENT_JOIN_CTES` are grouped; keep any join you add that way.
2. **Register literal routes before parameterized ones.** FastAPI matches in registration order, so `/sessions/stats` declared after `/sessions/{session_id}` is swallowed as a session id and 404s.
3. **A name in this stream is almost never on the event that used it.** A middleware's name is recorded on `middleware.creation` alone; every invocation, response, failure and guard decision carries only `parent_middleware_type_id`. So anything user-facing keyed on a name needs the `_MIDDLEWARE_NAME_CTE` join, and a text `search` for one is not a substitute: it matches the creations and nothing else, which read as a working filter returning 81 rows for a middleware that ran 79 times. The same join is why the name resolves at all across sessions: it is global, not session-scoped, because a module-level middleware registers once per _process_, so later sessions carry invocations whose creation lives in another session's file (measured: 0 of 1,545 events fail to resolve globally).
