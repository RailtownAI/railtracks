# viz_api

The HTTP API behind `railtracks viz --beta`, served under `/api/v2` and wired up in `../viz_server.py`. The visualizer UI is built in a separate repo and renders what this package serves. This package owns the contract: `models.py` is the source of truth, and the visualizer's types follow it, never the other way round.

`queries/` and `routes/` hold one module per area. SQL that several areas share lives in `queries/_common.py`; a CTE only one area uses stays in that area's module.

## Requests from the visualizer

Requests for new data come in as issues on this repo. They say what a screen needs, not how to build it, so the endpoint, the query and the model are decided here, under the rules below. When a change alters a model, list the changed fields in the PR description, since the visualizer's types have to catch up with it.

## The logic goes on the server

The server computes, the client renders:

- **Filter, sort and aggregate on the server, before paging.** Filtering or sorting the loaded page only covers the rows that happened to land on it.
- **A summary of a set takes the same filter params as the endpoint that lists that set**, and shares its SQL `WHERE` clause, so the two can't disagree.
- **Dropdown options come from the server**, computed over the whole stream. Options taken from loaded rows only offer what the current filter already matched.
- **Derive a value once.** Session status is rolled up in SQL so it can be filtered and aggregated; don't add a second copy of that logic in Python.

## Three traps in the query layer

1. **Group every denormalizing join by its join key.** The stream can repeat `llm.creation`, `session.started` or `node.creation` events, and an ungrouped `LEFT JOIN` turns one row into as many as it matched.
2. **Register literal routes before parameterized ones.** FastAPI matches in registration order, so `/sessions/stats` declared after `/sessions/{session_id}` is read as a session id and 404s.
3. **A middleware's name is only on `middleware.creation`.** Its other events carry only `parent_middleware_type_id`, so anything keyed on a name needs the `_MIDDLEWARE_NAME_CTE` join, and a text `search` doesn't work as a stand-in. The join is global, not per session, because a module-level middleware registers once per process.
