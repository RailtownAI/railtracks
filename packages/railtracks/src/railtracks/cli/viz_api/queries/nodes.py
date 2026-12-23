"""Node-level queries within a session.

These feed the session detail drawer and the graph endpoint: the per-node
rows for the tree, the LLM and decision cost/token roll-up per node, and the input/output
payloads for the node details panel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._common import _LLM_CREATION_JOIN_CTE, _parse_json, _rows, _total_cost_sql

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


def list_session_node_rows(
    con: DuckDBPyConnection, session_id: str
) -> list[dict[str, Any]]:
    """One row per node in a session: identity, parent, timing, and status.

    NB: on the ``node.started`` / ``.invocation`` / ``.response`` / ``.destruction`` /
    ``.failure`` events, ``node_id`` is null. Those events resolve their ``parent`` via
    ``node_parent(scope)``, which returns the *current* node's id — so the
    node's own id sits under ``parent_node_id``, not ``node_id``.

    Tree parent and start time come from ``node.started``, which fires outside the
    node's middleware, so a node its own middleware stopped (a blocking
    ``@wrap_node`` guard, a declined ``pre_verifier``) has them too. A null parent
    marks a root. ``failed`` is the outcome ``node.destruction`` reports, so a node
    that recovered from a failed attempt did not fail. A node with no destruction
    (still running, or cancelled) failed if any ``node.failure`` was seen.

    ``attempt_count`` counts ``node.invocation`` events: a retrying middleware
    emits one each time it runs the node's body again.
    """
    sql = """
    WITH creation AS (
      SELECT node_id, name, node_type, timestamp AS created_at
      FROM node
      WHERE event_type = 'node.creation' AND scope_id = ?
    ),
    started AS (
      SELECT parent_node_id                     AS node_id,
             MAX(spatial_parent_node_id)        AS parent_node_id,
             MIN(timestamp)                     AS started_at
      FROM node
      WHERE event_type = 'node.started' AND scope_id = ?
      GROUP BY parent_node_id
    ),
    attempts AS (
      SELECT parent_node_id                     AS node_id,
             COUNT(*)                           AS attempt_count
      FROM node
      WHERE event_type = 'node.invocation' AND scope_id = ?
      GROUP BY parent_node_id
    ),
    destruction AS (
      SELECT parent_node_id                     AS node_id,
             MAX(duration_seconds)              AS duration_seconds,
             MAX(timestamp)                     AS ended_at,
             ARG_MAX(status, timestamp)         AS status
      FROM node
      WHERE event_type = 'node.destruction' AND scope_id = ?
      GROUP BY parent_node_id
    ),
    failure AS (
      SELECT DISTINCT parent_node_id AS node_id
      FROM node
      WHERE event_type = 'node.failure' AND scope_id = ?
    )
    SELECT c.node_id,
           c.name,
           c.node_type,
           st.parent_node_id,
           d.duration_seconds,
           EPOCH(c.created_at)              AS created_at,
           EPOCH(st.started_at)             AS started_at,
           EPOCH(d.ended_at)                AS ended_at,
           COALESCE(a.attempt_count, 0)     AS attempt_count,
           COALESCE(d.status = 'failure', f.node_id IS NOT NULL)
                                            AS failed
    FROM creation c
    LEFT JOIN started    st USING (node_id)
    LEFT JOIN attempts    a USING (node_id)
    LEFT JOIN destruction d USING (node_id)
    LEFT JOIN failure     f USING (node_id)
    ORDER BY created_at ASC
    """
    return _rows(
        con,
        sql,
        (session_id,) * 5,
        label=f"list_session_node_rows({session_id[:8]})",
    )


def list_llm_totals_by_node(
    con: DuckDBPyConnection, session_id: str, node_id: str | None = None
) -> list[dict[str, Any]]:
    """LLM and decision cost/token roll-up per node, plus the model info of the
    final response for that node. ``node_id`` limits it to that one node.

    Decision responses carry no ``llm.creation`` link, so their model name and
    provider come from the event itself.
    """
    node_filter = "" if node_id is None else "AND spatial_parent_node_id = ?"
    params = (session_id,) if node_id is None else (session_id, node_id)
    sql = f"""
    WITH resp AS (
      SELECT l.event_id,
             l.scope_id,
             l.spatial_parent_node_id AS node_id,
             l.timestamp,
             l.parent_llm_type_id,
             l.input_tokens,
             l.output_tokens,
             l.total_cost,
             l.reported_model_name,
             NULL AS provider
      FROM llm l
      WHERE l.event_type = 'llm.response' AND l.scope_id = ? {node_filter}
      UNION ALL
      SELECT d.event_id,
             d.scope_id,
             d.spatial_parent_node_id AS node_id,
             d.timestamp,
             NULL AS parent_llm_type_id,
             d.input_tokens,
             d.output_tokens,
             d.total_cost,
             COALESCE(d.reported_model_name, d.model_name) AS reported_model_name,
             d.provider
      FROM decision d
      WHERE d.event_type = 'decision.response' AND d.scope_id = ? {node_filter}
    ),
    agg AS (
      SELECT node_id,
             SUM(COALESCE(input_tokens, 0))   AS input_tokens,
             SUM(COALESCE(output_tokens, 0))  AS output_tokens,
             SUM(total_cost)                  AS known_cost,
             COUNT(*) FILTER (WHERE total_cost IS NULL)
                                              AS unpriced_calls
      FROM resp
      GROUP BY node_id
    ),
    {_LLM_CREATION_JOIN_CTE.lstrip()},
    last_resp AS (
      SELECT scope_id,
             node_id,
             parent_llm_type_id,
             reported_model_name,
             provider
      FROM resp
      QUALIFY ROW_NUMBER() OVER (
        PARTITION BY node_id ORDER BY timestamp DESC, event_id DESC
      ) = 1
    )
    SELECT a.node_id,
           a.input_tokens,
           a.output_tokens,
           {_total_cost_sql("a.known_cost", "a.unpriced_calls")}
                                                           AS total_cost,
           a.unpriced_calls,
           COALESCE(lr.reported_model_name, cr.model_name) AS model_name,
           COALESCE(lr.provider, CAST(cr.model_provider AS VARCHAR))
                                                           AS model_provider
    FROM agg a
    LEFT JOIN last_resp lr USING (node_id)
    LEFT JOIN creations cr
      ON cr.scope_id = lr.scope_id AND cr.llm_id = lr.parent_llm_type_id
    """
    return _rows(
        con,
        sql,
        (*params, *params),
        label=f"list_llm_totals_by_node({session_id[:8]})",
    )


def list_decision_node_ids(con: DuckDBPyConnection, session_id: str) -> set[str]:
    """Ids of the nodes in a session that made at least one decision request.

    Attributed like ``list_decision_calls``, so a flagged node always has a
    Decisions section and vice versa.
    """
    sql = """
    SELECT DISTINCT spatial_parent_node_id AS node_id
    FROM decision
    WHERE event_type = 'decision.invocation'
      AND scope_id = ?
      AND spatial_parent_node_id IS NOT NULL
    """
    rows = _rows(
        con,
        sql,
        (session_id,),
        label=f"list_decision_node_ids({session_id[:8]})",
    )
    return {row["node_id"] for row in rows}


def list_decision_calls(
    con: DuckDBPyConnection, session_id: str, node_id: str
) -> list[dict[str, Any]]:
    """Every decision request a node made, in invocation order, each paired
    with its response or failure by ``decision_id``.

    A request with neither is still in flight and reports ``"running"``.
    """
    sql = """
    WITH invocation AS (
      SELECT decision_id, model_name, questions, timestamp
      FROM decision
      WHERE event_type = 'decision.invocation'
        AND scope_id = ? AND spatial_parent_node_id = ?
    ),
    outcome AS (
      SELECT decision_id, event_type, reported_model_name, provider, answers,
             input_tokens, output_tokens, total_cost, latency,
             exception_name, exception_message
      FROM decision
      WHERE event_type IN ('decision.response', 'decision.failure')
        AND scope_id = ? AND spatial_parent_node_id = ?
    )
    SELECT i.decision_id,
           CASE o.event_type
             WHEN 'decision.response' THEN 'success'
             WHEN 'decision.failure' THEN 'failure'
             ELSE 'running'
           END                                        AS status,
           COALESCE(o.reported_model_name, i.model_name) AS model_name,
           o.provider,
           i.questions,
           o.answers,
           o.exception_name,
           o.exception_message,
           o.input_tokens,
           o.output_tokens,
           o.total_cost,
           o.latency                                  AS latency_seconds
    FROM invocation i
    LEFT JOIN outcome o USING (decision_id)
    ORDER BY i.timestamp, i.decision_id
    """
    rows = _rows(
        con,
        sql,
        (session_id, node_id, session_id, node_id),
        label=f"list_decision_calls({node_id[:8]})",
    )
    calls = []
    for row in rows:
        questions = _parse_json(row.pop("questions")) or {}
        name = row.pop("exception_name")
        message = row.pop("exception_message")
        calls.append(
            {
                **row,
                "questions": list(questions.values()),
                "answers": _parse_json(row["answers"]),
                "error": f"{name}: {message}" if row["status"] == "failure" else None,
            }
        )
    return calls


def get_node_error(
    con: DuckDBPyConnection, session_id: str, node_id: str
) -> dict[str, Any] | None:
    """The exception a failed node raised: the one its ``node.destruction``
    reports, else the one from its last failed attempt. None if it has neither.

    A node that recovered still returns its last failed attempt, so call this only
    for a node that ``list_session_node_rows`` reports as failed.
    """
    sql = """
    SELECT exception_name    AS name,
           exception_message AS message,
           traceback
    FROM node
    WHERE scope_id = ?
      AND parent_node_id = ?
      AND (event_type = 'node.failure'
           OR (event_type = 'node.destruction' AND status = 'failure'))
    ORDER BY (event_type = 'node.destruction') DESC, timestamp DESC, event_id DESC
    LIMIT 1
    """
    rows = _rows(
        con,
        sql,
        (session_id, node_id),
        label=f"get_node_error({node_id[:8]})",
    )
    return rows[0] if rows else None


def list_node_attempts(
    con: DuckDBPyConnection, session_id: str, node_id: str
) -> list[dict[str, Any]]:
    """Each run of a node's body, in order, with the outcome that ended it.

    An attempt is one ``node.invocation`` plus the ``node.response`` or
    ``node.failure`` that carries the same ``invocation_id``. A body that was
    cancelled, as by ``Timeout``, emits no outcome: its attempt is "cancelled"
    once a later attempt starts or the node ends, and "running" until then.
    Either way ``ended_at`` is None, since no event says when the body stopped.

    Attempts are ordered by start time. Attempts that start in the same clock
    tick put failures first and a success last, since a retry stops at its
    first success; failures in the same tick keep no particular order.
    """
    sql = """
    WITH ev AS (
      SELECT event_type,
             timestamp,
             event_id,
             invocation_id,
             exception_name,
             exception_message
      FROM node
      WHERE event_type IN ('node.invocation', 'node.response',
                           'node.failure', 'node.destruction')
        AND scope_id = ?
        AND parent_node_id = ?
    ),
    outcome AS (
      SELECT invocation_id,
             ANY_VALUE(event_type)                                 AS outcome,
             MAX(timestamp)                                        AS ended_at,
             ANY_VALUE(exception_name)                             AS name,
             ANY_VALUE(exception_message)                          AS message
      FROM ev
      WHERE event_type IN ('node.response', 'node.failure')
      GROUP BY invocation_id
    ),
    attempt AS (
      SELECT i.timestamp                                           AS started_at,
             o.ended_at,
             o.outcome,
             o.name,
             o.message,
             ROW_NUMBER() OVER (
               ORDER BY i.timestamp,
                        CASE o.outcome WHEN 'node.failure'  THEN 0
                                       WHEN 'node.response' THEN 2
                                       ELSE 1
                        END,
                        i.event_id
             )                                                     AS attempt,
             COUNT(*) OVER ()                                      AS attempts
      FROM ev i
      LEFT JOIN outcome o USING (invocation_id)
      WHERE i.event_type = 'node.invocation'
    )
    SELECT EPOCH(started_at)                                       AS started_at,
           EPOCH(ended_at)                                         AS ended_at,
           CASE
             WHEN outcome = 'node.response' THEN 'success'
             WHEN outcome = 'node.failure'  THEN 'failure'
             WHEN attempt < attempts
               OR EXISTS (SELECT 1 FROM ev
                          WHERE event_type = 'node.destruction')   THEN 'cancelled'
             ELSE 'running'
           END                                                     AS status,
           name,
           message
    FROM attempt
    ORDER BY attempt
    """
    return _rows(
        con,
        sql,
        (session_id, node_id),
        label=f"list_node_attempts({node_id[:8]})",
    )


def get_agent_io(
    con: DuckDBPyConnection, session_id: str, node_id: str
) -> dict[str, Any] | None:
    """For an Agent node, the ``message_input`` and ``output`` of its final LLM
    response; None if it never got one."""
    sql = """
    SELECT CAST(message_input AS VARCHAR)      AS message_input_json,
           CAST(output AS VARCHAR)             AS output_json
    FROM llm
    WHERE event_type = 'llm.response'
      AND scope_id = ?
      AND spatial_parent_node_id = ?
    ORDER BY timestamp DESC, event_id DESC
    LIMIT 1
    """
    rows = _rows(
        con,
        sql,
        (session_id, node_id),
        label=f"get_agent_io({node_id[:8]})",
    )
    if not rows:
        return None
    return {
        "message_input": _parse_json(rows[0]["message_input_json"]),
        "output": _parse_json(rows[0]["output_json"]),
    }


def get_tool_io(
    con: DuckDBPyConnection, session_id: str, node_id: str
) -> dict[str, Any] | None:
    """For a Tool node, return the args/kwargs it was called with and its
    ``response`` from the destruction event."""
    # ``node.invocation`` / ``.response`` / ``.destruction`` carry their owning
    # node id under ``parent_node_id`` (see ``list_session_node_rows``).
    sql = """
    WITH invocation AS (
      SELECT CAST(args AS VARCHAR)   AS args_json,
             CAST(kwargs AS VARCHAR) AS kwargs_json,
             timestamp
      FROM node
      WHERE event_type = 'node.invocation'
        AND scope_id = ?
        AND parent_node_id = ?
      ORDER BY timestamp ASC
      LIMIT 1
    ),
    result AS (
      SELECT CAST(response AS VARCHAR) AS response_json
      FROM node
      WHERE event_type IN ('node.destruction', 'node.response')
        AND scope_id = ?
        AND parent_node_id = ?
      ORDER BY timestamp DESC
      LIMIT 1
    )
    SELECT i.args_json,
           i.kwargs_json,
           r.response_json
    FROM invocation i
    LEFT JOIN result r ON TRUE
    """
    rows = _rows(
        con,
        sql,
        (session_id, node_id, session_id, node_id),
        label=f"get_tool_io({node_id[:8]})",
    )
    if not rows:
        return None
    row = rows[0]
    return {
        "args": _parse_json(row["args_json"]) or [],
        "kwargs": _parse_json(row["kwargs_json"]) or {},
        "response": _parse_json(row["response_json"]),
    }
