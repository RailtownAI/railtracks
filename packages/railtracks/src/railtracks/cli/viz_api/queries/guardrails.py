"""Guardrail decisions per node, for the session tree's shield markers.

A guard middleware event carries its decision under ``decision`` and the node
it ran for under ``spatial_parent_node_id``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._common import _parse_json, _rows

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


def list_guardrails_by_node(
    con: DuckDBPyConnection, session_id: str
) -> dict[str, list[dict[str, Any]]]:
    """Map ``node_id -> list of decision dicts`` for the session.

    **The rail's name comes from the middleware, not from the decision.** A
    ``GuardrailDecision`` carries ``action`` / ``reason`` / ``messages`` /
    ``output_message`` / ``user_facing_message`` / ``meta`` and has never had a
    name field, so reading one off it returned ``None`` on all 104 decisions in a
    3,887-event store — every row. That then tripped a fallback which assigned the
    whole decision blob to ``meta``, and the UI rendered a rail titled "Guardrail"
    above a JSON dump of its own decision.

    The name is one join away: the guard event's ``parent_middleware_type_id``
    names the middleware, and ``middleware.creation`` declares it. That join is
    global and grouped by the type_id, for the reasons the middleware CTE
    documents: a shared guard gets a creation event in every session it runs in,
    so an ungrouped join fans each guard event out once per session.

    ``meta`` is now the decision's own ``meta`` and nothing else.
    """
    sql = """
    WITH guards AS (
      SELECT scope_id,
             event_type,
             CAST(spatial_parent_node_id AS VARCHAR)       AS node_id,
             CAST(parent_middleware_type_id AS VARCHAR)    AS type_id,
             CAST(decision AS VARCHAR)                     AS decision_json,
             timestamp
      FROM middleware
      WHERE scope_id = ?
        AND event_type IN (
          'middleware.guard.input.response',
          'middleware.guard.output.response'
        )
    ),
    rail_names AS (
      -- Grouped by the join key, and deliberately not scoped to this session:
      -- see the docstring.
      SELECT CAST(middleware_type_id AS VARCHAR) AS type_id,
             ANY_VALUE(middleware_name)          AS middleware_name
      FROM middleware
      WHERE event_type = 'middleware.creation'
        AND middleware_type_id IS NOT NULL
      GROUP BY middleware_type_id
    )
    SELECT g.node_id,
           g.event_type,
           g.decision_json,
           rn.middleware_name AS rail_name,
           g.timestamp
    FROM guards g
    LEFT JOIN rail_names rn USING (type_id)
    ORDER BY g.timestamp ASC
    """
    result: dict[str, list[dict[str, Any]]] = {}
    guard_rows = _rows(
        con,
        sql,
        (session_id,),
        label=f"list_guardrails_by_node({session_id[:8]})",
    )
    for row in guard_rows:
        node_id = row["node_id"]
        if not node_id:
            continue
        decision = _parse_json(row["decision_json"]) or {}
        if not isinstance(decision, dict):
            decision = {}
        phase = "input" if "input" in row["event_type"] else "output"
        meta = decision.get("meta")
        result.setdefault(node_id, []).append(
            {
                "rail_name": row["rail_name"],
                "phase": phase,
                "action": decision.get("action"),
                "reason": decision.get("reason"),
                "user_facing_message": decision.get("user_facing_message"),
                "meta": meta if isinstance(meta, dict) else None,
            }
        )
    return result
