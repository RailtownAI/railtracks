# --8<-- [start: tool_cost]
import railtracks as rt


def paid_search(query: str) -> list[str]:
    """Stand-in for a paid search API."""
    return [f"result for {query}"]


@rt.function_node
def search_web(query: str) -> list[str]:
    """Search the web for a query."""
    results = paid_search(query)
    # Railtracks cannot see what a tool spends on its own API calls, so the
    # running total lives in the run's context instead of a module-level list.
    rt.context.put("tool_cost", rt.context.get("tool_cost", default=0.0) + 0.005)
    return results


flow = rt.Flow("Tool cost example", entry_point=search_web)
conn = flow.connect()
conn.invoke("railtracks")

print(f"Tool spend in this run: ${conn.context.get('tool_cost', default=0.0):.3f}")
# --8<-- [end: tool_cost]
