# --8<-- [start: tool_cost]
import railtracks as rt

# Railtracks cannot see what a tool spends on its own API calls, so track it
# next to the call that incurs it.
tool_spend = []


@rt.function_node
def search_web(query: str) -> list[str]:
    """Search the web for a query."""
    results = paid_search(query)
    tool_spend.append(0.005)  # the search API's price for one call
    return results


def paid_search(query: str) -> list[str]:
    """Stand-in for a paid search API."""
    return [f"result for {query}"]


flow = rt.Flow("Tool cost example", entry_point=search_web)
flow.invoke("railtracks")

print(f"Tracked LLM cost: see the visualizer")
print(f"Tool spend in this run: ${sum(tool_spend):.3f}")
# --8<-- [end: tool_cost]
