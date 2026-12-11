# --8<-- [start: estimate]
import railtracks as rt


@rt.function_node
def get_weather(city: str) -> str:
    """Look up the current weather for a city.

    Args:
        city: The city to look up.
    """
    return f"Sunny in {city}"


llm = rt.llm.AnthropicLLM("claude-sonnet-5-5")
history = rt.llm.MessageHistory(
    [
        rt.llm.SystemMessage("You are a concise travel assistant."),
        rt.llm.UserMessage("Should I pack an umbrella for Vancouver?"),
    ]
)

estimate = llm.estimate_tokens(history, tools=[get_weather.node_type.tool_info()])
# --8<-- [end: estimate]
