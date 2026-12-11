# --8<-- [start: from_model]
import railtracks as rt

llm = rt.llm.AnthropicLLM("claude-sonnet-5-5")
history = rt.llm.MessageHistory(
    [
        rt.llm.SystemMessage("You are a concise assistant."),
        rt.llm.UserMessage("Summarize the plot of Hamlet in two sentences."),
    ]
)

tokens = llm.estimate_tokens(history)
# --8<-- [end: from_model]

# --8<-- [start: from_name]
import railtracks as rt

tokens = rt.llm.estimate_tokens("gpt-4.1", "How many tokens is this?")

tokens = rt.llm.estimate_tokens(
    "gemini/gemini-2.5-flash",
    [{"role": "user", "content": "How many tokens is this?"}],
)
# --8<-- [end: from_name]

# --8<-- [start: unknown_model]
import railtracks as rt

try:
    rt.llm.estimate_tokens("my-custom-deployment", "hello")
except rt.llm.ModelNotFoundError as e:
    print(e.reason)
    # Cannot estimate tokens for model 'my-custom-deployment': litellm does not recognise it.
# --8<-- [end: unknown_model]
