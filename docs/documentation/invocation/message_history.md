# Message History

Each call is stateless: Railtracks does not automatically send an earlier conversation to the next call. An agent response includes the conversation in `response.message_history`, preserving any system messages supplied by the caller while excluding the target agent's configured system message. Railtracks prepends the configured system message on each call, so passing the returned history back does not accumulate duplicate system messages.

The examples below use this agent:

```python
--8<-- "docs/scripts/documentation/message_history.py:message_history_setup"
```

## Continue a conversation across calls

Copy the returned history, append the next user message, and pass it to the agent again:

```python
--8<-- "docs/scripts/documentation/message_history.py:direct_handoff"
```

`MessageHistory` behaves like a list. Copying the returned history before appending keeps the earlier response snapshot unchanged. Passing only `response.text` gives the next agent the previous answer without the messages that led to it.

## Share history between nodes in one run

When several nodes in the same flow need the conversation, store the latest history in [global context](../advanced/context.md). The context is available to every node in that run:

```python
--8<-- "docs/scripts/documentation/message_history.py:context_handoff"
```

This get → copy → append → put pattern assumes one turn at a time; concurrent turns must use separate context keys or synchronize access so one turn does not overwrite another turn's history.

Context ends with the run. If separate `flow.invoke(...)` or `flow.ainvoke(...)` calls should share a conversation, keep the latest `message_history` in your application or durable storage and pass it into the next run explicitly.

## Save and reload Chat Completions messages

Use `MessageHistory.from_openai()` to load an OpenAI Chat Completions `messages` array. Use `history.to_openai()` to get a fresh list of JSON-compatible dictionaries. An agent result's `to_openai()` exports its entire `message_history`, including the final reply.

```python
import json
import railtracks as rt

messages = [
    {"role": "user", "content": "What's the weather?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "weather", "arguments": "{}"},
        }],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
    {"role": "assistant", "content": "It's sunny."},
]
history = rt.llm.MessageHistory.from_openai(messages)
assert history[2].name == "weather"
saved = json.dumps(history.to_openai())
restored = rt.llm.MessageHistory.from_openai(json.loads(saved))
restored.append(rt.llm.UserMessage("And tomorrow?"))
```

Pass `restored` to the next agent call. Importing a transcript never runs its tools. Function arguments must encode a JSON object. A tool result gets its name from the matching call ID in the preceding assistant turn, or from an explicit `name` when loading a partial history. Malformed messages raise `ValueError` with the message index.

For a single model reply, `rt.llm.Response.from_openai(messages[1]).to_openai()` returns just the assistant dictionary. Token usage, latency, and the outer completion envelope are outside the message format. Structured Pydantic replies export as JSON text.

Supported roles are `system`, `user`, `assistant`, and `tool`. Text parts keep their order. User messages also support image URLs, inline images, WAV or MP3 input audio, and inline file data. Chat Completions stores function calls separately from text, so an imported assistant message puts text before calls. Legacy `function_call`, custom tools, and references to uploaded file IDs are unsupported.
