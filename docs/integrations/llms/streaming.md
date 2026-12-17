# Streaming

## What is streaming?

Streaming makes an agent feel more responsive. Instead of waiting for the whole response, you receive the tokens as they are produced.

## Streaming an agent run with `rt.astream`

Streaming is requested at the call site rather than baked into the agent, so the same agent object works either way:

- `rt.call(agent, ...)` runs buffered, with no streaming overhead and no chunks.
- `rt.astream(agent, ...)` streams the agent's LLM response chunk by chunk as it runs.

`rt.astream` targets **[agent nodes](../../documentation/agent_design/overview.md#agent-node) only**. Passing a [`function_node`](../../documentation/agent_design/tools/function_tools.md#what-a-function-node-is) (or any non-agent node) raises an error; run those with `rt.call` and reach for `rt.astream` on the agent inside them.

`rt.astream` returns a `Stream`, an async iterator that yields the `str` chunks (plus a `MediaChunk` for each piece of audio or image output, see [Streaming audio and images](#streaming-audio-and-images)). The final result is kept separate and read from `.result` once the stream is exhausted, so a chunk is never confused with the final value:

```python
--8<-- "docs/scripts/streaming.py:astream_basic"
```

A `Stream` is also awaitable. Awaiting it consumes the stream to completion and returns the final result:

```python
--8<-- "docs/scripts/streaming.py:astream_await"
```

!!! Note "The final result is authoritative"
    `stream.result` can differ from the concatenation of the streamed chunks. For example, an output guardrail may correct the buffered response after the raw tokens were already streamed. Treat the chunks as live progress and `.result` as the answer.

A few details worth knowing:

- **Frame-local.** Only the agent you invoke streams its LLM response. Nested `rt.call` children, such as agents used as tools, run buffered.
- **Errors.** If the node fails mid-stream, the exception is raised out of the `async for` loop (or the `await`), just as it is with `rt.call`.
- **Early exit.** Breaking out of the loop leaves the stream running within its attempt. Await the stream afterwards to collect the final result. A stream started inside another node belongs to that node's run, so it is stopped when that run ends.
- **Cancellation.** Cancelling the reader while it waits for a chunk or result stops the streamed invocation and waits for bounded cleanup. Railtracks records in-flight work whose exit it cannot confirm as abandoned. Cancellation during code in the loop body reaches the stream only if that code is awaiting the stream.
- **Timeouts.** The session `timeout` applies to the whole streamed run as a wall-clock limit.
- **Tool calling.** Token streaming works with tool calling on every provider whose model supports both, including OpenAI, Anthropic, and Gemini. The tool calls themselves are not yielded as chunks; they arrive whole on the final result. Any text the model speaks alongside them still streams, as do the turns around them. If a model cannot stream tool calls, that call falls back to a buffered model call (with a logged warning) and the final result is unaffected.

### Streaming audio and images

A model asked for audio or image output streams it as `rt.llm.MediaChunk`s, between the text chunks. A model that returns only text never yields one, so existing code needs no change unless it switches to a media model and treats every chunk as a string. Each chunk has:

| Field | Holds |
|---|---|
| `data` | The bytes this chunk adds. Audio arrives as many chunks to play in order; an image arrives whole, in one chunk. |
| `mime_type` | The MIME type, from the requested audio format or the bytes themselves. OpenAI streams audio as `"audio/pcm"`: headerless 16-bit mono PCM at 24 kHz. |
| `modality` | What the chunk holds, from its MIME type, as for an `Attachment`: `"audio"`, `"image"`, `"video"`, `"document"` or `"file"`. |

An audio reply's transcript is its text, so it streams as ordinary `str` chunks alongside the audio.

```python
--8<-- "docs/scripts/streaming.py:astream_media"
```

OpenAI streams audio in the `pcm16` format only, and rejects a streamed request that asks for another. The final result holds the same media as a buffered call: each image, and the whole clip as one audio [`Attachment`](../../documentation/agent_design/llms/modalities.md#the-attachment-object). A requested `pcm16` clip is wrapped as `audio/wav` (24 kHz mono 16-bit), so players and models can read it, while its chunks stay raw PCM. Audio that already starts with a header, such as the WAV some Gemini models send for `pcm16`, keeps it and is labelled by it. The final text is exactly what streamed as `str` chunks. An agent with an `output_schema` streams no media, since its result is your pydantic model. When the conversation continues, railtracks sends an assistant turn back as its text only. OpenAI and Anthropic do not accept the model's audio or images there, and Gemini needs a signature on each image that railtracks does not keep yet.

### Streaming inside a `@function_node`

Because `rt.astream` targets an agent, the natural pattern is to stream the agent from inside a `@function_node` and drive that outer node with `rt.call`. The chunks are delivered straight to your handl.

```python
--8<-- "docs/scripts/streaming.py:astream_nested"
```
