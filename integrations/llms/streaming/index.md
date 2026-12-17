# Streaming

## What is streaming?

Streaming makes an agent feel more responsive. Instead of waiting for the whole response, you receive the tokens as they are produced.

## Streaming an agent run with `rt.astream`

Streaming is requested at the call site rather than baked into the agent, so the same agent object works either way:

- `rt.call(agent, ...)` runs buffered, with no streaming overhead and no chunks.
- `rt.astream(agent, ...)` streams the agent's LLM response chunk by chunk as it runs.

`rt.astream` targets **[agent nodes](https://docs.railtracks.org/documentation/agent_design/overview/#agent-node) only**. Passing a [`function_node`](https://docs.railtracks.org/documentation/agent_design/tools/function_tools/#what-a-function-node-is) (or any non-agent node) raises an error; run those with `rt.call` and reach for `rt.astream` on the agent inside them.

`rt.astream` returns a `Stream`, an async iterator that yields the `str` chunks (plus a `MediaChunk` for each piece of audio or image output, see [Streaming audio and images](#streaming-audio-and-images)). The final result is kept separate and read from `.result` once the stream is exhausted, so a chunk is never confused with the final value:

```python
import railtracks as rt

Poet = rt.agent_node(
    name="Poet",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    system_message="You are a concise poet.",
)


async def main():
    stream = rt.astream(Poet, user_input="Write a short poem about rain.")

    async for chunk in stream:
        print(chunk, end="", flush=True)  # str token chunks

    final = stream.result  # the complete StringResponse
```

A `Stream` is also awaitable. Awaiting it consumes the stream to completion and returns the final result:

```python
async def main_await():
    # when you only care about the final result of the streamed run
    final = await rt.astream(Poet, user_input="Write a short poem about rain.")
```

The final result is authoritative

`stream.result` can differ from the concatenation of the streamed chunks. For example, an output guardrail may correct the buffered response after the raw tokens were already streamed. Treat the chunks as live progress and `.result` as the answer.

A few details worth knowing:

- **Frame-local.** Only the agent you invoke streams its LLM response. Nested `rt.call` children, such as agents used as tools, run buffered.
- **Errors.** If the node fails mid-stream, the exception is raised out of the `async for` loop (or the `await`), just as it is with `rt.call`.
- **Early exit.** Breaking out of the loop does not cancel the run; it finishes in the background. Await the stream afterwards to collect the final result.
- **Timeouts.** The session `timeout` applies to the whole streamed run as a wall-clock limit.
- **Tool calling.** Token streaming works with tool calling on every provider whose model supports both, including OpenAI, Anthropic, and Gemini. The tool calls themselves are not yielded as chunks; they arrive whole on the final result. Any text the model speaks alongside them still streams, as do the turns around them. If a model cannot stream tool calls, that call falls back to a buffered model call (with a logged warning) and the final result is unaffected.

### Streaming audio and images

A model asked for audio or image output streams it as `rt.llm.MediaChunk`s, between the text chunks. A model that returns only text never yields one, so existing code needs no change unless it switches to a media model and treats every chunk as a string. Each chunk has:

| Field       | Holds                                                                                                                                                |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data`      | The bytes this chunk adds. Audio arrives as many chunks to play in order; an image arrives whole, in one chunk.                                      |
| `mime_type` | The MIME type, from the requested audio format or the bytes themselves. OpenAI streams audio as `"audio/pcm"`: headerless 16-bit mono PCM at 24 kHz. |
| `modality`  | What the chunk holds, from its MIME type, as for an `Attachment`: `"audio"`, `"image"`, `"video"`, `"document"` or `"file"`.                         |

An audio reply's transcript is its text, so it streams as ordinary `str` chunks alongside the audio.

```python
Narrator = rt.agent_node(
    name="Narrator",
    llm=rt.llm.OpenAILLM(
        "gpt-audio-1.5",
        modalities=["text", "audio"],
        audio={"voice": "alloy", "format": "pcm16"},  # the only format OpenAI streams
    ),
    system_message="You read text aloud.",
)


async def main_media():
    stream = rt.astream(Narrator, user_input="Read a short poem about rain aloud.")
    audio = bytearray()
    async for chunk in stream:
        if isinstance(chunk, rt.llm.MediaChunk):
            audio += chunk.data  # 24 kHz 16-bit mono PCM, ready for a player
        else:
            print(chunk, end="", flush=True)  # the transcript, as the audio plays

    final = stream.result
    clip = final.attachments[0]  # the whole clip as one audio/wav Attachment
```

OpenAI streams audio in the `pcm16` format only, and rejects a streamed request that asks for another. The final result holds the same media as a buffered call: each image, and the whole clip as one audio [`Attachment`](https://docs.railtracks.org/documentation/agent_design/llms/modalities/#the-attachment-object). A requested `pcm16` clip is wrapped as `audio/wav` (24 kHz mono 16-bit), so players and models can read it, while its chunks stay raw PCM. Audio that already starts with a header, such as the WAV some Gemini models send for `pcm16`, keeps it and is labelled by it. The final text is exactly what streamed as `str` chunks. An agent with an `output_schema` streams no media, since its result is your pydantic model. When the conversation continues, railtracks sends an assistant turn back as its text only. OpenAI and Anthropic do not accept the model's audio or images there, and Gemini needs a signature on each image that railtracks does not keep yet.

### Streaming inside a `@function_node`

Because `rt.astream` targets an agent, the natural pattern is to stream the agent from inside a `@function_node` and drive that outer node with `rt.call`. The chunks are delivered straight to your handl.

```python
# rt.astream targets an agent node; use it inside a @function_node and drive the
# outer node with rt.call. Each stream is independent, so concurrent streams simply
# have their own handles.
@rt.function_node
async def head(prompt: str) -> str:
    stream = rt.astream(Poet, user_input=prompt)
    async for chunk in stream:
        print(chunk, end="", flush=True)
    return stream.result.text


async def main_nested():
    # the function node is buffered (rt.call); only the agent inside it streams
    text = await rt.call(head, "Write a short poem about rain.")
```
