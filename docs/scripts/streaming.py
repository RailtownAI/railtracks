# --8<-- [start: astream_basic]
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
# --8<-- [end: astream_basic]


# --8<-- [start: astream_await]
async def main_await():
    # when you only care about the final result of the streamed run
    final = await rt.astream(Poet, user_input="Write a short poem about rain.")
# --8<-- [end: astream_await]


# --8<-- [start: astream_nested]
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
# --8<-- [end: astream_nested]


# --8<-- [start: astream_media]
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
            print(chunk.transcript, end="", flush=True)
        else:
            print(chunk, end="", flush=True)

    final = stream.result
    clip = final.attachments[0]  # the whole clip as one audio Attachment
# --8<-- [end: astream_media]
