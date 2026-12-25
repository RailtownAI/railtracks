"""Runnable examples for the prebuilt middleware docs.

Snippet regions (--8<-- [start:name]) are pulled into the prebuilt middleware
pages by MkDocs. Type-checked in CI via scripts/docs_validation.sh.
"""

from __future__ import annotations

# --8<-- [start: tool_output_summarizer]
import railtracks as rt
from railtracks.prebuilt.middleware import ToolOutputSummarizer


@rt.function_node
def search_notes(query: str) -> str:
    """Search the example notes.

    Args:
        query: Text to find in the notes.

    Returns:
        Matching notes, including their identifiers.
    """
    notes = ["note-1: Railtracks agents can use model middleware."]
    return "\n".join(note for note in notes if query.casefold() in note.casefold())


researcher = rt.agent_node(
    "Researcher",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    tool_nodes=[search_notes],
    model_middleware=[
        ToolOutputSummarizer(
            summarizer=rt.llm.OpenAILLM("gpt-6-luna"),
            max_chars=4_000,
            summary_max_chars=1_000,
            input_max_chars=20_000,
        )
    ],
)


# --8<-- [end: tool_output_summarizer]

# --8<-- [start: retry]
import railtracks as rt
from railtracks.prebuilt.middleware import Retry

# On an agent, retry each model call rather than the whole node.
RetryAgent = rt.agent_node(
    name="retry-demo",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    model_middleware=[Retry(3)],
)
# --8<-- [end: retry]


# --8<-- [start: retry_configured]
from railtracks.llm.retries import ExponentialRetry

# Tune the number of attempts, the backoff schedule, and which errors to retry.
picky_retry = Retry(
    approach=ExponentialRetry(max_tries=5),
    retry_on=(TimeoutError, ConnectionError),
)
# --8<-- [end: retry_configured]


# --8<-- [start: timeout]
import railtracks as rt
from railtracks.prebuilt.middleware import Timeout

TimedAgent = rt.agent_node(
    name="timeout-demo",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    middleware=[Timeout(seconds=30)],
)
# --8<-- [end: timeout]

# --8<-- [start: max_calls]
import railtracks as rt
from railtracks.prebuilt.middleware import MaxCalls, MaxCallsExceededError


def some_api_call() -> str:
    return "API response"


# MaxCalls is slot-agnostic: use it as node middleware, model middleware, or both.
LimitedApiCall = rt.function_node(
    some_api_call,
    middleware=[MaxCalls(max_calls=3, custom_message="API call budget exhausted")],
)


@rt.function_node
async def use_the_budget() -> list[str]:
    """Four calls against a budget that covers three."""
    results = []
    for _ in range(4):
        try:
            results.append(await rt.call(LimitedApiCall))
        except MaxCallsExceededError as exc:
            results.append(str(exc))
    return results


print(rt.Flow("max-calls-demo", entry_point=use_the_budget).invoke())
# ['API response', 'API response', 'API response', 'API call budget exhausted']
# --8<-- [end: max_calls]


# --8<-- [start: lock]
import railtracks as rt
from railtracks.prebuilt.middleware import Lock

shared_lock = Lock()
LockedAgent = rt.agent_node(
    name="lock-demo",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    middleware=[shared_lock],
)
# --8<-- [end: lock]


# --8<-- [start: combining]
import railtracks as rt
from railtracks.prebuilt.middleware import Retry, Timeout


# Multiple prebuilt middleware can be combined in one middleware= list.
# Previously, mixing any two caused mypy to collapse _P to Never (issue #1538).
@rt.function_node(middleware=[Retry(3), Timeout(seconds=30)])
def fetch_data(url: str) -> str:
    return url  # placeholder


# --8<-- [end: combining]


# --8<-- [start: context_injection]
import railtracks as rt
from railtracks.prebuilt.middleware import ContextInjection

# ContextInjection is model-level only. It fills {placeholders} in the prompt
# from the active session context before each model call.
CtxAgent = rt.agent_node(
    name="context-injection-demo",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    system_message="You are helping {user_name}. Keep answers short.",
    model_middleware=[ContextInjection()],
)

flow = rt.Flow(
    "ContextInjectionFlow",
    entry_point=CtxAgent,
    context={"user_name": "Alex"},
)
# flow.invoke("Who are you helping?")  ->  the model sees "You are helping Alex."
# --8<-- [end: context_injection]


# --8<-- [start: conversation_memory]
import railtracks as rt
from railtracks.prebuilt.middleware import ConversationMemory

# ConversationMemory is node-level: it preserves and appends conversation
# history across repeated invocations automatically.
memory = ConversationMemory()
ChatAgent = rt.agent_node(
    name="chat-demo",
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    middleware=[memory],
)

flow = rt.Flow("ChatFlow", entry_point=ChatAgent)
# flow.invoke("What is your name?")
# flow.invoke("What did I just ask?")  -> Agent remembers Turn 1!
# --8<-- [end: conversation_memory]


# --8<-- [start: strip_old_media]
import railtracks as rt
from railtracks.llm import (
    AssistantMessage,
    Attachment,
    EchoLLM,
    MessageHistory,
    UserMessage,
)
from railtracks.prebuilt.middleware import StripOldMedia

support = rt.agent_node(
    name="Support",
    llm=EchoLLM(),
    model_middleware=[StripOldMedia(keep_last_turns=1)],
)
chart = Attachment.from_url("https://example.org/chart.png")
history = MessageHistory(
    [
        UserMessage(["Check this chart", chart]),
        AssistantMessage("Sales rose in May."),
        UserMessage("Which month?"),
    ]
)
support_flow = rt.Flow("SupportFlow", entry_point=support)
reply = support_flow.invoke(history)
assert "[image: chart.png, removed from context]" in reply.text
assert history[0].attachments == [chart]
# --8<-- [end: strip_old_media]
