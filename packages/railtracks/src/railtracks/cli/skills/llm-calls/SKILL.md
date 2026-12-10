---
name: llm-calls
description: Move a direct LLM SDK call (an OpenAI client, responses.parse, litellm) into railtracks, or add one model call to an existing service, keeping its model settings, structured output, error handling and tests correct. Use when replacing AsyncOpenAI/OpenAI calls with rt.agent_node, adding structured output with output_schema, passing timeout, retry or store settings to a railtracks model, catching railtracks model errors, or unit-testing an agent without calling a provider.
argument-hint: "[describe the LLM call to convert]"
---

# Move an LLM Call into Railtracks

Use this when a service makes one model call directly through a provider SDK and you want it to run as a railtracks agent. For designing agents, tools and multi-step flows in general, use the `agent-builder` skill.

## 1. The converted call

This replaces `AsyncOpenAI(timeout=30, max_retries=0).responses.parse(model=..., text_format=TicketSummary, store=False)`:

```python
import logging
from typing import Literal

import railtracks as rt
from openai import OpenAIError
from pydantic import BaseModel
from railtracks.context.central import is_context_active
from railtracks.exceptions import GlobalTimeOutError, NodeInvocationError
from railtracks.llm import ProviderError

logger = logging.getLogger(__name__)

INSTRUCTIONS = "Summarize the support ticket as a title, a severity and tags."


class TicketSummary(BaseModel):
    title: str
    severity: Literal["low", "medium", "high"]
    tags: list[str]


class SummaryUnavailable(Exception):
    """The model call failed or returned something unusable."""


def ticket_summarizer(api_key: str):
    return rt.agent_node(
        "Ticket summarizer",
        output_schema=TicketSummary,
        llm=rt.llm.OpenAILLM("gpt-6-luna", api_key=api_key, timeout=30, max_retries=0, store=False),
        system_message=INSTRUCTIONS,
    )


async def summarize_ticket(text: str, api_key: str) -> TicketSummary | None:
    if not text.strip():
        return None
    agent = ticket_summarizer(api_key)
    try:
        if is_context_active():
            response = await rt.call(agent, text)
        else:
            response = await rt.Flow("ticket-summary", entry_point=agent).ainvoke(text)
        summary = response.structured
    except (GlobalTimeOutError, NodeInvocationError, OpenAIError, OSError, ProviderError, ValueError) as exc:
        logger.warning("ticket summary failed: %r", type(exc))
        raise SummaryUnavailable from exc
    if not isinstance(summary, TicketSummary):
        raise SummaryUnavailable
    return summary
```

- `output_schema` gives `response.structured` as a `TicketSummary`. It cannot be combined with `tool_nodes`; railtracks raises `NodeCreationError`.
- `system_message` takes a plain string. Load longer prompts from a file instead of keeping them in Python.
- Give the agent a readable name; it is how the call appears in runs and the visualizer.

## 2. Run in the caller's session or in its own Flow

A service is often called both on its own and from inside another flow. Starting a second `Flow` inside an active one splits the run in two, so check first, as in `summarize_ticket` above:

- `is_context_active()` is true inside a running flow. Import it from `railtracks.context.central`; the top-level package doesn't export it.
- Inside one, `await rt.call(agent, text)` adds the call to that run.
- Outside one, `await rt.Flow(name, entry_point=agent).ainvoke(text)` starts a run. It returns the agent's response, the same as `rt.call`.

## 3. Carry the model settings over

`rt.llm.OpenAILLM(model, **kwargs)` passes keyword arguments it doesn't define straight to `litellm.completion`, so the old client settings keep working:

| Old OpenAI client setting | Railtracks |
| --- | --- |
| `AsyncOpenAI(api_key=key)` | `OpenAILLM(..., api_key=key)` |
| `AsyncOpenAI(timeout=30)` | `OpenAILLM(..., timeout=30)` |
| `max_retries=0` | `OpenAILLM(..., max_retries=0)`, and leave `retry_approach` unset (one attempt) |
| `store=False` | `OpenAILLM(..., store=False)` |

- litellm calls OpenAI through Chat Completions, not the Responses API; structured output is sent as `response_format`. Check the model behaves the same before converting a call that depends on Responses-only features.
- The model name reaches litellm with its provider prefix: `"gpt-6-luna"` is sent as `"openai/gpt-6-luna"`.
- Build the agent per call when a setting such as the API key varies per request, and close over it. Don't pass secrets as node arguments: node inputs are recorded in the run.

## 4. Errors

Model failures don't share one base class. To turn any failed call into your own error, catch the tuple used in section 1:

- `NodeInvocationError` covers `LLMError` and its subclasses (timeout, rate limit, authentication). Output that is not valid JSON for the schema also arrives as an `LLMError`, with the `json.JSONDecodeError` as its cause.
- `ProviderError` comes from `railtracks.llm`, not `railtracks.exceptions`.
- `GlobalTimeOutError` is raised when the flow's own timeout runs out.
- `OpenAIError`, `OSError` and `ValueError` cover provider and parsing errors that reach you unwrapped.

Log the exception type, not its message: messages can include the prompt or the model's output. Check the result type (`isinstance(summary, TicketSummary)`) before using it.

## 5. Tests without a provider

Patch `litellm.completion` and return a real `litellm.ModelResponse`. The whole railtracks path runs, including the agent node, schema parsing and the flow.

```python
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import litellm


def model_response(content: str) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-6-luna",
        choices=[{"message": {"role": "assistant", "content": content}}],
        usage={"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    )


class SummarizeTicketTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.completion = self.enterContext(patch("litellm.completion"))

    async def test_returns_summary_with_old_settings(self):
        self.completion.return_value = model_response(
            json.dumps({"title": "Login fails", "severity": "high", "tags": ["auth"]})
        )
        summary = await summarize_ticket("Users can't log in", api_key="test")
        self.assertEqual(summary.severity, "high")
        kwargs = self.completion.call_args.kwargs
        self.assertEqual(kwargs["model"], "openai/gpt-6-luna")
        self.assertEqual((kwargs["timeout"], kwargs["max_retries"], kwargs["store"]), (30, 0, False))
        self.assertEqual(kwargs["messages"][-1]["content"], "Users can't log in")

    async def test_provider_error_is_unavailable_without_retry(self):
        self.completion.side_effect = litellm.exceptions.APIConnectionError(
            message="down", llm_provider="openai", model="gpt-6-luna"
        )
        with self.assertRaises(SummaryUnavailable):
            await summarize_ticket("Users can't log in", api_key="test")
        self.completion.assert_called_once()
```

Also cover:
- **Empty input:** if the service skips the model, assert `self.completion.assert_not_called()`.
- **Bad output:** `model_response("not json")` raises your error.
- **Arguments:** `call_args.kwargs` also holds `api_key` and `response_format`; `messages` has the system prompt first and the input last.

`rt.llm.EchoLLM` works offline for plain chat, but it raises `NotImplementedError` for structured output, so patch litellm for `output_schema` agents. Set `RAILTRACKS_DISABLE_EVENTS=True` in the test environment to stop runs being written to `.railtracks/`.

## 6. Checklist

- [ ] One agent node per model call, with a readable name
- [ ] Old timeout, retry, storage and model settings carried over and asserted in a test
- [ ] Failures mapped to the service's own error; logs hold the error type, not prompts or output
- [ ] Runs inside the caller's session when there is one, otherwise in its own `Flow`
- [ ] Tests patch `litellm.completion`; no network calls in unit tests
