"""The four decision providers: litellm model prefix, pricing and the provider name."""

import importlib.util
import inspect
import json

import httpx
import litellm
import pytest
import railtracks as rt
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from railtracks.decisions import (
    DecisionModel,
    DecisionProviderError,
    DecisionSchema,
    GeminiDecisions,
    OpenAIDecisions,
    OpenRouterDecisions,
    TypeSafeDecisions,
)

from .conftest import IS_URGENT, Triage, respond

PROVIDERS = [TypeSafeDecisions, OpenRouterDecisions, OpenAIDecisions, GeminiDecisions]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_providers_subclass_decision_model(provider):
    assert provider.__bases__ == (DecisionModel,)


def test_decision_model_is_the_one_concrete_base():
    assert not inspect.isabstract(DecisionModel)
    assert importlib.util.find_spec("railtracks.decisions.transport._litellm") is None
    assert importlib.util.find_spec("railtracks.decisions.pricing") is None
    for leftover in (
        "api_base",
        "_send",
        "describe_questions",
        "_key_notes",
        "_pricing_keys",
        "pricing_prefixes",
        "bills_output_tokens",
    ):
        assert not hasattr(DecisionModel, leftover)


def test_exports():
    assert rt.decisions.TypeSafeDecisions is TypeSafeDecisions
    assert rt.decisions.OpenRouterDecisions is OpenRouterDecisions
    assert rt.decisions.OpenAIDecisions is OpenAIDecisions
    assert rt.decisions.GeminiDecisions is GeminiDecisions
    for removed in (
        "TypeSafeSchema",
        "OpenAISchema",
        "NoulAnswer",
        "Noul",
        "TypeSafeAI",
        "OpenRouterAI",
        "TypeSafeCompatibleAI",
        "UpstageAI",
        "LayaAI",
        "LiteLLMProxyAI",
    ):
        assert not hasattr(rt.decisions, removed)


@pytest.mark.parametrize(
    "provider, model_name, litellm_model",
    [
        (TypeSafeDecisions, "jev-latest", "typesafe/jev-latest"),
        (OpenRouterDecisions, "typesafe/jev-1.13", "openrouter/typesafe/jev-1.13"),
        (OpenAIDecisions, "gpt-6-luna", "openai/gpt-6-luna"),
        (GeminiDecisions, "gemini-decision-1", "gemini/gemini-decision-1"),
    ],
)
async def test_litellm_model_carries_the_provider_prefix(
    make_model, provider, model_name, litellm_model
):
    model, fake = make_model(cls=provider, model_name=model_name)
    resp = await model.aask("Help!", Triage)
    assert fake.last["model"] == litellm_model
    assert resp.requested_model_name == model_name
    assert resp.provider == provider.provider_name


# ================= TypeSafe =================


class TestTypeSafeDecisions:
    def test_defaults(self):
        model = TypeSafeDecisions("jev-latest")
        assert model.provider_name == "typesafe"


# ================= OpenRouter =================


class TestOpenRouterDecisions:
    def test_defaults(self):
        assert OpenRouterDecisions("typesafe/jev-1.13").provider_name == "openrouter"

    async def test_cost_is_litellms_response_cost(self, make_model):
        model, _ = make_model(
            respond(cost=0.002), cls=OpenRouterDecisions, model_name="typesafe/jev-1.13"
        )
        resp = await model.aask("Help!", Triage)
        assert resp.cost == 0.002


# ================= OpenAI =================


class TestOpenAIDecisions:
    def test_defaults(self):
        assert OpenAIDecisions("gpt-6-luna").provider_name == "openai"

    @pytest.fixture
    def chat_priced_luna(self, monkeypatch):
        # litellm lists gpt-6-luna at chat prices; Decisions bills no output tokens
        monkeypatch.setitem(
            litellm.model_cost,
            "gpt-6-luna",
            {"input_cost_per_token": 1e-07, "output_cost_per_token": 5e-07},
        )

    async def test_cost_is_input_tokens_only(self, make_model, chat_priced_luna):
        model, _ = make_model(
            respond(cost=None), cls=OpenAIDecisions, model_name="gpt-6-luna"
        )
        resp = await model.aask("x", Triage)
        assert resp.cost == pytest.approx(296 * 1e-07)

    async def test_litellm_cost_billing_output_tokens_ignored(
        self, make_model, chat_priced_luna
    ):
        # litellm prices output at the chat rate; the Decisions API never bills it
        model, _ = make_model(
            respond(cost=296 * 1e-07 + 20 * 5e-07),
            cls=OpenAIDecisions,
            model_name="gpt-6-luna",
        )
        resp = await model.aask("x", Triage)
        assert resp.cost == pytest.approx(296 * 1e-07)

    async def test_unlisted_model_has_no_cost(self, make_model, monkeypatch):
        monkeypatch.delitem(litellm.model_cost, "gpt-unlisted", raising=False)
        model, _ = make_model(cls=OpenAIDecisions, model_name="gpt-unlisted")
        resp = await model.aask("x", Triage)
        assert resp.cost is None

    def test_no_input_tokens_means_no_cost(self, chat_priced_luna):
        # litellm's response type requires usage, so ask the cost hook directly
        assert OpenAIDecisions("gpt-6-luna")._cost(respond(), None) is None

    async def test_pricing_never_raises(self, make_model, monkeypatch):
        def boom(**kwargs):
            raise ValueError("bad catalog entry")

        monkeypatch.setattr(litellm, "cost_per_token", boom)
        model, _ = make_model(cls=OpenAIDecisions, model_name="gpt-6-luna")
        resp = await model.aask("x", Triage)
        assert resp.cost is None

    async def test_json_array_sent_as_json_text(self, make_model):
        state = [{"role": "user", "content": "Is this urgent?"}]
        model, fake = make_model(cls=OpenAIDecisions, model_name="gpt-6-luna")
        await model.aask(state, Triage)
        assert fake.last["input"] == json.dumps(state)


# ================= Gemini =================


class TestGeminiDecisions:
    """The real ``litellm.adecisions`` with only the HTTP post faked, so a change in
    litellm's Gemini request, pricing or key check fails here."""

    _PAYLOAD = {
        "answers": {"is_urgent": {"type": "noul", "noul": 0.9}},
        "usage": {"total_input_tokens": 100, "total_output_tokens": 5},
    }

    @pytest.fixture
    def posted(self, monkeypatch) -> list[str]:
        urls: list[str] = []

        async def post(handler, url, **kwargs):
            urls.append(url)
            return httpx.Response(
                200, json=self._PAYLOAD, request=httpx.Request("POST", url)
            )

        monkeypatch.setattr(AsyncHTTPHandler, "post", post)
        return urls

    def test_defaults(self):
        assert GeminiDecisions("gemini-decision-1").provider_name == "gemini"

    async def test_calls_googles_decisions_endpoint(self, posted):
        model = GeminiDecisions("gemini-decision-1", api_key="test-key")
        resp = await model.aask("Help!", DecisionSchema(predicate=[IS_URGENT]))
        assert posted == ["https://generativelanguage.googleapis.com/v1beta/decisions"]
        assert resp.structured[IS_URGENT].probability == pytest.approx(0.9)
        assert resp.model_name == "gemini/gemini-decision-1"
        assert resp.input_tokens == 100

    async def test_cost_is_input_tokens_only(self, posted):
        # litellm lists gemini-decision-1 at 1e-07 per input token and no output price
        model = GeminiDecisions("gemini-decision-1", api_key="test-key")
        resp = await model.aask("Help!", DecisionSchema(predicate=[IS_URGENT]))
        assert resp.cost == pytest.approx(100 * 1e-07)

    async def test_cost_is_litellms_response_cost(self, make_model):
        model, _ = make_model(
            respond(cost=0.002), cls=GeminiDecisions, model_name="gemini-decision-1"
        )
        resp = await model.aask("Help!", Triage)
        assert resp.cost == 0.002

    async def test_api_base_without_api_key_is_refused_before_sending(self, posted):
        # litellm will not send the shared Google key to a custom host
        model = GeminiDecisions("gemini-decision-1", api_base="https://proxy.example")
        with pytest.raises(DecisionProviderError, match="explicit api_key"):
            await model.aask("Help!", DecisionSchema(predicate=[IS_URGENT]))
        assert posted == []

    @pytest.mark.parametrize("key_env", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"api_key": ""}, {"api_base": ""}],
        ids=["no_args", "empty_api_key", "empty_api_base"],
    )
    async def test_env_api_base_without_api_key_is_refused_before_sending(
        self, posted, monkeypatch, key_env, kwargs
    ):
        # litellm checks only the api_base= argument, so it would send the env key;
        # it treats "" as unset, so empty strings must be refused too
        monkeypatch.setenv("GEMINI_API_BASE", "https://proxy.example")
        monkeypatch.setenv(key_env, "env-key")
        model = GeminiDecisions("gemini-decision-1", **kwargs)
        with pytest.raises(DecisionProviderError, match="GEMINI_API_BASE"):
            await model.aask("Help!", DecisionSchema(predicate=[IS_URGENT]))
        assert posted == []

    async def test_env_api_base_with_api_key_is_sent(self, posted, monkeypatch):
        monkeypatch.setenv("GEMINI_API_BASE", "https://proxy.example")
        model = GeminiDecisions("gemini-decision-1", api_key="test-key")
        await model.aask("Help!", DecisionSchema(predicate=[IS_URGENT]))
        assert posted == ["https://proxy.example/v1beta/decisions"]
