import logging
import os
from collections.abc import Mapping
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import litellm
from litellm import CustomStreamWrapper, ModelResponse
from litellm.constants import DEFAULT_MAX_RETRIES

from ...providers import ModelProvider
from ...retries import ExponentialRetry, RetryApproach, RetryError
from .._hyperparameter_support import default_reasoning_effort_for_tools
from .._model_exception_base import UnsupportedHyperparameterError
from ._provider_wrapper import ProviderLLMWrapper

logger = logging.getLogger("RT.openai")

_OPENAI_HOST = "api.openai.com"
_MIN_RESPONSES_OUTPUT_TOKENS = 16
_MAX_TRIES = 20

# Settings that only work on Chat Completions; litellm drops them on Responses without an error.
_CHAT_ONLY_SETTINGS = (
    "audio",
    "client",
    "frequency_penalty",
    "function_call",
    "functions",
    "logit_bias",
    "logprobs",
    "modalities",
    "n",
    "prediction",
    "presence_penalty",
    "seed",
    "stop",
)


def _chat_only_settings(params: Mapping[str, Any]) -> dict[str, Any]:
    """The settings in a request that the Responses API can't honour."""
    settings = {**params, **(params.get("extra_body") or {})}
    found = {
        name: settings[name]
        for name in _CHAT_ONLY_SETTINGS
        if settings.get(name) is not None
    }
    for name in ("max_tokens", "max_completion_tokens"):
        limit = settings.get(name)
        if isinstance(limit, int) and 0 < limit < _MIN_RESPONSES_OUTPUT_TOKENS:
            found[name] = limit
    return found


def _is_openai_hosted(params: Mapping[str, Any]) -> bool:
    """Whether a request reaches OpenAI itself, resolving the base URL in litellm's order."""
    base = (
        params.get("base_url")
        or params.get("api_base")
        or litellm.api_base
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
    )
    if not base:
        return True
    host = urlsplit(str(base)).hostname or ""
    return host == _OPENAI_HOST or host.endswith(f".{_OPENAI_HOST}")


def _account_headers(params: Mapping[str, Any]) -> dict[str, str]:
    """The organization and project headers, which litellm sends only on Chat Completions."""
    headers = {
        "OpenAI-Organization": params.get("organization")
        or litellm.organization
        or os.environ.get("OPENAI_ORGANIZATION")
        or os.environ.get("OPENAI_ORG_ID"),
        "OpenAI-Project": os.environ.get("OPENAI_PROJECT_ID"),
    }
    return {name: value for name, value in headers.items() if value}


def _is_chat_only_model(model_name: str) -> bool:
    """Whether a model needs Chat Completions: audio, search, or listed without Responses."""
    if "-search-" in model_name or "/" in model_name:
        return True
    try:
        info = litellm.get_model_info(model_name)
    except Exception:
        return False
    if info.get("supports_audio_input") or info.get("supports_audio_output"):
        return True
    endpoints = info.get("supported_endpoints")
    return bool(endpoints) and "/v1/responses" not in endpoints


class OpenAILLM(ProviderLLMWrapper):
    """
    A wrapper that provides access to the OPENAI API.
    """

    # Audio is sent as `input_audio`, which OpenAI's audio models accept.
    _ACCEPTED_MODALITIES = frozenset({"image", "document", "audio"})

    def __init__(
        self,
        model_name: str,
        api_base: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        reasoning_effort: Literal["none", "minimal", "low", "medium", "high"]
        | None = None,
        service_tier: str | None = None,
        verbosity: Literal["low", "medium", "high"] | None = None,
        retry_approach: RetryApproach | None = None,
        *,
        endpoint: Literal["responses", "chat_completions"] | None = None,
        **kwargs: Any,
    ):
        """Initialize an OpenAI LLM instance.

        See `ProviderLLMWrapper.__init__` for the other hyperparameters.

        Args:
            endpoint (Literal["responses", "chat_completions"] | None, optional): The OpenAI
                API to call. By default this is the Responses API, or Chat Completions for a
                custom base URL or `client`, an audio or search model, or a setting only Chat
                Completions has (e.g. `seed`). OpenAI rejects function tools with active
                reasoning on Chat Completions for `gpt-5.4` and newer, so litellm sends those
                calls to the Responses API whatever this is set to.
            **kwargs: Any other litellm-supported completion param. The Responses API stores
                requests unless told not to, so `store=False` is sent there by default; pass
                `store=True` to keep them.

        Raises:
            UnsupportedHyperparameterError: If `endpoint="responses"` is combined with a
                setting only Chat Completions has, or a setting isn't supported by the model.
        """
        super().__init__(
            model_name,
            api_base=api_base,
            api_key=api_key,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            reasoning_effort=reasoning_effort,
            service_tier=service_tier,
            verbosity=verbosity,
            retry_approach=retry_approach,
            **kwargs,
        )
        self.endpoint = endpoint
        self._bare_model_name = self._model_name.removeprefix("openai/")
        self._chat_only_model = _is_chat_only_model(self._bare_model_name)
        params = self._base_completion_kwargs()
        settings = _chat_only_settings(params)
        if (
            not self._uses_responses(params)
            and settings
            and endpoint is None
            and not self._chat_only_model
            and _is_openai_hosted(params)
        ):
            logger.warning(
                "%s uses Chat Completions because the Responses API does not support %s.",
                self._model_name,
                ", ".join(settings),
            )

    @classmethod
    def model_gateway(cls):
        return ModelProvider.OPENAI

    def _uses_responses(self, params: Mapping[str, Any]) -> bool:
        if self.endpoint == "chat_completions":
            return False
        settings = _chat_only_settings(params)
        if self.endpoint == "responses":
            for name, value in settings.items():
                raise UnsupportedHyperparameterError(self._model_name, name, value)
            return True
        return not settings and not self._chat_only_model and _is_openai_hosted(params)

    def _complete(self, params: dict[str, Any]) -> CustomStreamWrapper | ModelResponse:
        has_tools = "tools" in params
        if not self._uses_responses(params):
            if has_tools and params.get("store") is None and _is_openai_hosted(params):
                # litellm may still move a call with tools to Responses, which stores it.
                params["store"] = False
            return super()._complete(params)

        if params.get("store") is None:
            params["store"] = False
        if params["store"] is False:
            # Unstored reasoning can only be replayed on the next turn from its encrypted copy.
            include = params.get("include") or []
            params["include"] = [*{*include, "reasoning.encrypted_content"}]
        if params.get("temperature") is not None or params.get("top_p") is not None:
            # Sampling settings only apply while reasoning is off.
            effort = default_reasoning_effort_for_tools(
                self._model_name, params.get("reasoning_effort"), has_tools=has_tools
            )
            if effort is not None:
                params["reasoning_effort"] = effort
        headers = {**_account_headers(params), **(params.get("extra_headers") or {})}
        if headers:
            params["extra_headers"] = headers
        return self._send_to_responses(params)

    def _send_to_responses(
        self, params: dict[str, Any]
    ) -> CustomStreamWrapper | ModelResponse:
        """Call the Responses API with the retries the OpenAI SDK makes on Chat Completions."""
        retries = params.pop("max_retries", None)
        if params.get("num_retries") is not None:
            retries = 0
        elif retries is None:
            retries = 0 if self.retry_approach else DEFAULT_MAX_RETRIES
        retry = ExponentialRetry(min(retries + 1, _MAX_TRIES), base=1.5)
        model = f"openai/responses/{self._bare_model_name}"
        try:
            completion = retry.call_with_retry(
                lambda: litellm.completion(model=model, **params)
            )
            return cast("CustomStreamWrapper | ModelResponse", completion)
        except RetryError as e:
            raise e.exception_list[-1]
