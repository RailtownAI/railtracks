import logging
import os
from collections.abc import Mapping
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import litellm
from litellm import CustomStreamWrapper, ModelResponse

from ..._exceptions import RetryError
from ...providers import ModelProvider
from ...retries import LinearRetry, RetryApproach
from .._hyperparameter_support import default_reasoning_effort_for_tools
from .._model_exception_base import UnsupportedHyperparameterError
from ._provider_wrapper import ProviderLLMWrapper

logger = logging.getLogger("RT.openai")

_OPENAI_HOST = "api.openai.com"
# The OpenAI SDK's own default.
_DEFAULT_MAX_RETRIES = 2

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


def _is_openai_hosted(settings: Mapping[str, Any]) -> bool:
    """Whether a request reaches OpenAI itself, resolving the base URL in litellm's order."""
    base = (
        getattr(settings.get("client"), "base_url", None)
        or settings.get("base_url")
        or settings.get("api_base")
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
    given = {
        name.lower()
        for option in ("headers", "extra_headers")
        for name in params.get(option) or {}
    }
    return {
        name: value
        for name, value in headers.items()
        if value and name.lower() not in given
    }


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
            UnsupportedHyperparameterError: If a setting isn't supported by the model. Calls
                raise it too if `endpoint="responses"` is combined with a setting only Chat
                Completions has.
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
        self._warned = False

    @classmethod
    def model_gateway(cls):
        return ModelProvider.OPENAI

    def _uses_responses(self, params: Mapping[str, Any]) -> bool:
        """Choose the API for one call, given its completion kwargs."""
        chat_only = {
            name: params[name]
            for name in _CHAT_ONLY_SETTINGS
            if params.get(name) is not None
        }
        if self.endpoint == "responses":
            for name, value in chat_only.items():
                raise UnsupportedHyperparameterError(self._model_name, name, value)
            return True
        if (
            self.endpoint == "chat_completions"
            or self._chat_only_model
            or not _is_openai_hosted(params)
        ):
            return False
        if chat_only and not self._warned:
            self._warned = True
            logger.warning(
                "%s uses Chat Completions because the Responses API does not support %s.",
                self._model_name,
                ", ".join(chat_only),
            )
        return not chat_only

    def _complete(self, params: dict[str, Any]) -> CustomStreamWrapper | ModelResponse:
        if not self._uses_responses(params):
            return super()._complete(params)
        self._apply_responses_defaults(params)
        max_retries = params.pop("max_retries", None)
        if max_retries is None:
            max_retries = _DEFAULT_MAX_RETRIES
        if self.retry_approach or params.get("num_retries") is not None:
            max_retries = 0

        def call() -> CustomStreamWrapper | ModelResponse:
            completion = litellm.completion(
                model=f"openai/responses/{self._bare_model_name}", **params
            )
            return cast("CustomStreamWrapper | ModelResponse", completion)

        # litellm doesn't retry on the Responses API as it does on Chat Completions.
        try:
            return LinearRetry(max_retries + 1).call_with_retry(call)
        except RetryError as e:
            raise e.exception_list[-1]

    def _apply_responses_defaults(self, params: dict[str, Any]) -> None:
        """Fill in, in place, what a call needs to behave on Responses as on Chat Completions."""
        if params.get("store") is None:
            params["store"] = False
        if params["store"] is False:
            # Unstored reasoning can only be replayed on the next turn from its encrypted copy.
            include = params.get("include") or []
            params["include"] = [*{*include, "reasoning.encrypted_content"}]

        if params.get("temperature") is not None or params.get("top_p") is not None:
            # Sampling settings only apply while reasoning is off.
            params["reasoning_effort"] = default_reasoning_effort_for_tools(
                self._model_name,
                params.get("reasoning_effort"),
                has_tools="tools" in params,
            )

        headers = {**_account_headers(params), **(params.get("extra_headers") or {})}
        if headers:
            params["extra_headers"] = headers
