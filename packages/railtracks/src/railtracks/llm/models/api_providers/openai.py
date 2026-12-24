import logging
import os
from typing import Any, Literal
from urllib.parse import urlsplit

import litellm

from ...providers import ModelProvider
from ...retries.base import RetryApproach
from .._model_exception_base import UnsupportedHyperparameterError
from ._provider_wrapper import ProviderLLMWrapper

logger = logging.getLogger("RT.openai")

_OPENAI_HOST = "api.openai.com"

# Settings the Responses API has no equivalent for; litellm drops them there without an error.
_CHAT_ONLY_SETTINGS = (
    "audio",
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


def _is_openai_hosted(api_base: str | None) -> bool:
    """Whether calls reach OpenAI itself, resolving the base URL in litellm's order."""
    base = (
        api_base
        or litellm.api_base
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
    )
    if not base:
        return True
    host = urlsplit(base).hostname or ""
    return host == _OPENAI_HOST or host.endswith(f".{_OPENAI_HOST}")


def _is_chat_only_model(model_name: str) -> bool:
    """Whether a model needs Chat Completions: audio, search, or listed without Responses."""
    if "-search-" in model_name:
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
                custom `api_base`, an audio or search model, or a setting only Chat
                Completions has (e.g. `seed`). OpenAI rejects function tools with reasoning
                on Chat Completions for `gpt-5.4` and newer, so litellm sends those calls to
                the Responses API whatever this is set to.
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
        self._chat_only_model = _is_chat_only_model(self._model_name)
        settings = self._base_completion_kwargs()
        self._chat_only_settings = [
            name for name in _CHAT_ONLY_SETTINGS if settings.get(name) is not None
        ]
        if not self._chat_only_settings:
            return
        if endpoint == "responses":
            name = self._chat_only_settings[0]
            raise UnsupportedHyperparameterError(self._model_name, name, settings[name])
        if endpoint is None and not self._chat_only_model:
            logger.warning(
                "%s uses Chat Completions because the Responses API does not support %s.",
                self._model_name,
                ", ".join(self._chat_only_settings),
            )

    @classmethod
    def model_gateway(cls):
        return ModelProvider.OPENAI

    def _uses_responses(self) -> bool:
        if self.endpoint is not None:
            return self.endpoint == "responses"
        return (
            not self._chat_only_model
            and not self._chat_only_settings
            and _is_openai_hosted(self.api_base)
        )

    def _route_request(self, params: dict[str, Any], *, has_tools: bool) -> str:
        if not self._uses_responses():
            return super()._route_request(params, has_tools=has_tools)
        params.setdefault("store", False)
        provider, _, name = self._model_name.partition("/")
        return f"{provider}/responses/{name}"
