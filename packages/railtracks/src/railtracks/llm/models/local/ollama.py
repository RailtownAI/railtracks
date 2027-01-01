import ipaddress
import logging
import os
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import requests
from litellm.utils import supports_function_calling

from ...providers import ModelProvider
from ...retries.base import RetryApproach
from .._litellm_wrapper import LiteLLMWrapper
from .._model_exception_base import (
    FunctionCallingNotSupportedError,
    ModelError,
)

logger = logging.getLogger(__name__)

DEFAULT_DOMAIN = "http://localhost:11434"
DEFAULT_PORT = 11434
REQUEST_TIMEOUT_SECONDS = 10
CHAT_PREFIX = "ollama_chat/"


def _with_default_tag(model_name: str) -> str:
    """Add Ollama's implicit `:latest` tag, so `llama3` and `llama3:latest` compare equal."""
    if ":" in model_name.rsplit("/", 1)[-1]:
        return model_name
    return f"{model_name}:latest"


def _connectable_hostname(hostname: str) -> str:
    """Swap a bind-all address (`0.0.0.0`, `::`) for loopback, as Ollama's own client does,
    since Windows can't connect to one."""
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return hostname
    if not ip.is_unspecified:
        return hostname
    return "127.0.0.1" if ip.version == 4 else "::1"


def _ollama_host_url(host: str) -> str:
    """Read an `OLLAMA_HOST` value the way Ollama does: `0.0.0.0:11434`, `0.0.0.0` and
    `:11434` are all valid, with the scheme defaulting to `http` and the port to 11434."""
    host = host.strip()
    default_port = None
    if "://" not in host:
        host = f"http://{host}"
        default_port = DEFAULT_PORT
    parsed = urlsplit(host)
    hostname = _connectable_hostname(parsed.hostname or "127.0.0.1")
    if ":" in hostname:
        hostname = f"[{hostname}]"
    port = parsed.port or default_port
    netloc = hostname if port is None else f"{hostname}:{port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path.rstrip("/"), "", ""))


class OllamaError(ModelError):
    def __init__(self, reason: str):
        super().__init__(reason=reason)


class OllamaLLM(LiteLLMWrapper):
    # litellm's Ollama transform keeps only text and image parts (#1628).
    _ACCEPTED_MODALITIES = frozenset({"image"})

    def __init__(
        self,
        model_name: str,
        domain: Literal["default", "auto", "custom"] = "default",
        custom_domain: str | None = None,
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
        **kwargs,
    ):
        """Initialize an Ollama LLM instance.

        Args:
            model_name (str): Name of the Ollama model to use.
            domain (Literal["default", "auto", "custom"], optional): Which Ollama server to send
                every request to (the startup check, tool-support check, and completions).
                - "default": Uses the default localhost domain (http://localhost:11434)
                - "auto": Uses the OLLAMA_HOST environment variable, read as Ollama reads it (so
                  `0.0.0.0:11434` works without a scheme); raises OllamaError if not set
                - "custom": Uses the provided custom_domain parameter, raises OllamaError if not provided
                Defaults to "default".
            custom_domain (str | None, optional): Custom domain URL to use when domain is set to "custom".
                Must be provided if domain="custom". Defaults to None.
            temperature (float | None, optional): Sampling temperature for generation (e.g. 0.0–2.0).
                If None, the provider default is used.
            top_p (float | None, optional): Nucleus sampling threshold.
            max_tokens (int | None, optional): Maximum tokens to generate.
            frequency_penalty (float | None, optional): Penalizes tokens by how often
                they've already appeared.
            presence_penalty (float | None, optional): Penalizes tokens that have
                already appeared at all.
            reasoning_effort (Literal["none", "minimal", "low", "medium", "high"] | None, optional):
                Requested reasoning effort for reasoning-capable models.
            service_tier (str | None, optional): Requested service tier. Provider-specific.
            verbosity (Literal["low", "medium", "high"] | None, optional): Requested
                output verbosity for models that support it.
            retry_approach (RetryApproach | None, optional): Retry strategy for transient
                failures.
            **kwargs: Additional arguments passed to the parent LiteLLMWrapper.

        Raises:
            OllamaError: If:
                - domain is "auto" and OLLAMA_HOST environment variable is not set
                - domain is "custom" and custom_domain is not provided
                - specified model is not available on the server
            RequestException: If connection to Ollama server fails
        """

        # litellm's `ollama` provider drops `tools`; only `ollama_chat` sends them (#1457).
        bare_model_name = model_name.removeprefix("ollama_chat/").removeprefix(
            "ollama/"
        )
        if not model_name.startswith(CHAT_PREFIX):
            logger.warning(
                f"Routing model name '{model_name}' as '{CHAT_PREFIX}{bare_model_name}' for Ollama"
            )
        model_name = f"{CHAT_PREFIX}{bare_model_name}"
        self._bare_model_name = bare_model_name
        self._capability_model_name = f"ollama/{bare_model_name}"
        # A dict so copies made by `with_options` share the answer.
        self._tool_support: dict[str, bool] = {}

        match domain:
            case "default":
                self.domain = DEFAULT_DOMAIN
            case "auto":
                domain_from_env = os.getenv("OLLAMA_HOST")
                if domain_from_env is None:
                    raise OllamaError("OLLAMA_HOST environment variable not set")
                self.domain = _ollama_host_url(domain_from_env)
            case "custom":
                if custom_domain is None:
                    raise OllamaError(
                        "Custom domain must be provided when domain is set to 'custom'"
                    )
                self.domain = custom_domain.strip().rstrip("/")

        super().__init__(
            model_name=model_name,
            api_base=self.domain,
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

        self._run_check(
            "api/tags"
        )  # This will crash the workflow if Ollama is not setup properly

    def _run_check(self, endpoint: str):
        url = f"{self.domain}/{endpoint.lstrip('/')}"
        try:
            response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()

            models = response.json()

            model_names = {
                _with_default_tag(model["name"]) for model in models["models"]
            }

            if _with_default_tag(self._bare_model_name) not in model_names:
                error_msg = f"{self.model_name()} not available on server {self.domain}. Available models are: {model_names}"
                logger.error(error_msg)
                raise OllamaError(error_msg)

        except OllamaError as e:
            logger.error(e)
            raise

        except requests.exceptions.RequestException as e:
            logger.error(e)
            raise

    def _model_supports_tools(self) -> bool:
        """Ask the configured server whether the model supports tools, once per instance."""
        if self._bare_model_name not in self._tool_support:
            response = requests.post(
                f"{self.domain}/api/show",
                json={"model": self._bare_model_name},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            show = response.json()
            if "capabilities" in show:
                supported = "tools" in show["capabilities"]
            elif "template" in show:
                # Older servers don't report capabilities; Ollama derives tool support
                # from the template using `.Tools`.
                supported = ".Tools" in show["template"]
            else:
                # litellm's catalog is keyed on `ollama/`, not `ollama_chat/`.
                supported = supports_function_calling(model=self._capability_model_name)
            self._tool_support[self._bare_model_name] = supported
        return self._tool_support[self._bare_model_name]

    def _chat_with_tools(self, messages, tools):
        if not self._model_supports_tools():
            raise FunctionCallingNotSupportedError(self._model_name)

        return super()._chat_with_tools(messages, tools)

    @classmethod
    def model_gateway(cls):
        return ModelProvider.OLLAMA

    def model_provider(self) -> ModelProvider:
        """Returns the name of the provider"""
        return self.model_gateway()
