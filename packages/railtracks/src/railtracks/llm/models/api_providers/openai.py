from ...providers import ModelProvider
from ._provider_wrapper import ProviderLLMWrapper


class OpenAILLM(ProviderLLMWrapper):
    """
    A wrapper that provides access to the OPENAI API.
    """

    # Audio is sent as `input_audio`, which OpenAI's audio models accept.
    _ACCEPTED_MODALITIES = frozenset({"image", "document", "audio"})

    @classmethod
    def model_gateway(cls):
        return ModelProvider.OPENAI

    def _completion_model_name(self) -> str:
        """Send a call that offers a built-in tool to the Responses API.

        Chat Completions takes only `function` and `custom` tools, so a `web_search`
        entry there is rejected or quietly overwritten; litellm routes the call to
        `/v1/responses` when the model name carries the `responses/` prefix.
        """
        if not self.builtin_tools:
            return super()._completion_model_name()
        provider, _, model = self._model_name.partition("/")
        return f"{provider}/responses/{model}"
