from ...providers import ModelProvider
from ._provider_wrapper import ProviderLLMWrapper


class AnthropicLLM(ProviderLLMWrapper):
    # litellm turns image and PDF parts of a tool result into Anthropic `tool_result` blocks.
    _TOOL_RESULT_MODALITIES = frozenset({"image", "document"})

    @classmethod
    def model_gateway(cls) -> ModelProvider:
        return ModelProvider.ANTHROPIC
