from __future__ import annotations

import os

from .._exceptions import DecisionProviderError
from ..model import DecisionModel, LiteLLMDecisionResponse
from ..schema import DecisionSchema
from ..state import DecisionInput


class GeminiDecisions(DecisionModel):
    """Google's Gemini Decisions API, e.g. ``gemini-decision-1``.

    Calls ``litellm.adecisions`` with ``gemini/<model_name>``. litellm reads
    ``GEMINI_API_KEY``, then ``GOOGLE_API_KEY`` (one is required), and the base URL from
    ``GEMINI_API_BASE``. A custom base URL, from ``api_base`` or ``GEMINI_API_BASE``,
    needs an explicit ``api_key``, so the key from the environment is never sent to
    another host. Text and JSON input only.
    """

    provider_prefix = "gemini"
    provider_name = "gemini"

    async def _adecisions(
        self, state: DecisionInput, schema: DecisionSchema
    ) -> LiteLLMDecisionResponse:
        """Refuse a ``GEMINI_API_BASE`` without an explicit ``api_key``, then call litellm."""
        # litellm refuses only an api_base= argument without a key, not the env var;
        # truthiness, as litellm treats "" as unset and falls back to the environment
        if (
            not self._api_key
            and not self._api_base
            and os.environ.get("GEMINI_API_BASE")
        ):
            raise DecisionProviderError(
                f"Decision request to {self.litellm_model} refused: GEMINI_API_BASE is "
                "set, so pass api_key= explicitly; the key from the environment is "
                "never sent to a custom host."
            )
        return await super()._adecisions(state, schema)
