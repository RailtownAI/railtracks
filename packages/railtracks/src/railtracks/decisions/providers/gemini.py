from __future__ import annotations

from ..model import DecisionModel


class GeminiDecisions(DecisionModel):
    """Google's Gemini Decisions API, e.g. ``gemini-decision-1``.

    Calls ``litellm.adecisions`` with ``gemini/<model_name>``. litellm reads
    ``GEMINI_API_KEY``, then ``GOOGLE_API_KEY`` (one is required), and the base URL from
    ``GEMINI_API_BASE``. A custom ``api_base`` needs an explicit ``api_key``, so the
    shared Google key is never sent to another host. Text and JSON input only.
    """

    provider_prefix = "gemini"
    provider_name = "gemini"
