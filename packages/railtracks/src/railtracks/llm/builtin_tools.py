"""Tools a provider runs on its own side during a model call, beside the agent's function tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Literal, Mapping, TypeAlias, Union

import litellm

try:
    from litellm.constants import ANTHROPIC_WEB_SEARCH_TOOL_MAX_USES
except ImportError:  # litellm renamed it; these are the values it ships today.
    ANTHROPIC_WEB_SEARCH_TOOL_MAX_USES = {"low": 1, "medium": 5, "high": 10}

SearchContextSize: TypeAlias = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class UserLocation:
    """Where a provider's built-in search should look from.

    Every field is optional and sent only when set; providers treat the location as
    approximate.

    Attributes:
        city: Free-text city name, e.g. "Vancouver".
        region: Free-text region/state name, e.g. "British Columbia".
        country: Two-letter ISO country code, e.g. "CA".
        timezone: IANA timezone, e.g. "America/Vancouver".
    """

    city: str | None = None
    region: str | None = None
    country: str | None = None
    timezone: str | None = None

    def as_dict(self) -> Dict[str, str]:
        """The fields that are set, keyed as every provider names them."""
        fields = (
            ("city", self.city),
            ("region", self.region),
            ("country", self.country),
            ("timezone", self.timezone),
        )
        return {name: value for name, value in fields if value is not None}


@dataclass(frozen=True)
class WebSearch:
    """The provider's own web search, run during the model call.

    The model searches on the provider's side, as often as it needs to, and cites what
    it used; no second API key and no extra trip through the agent loop. Pass it to a
    model as `builtin_tools=[WebSearch()]`. `rt.prebuilt.tools.websearch.WebSearchToolSet`
    remains the choice when the search service itself has to be yours.

    Attributes:
        search_context_size: How much search context to pull in. On Anthropic it becomes
            the hosted tool's `max_uses`.
        user_location: Where to search from.
    """

    search_context_size: SearchContextSize | None = None
    user_location: UserLocation | None = None


# A `WebSearch`, or a raw entry in the provider's own format, sent exactly as given.
BuiltInTool: TypeAlias = Union[WebSearch, Mapping[str, Any]]


def _openai_web_search(tool: WebSearch) -> Dict[str, Any]:
    """The `web_search` tool of OpenAI's Responses API."""
    payload: Dict[str, Any] = {"type": "web_search"}
    if tool.search_context_size is not None:
        payload["search_context_size"] = tool.search_context_size
    if tool.user_location is not None:
        payload["user_location"] = {
            "type": "approximate",
            **tool.user_location.as_dict(),
        }
    return payload


def _anthropic_web_search(tool: WebSearch) -> Dict[str, Any]:
    """Anthropic's hosted `web_search` server tool."""
    payload: Dict[str, Any] = {"type": "web_search_20250305", "name": "web_search"}
    if tool.search_context_size is not None:
        payload["max_uses"] = ANTHROPIC_WEB_SEARCH_TOOL_MAX_USES[
            tool.search_context_size
        ]
    if tool.user_location is not None:
        payload["user_location"] = {
            "type": "approximate",
            **tool.user_location.as_dict(),
        }
    return payload


# provider (lowercased `ModelProvider`) -> how that provider declares a web search.
_WEB_SEARCH_BUILDERS: Dict[str, Callable[[WebSearch], Dict[str, Any]]] = {
    "openai": _openai_web_search,
    "anthropic": _anthropic_web_search,
}


def to_provider_tool(tool: BuiltInTool, provider: str) -> Dict[str, Any] | None:
    """Translate one built-in tool into the entry `provider` expects in `tools`.

    Args:
        tool: A `WebSearch`, or a raw tool entry to send unchanged.
        provider: The lowercased `ModelProvider` the call goes to.

    Returns:
        The tool entry, or None when railtracks has no translation of `tool` for
        `provider`.
    """
    if isinstance(tool, WebSearch):
        builder = _WEB_SEARCH_BUILDERS.get(provider)
        return None if builder is None else builder(tool)
    return dict(tool)


def model_rejects_web_search(model_name: str) -> bool:
    """Whether litellm's catalog says `model_name` cannot search the web.

    Only an explicit "no" counts: a model litellm does not describe (an alias, a brand
    new release) is left to the provider to reject, the way the hyperparameter checks
    fail open rather than block a working call.
    """
    try:
        model_info = litellm.get_model_info(model_name)
    except Exception:
        return False
    return model_info.get("supports_web_search") is False
