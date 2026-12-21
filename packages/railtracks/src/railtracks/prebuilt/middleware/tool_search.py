from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Awaitable, Callable

from pydantic import BaseModel

import railtracks as rt
from railtracks.built_nodes.function.base import RTFunction
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import ToolMessage
from railtracks.llm.middleware import ModelOnlyMiddleware
from railtracks.llm.response import Response
from railtracks.llm.tools.tool import Tool
from railtracks.nodes.nodes import Node

_TOKEN_RE = re.compile(r"[^\W_]+")

# Matches lines of the form "- tool_name: ..." in tool_search results.
_RESULT_NAME_RE = re.compile(r"^- ([A-Za-z0-9_\-]{1,64}): ")

Ranker = Callable[[list[Tool], str, int], list[Tool]]
"""A callable that ranks tools by relevance to a query and returns at most ``top_k``.

Signature: ``(tools, query, top_k) -> ranked_tools``

The default is :func:`keyword_rank`, a pure-stdlib keyword scorer. Pass a custom
ranker to use embeddings or any other strategy::

    from railtracks.prebuilt.middleware import ToolSearch

    search = ToolSearch(searchable=[*tools], ranker=my_embedding_ranker)
"""


def _tokenize(text: str) -> list[str]:
    """Split ``text`` into lower-cased Unicode letter/digit tokens."""
    return _TOKEN_RE.findall(text.casefold())


def _token_coverage(query_tokens: list[str], field_tokens: list[str]) -> float:
    """Fraction of query tokens found in field tokens (0.0 to 1.0).

    Exact hits count 1.0. A fuzzy match above 0.8 SequenceMatcher similarity
    counts proportionally; weaker matches are ignored.
    """
    if not query_tokens or not field_tokens:
        return 0.0
    field_set = set(field_tokens)
    total = 0.0
    for qt in query_tokens:
        if qt in field_set:
            total += 1.0
            continue
        best = max(
            (SequenceMatcher(None, qt, ft).ratio() for ft in field_set),
            default=0.0,
        )
        if best >= 0.8:
            total += best
    return total / len(query_tokens)


def keyword_rank(tools: list[Tool], query: str, top_k: int) -> list[Tool]:
    """Rank tools by keyword relevance and return at most ``top_k`` results.

    Scores each tool on phrase-level and token-level matches against both its
    name and description. The description is weighted more heavily because
    natural-language queries ("create a Jira issue") match descriptions better
    than programmatic names ("jira_create_issue"). Uses stdlib only.

    Args:
        tools: Candidate tools to rank.
        query: Free-text query describing the needed capability.
        top_k: Maximum number of results to return.

    Returns:
        Tools in descending relevance order, capped at ``top_k``.
    """
    q = query.strip()
    if not q:
        return []
    q_cf = q.casefold()
    q_tokens = _tokenize(q)
    scored: list[tuple[Tool, float]] = []
    for tool in tools:
        name_cf = tool.name.casefold()
        detail_cf = tool.detail.casefold() if tool.detail else ""
        score = 0.0
        # Phrase-level: whole query as a substring of name or description.
        if q_cf == name_cf:
            score += 100.0
        elif q_cf in name_cf:
            score += 25.0
        if q_cf in detail_cf:
            score += 10.0
        # Token-level: description weighted higher for natural-language queries.
        score += 4.0 * _token_coverage(q_tokens, _tokenize(tool.name))
        score += 8.0 * _token_coverage(q_tokens, _tokenize(tool.detail or ""))
        if score > 0.0:
            scored.append((tool, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [t for t, _ in scored[:top_k]]


class ToolSearch(ModelOnlyMiddleware):
    """Prebuilt middleware that shows tools to the model on demand.

    Most tools stay hidden from the model's context. The model gets one extra
    tool, ``tool_search``, and calls it with a natural-language query when it
    needs a capability (e.g. "create a Jira ticket"). The best-matching tools
    are then shown on the next model call and used normally::

        import railtracks as rt
        from railtracks.prebuilt import middleware

        search = middleware.ToolSearch(searchable=[*jira_tools, *github_tools])

        agent = rt.agent_node(
            "Assistant",
            llm=...,
            tool_nodes=[get_time, *search.tool_nodes],
            model_middleware=[search],
        )

    Pass ``*search.tool_nodes`` to the agent's ``tool_nodes`` so the agent's
    registry holds both the ``tool_search`` tool and every deferred tool (they
    need to be there to be called once found, even while hidden from the model).

    What the model sees across one run::

        call 1: tools = [get_time, tool_search]
                -> tool_search("create a jira ticket")
        call 2: tools = [get_time, tool_search, jira_create_issue, jira_search]

    Found tools are recovered from the message history on every model call, so
    the middleware stores no per-run state: concurrent runs sharing the same
    ``ToolSearch`` instance remain fully isolated.

    Hiding is not access control. A hidden tool is still in the agent's
    ``tool_nodes``, so if the model guesses its name the agent runs it. This
    matches LangChain's ``ToolSearchMiddleware`` behavior.

    Args:
        searchable: Tool nodes to hide by default and reveal through
            ``tool_search``. Each element must be a node type with a
            ``tool_info()`` class method.
        top_k: Maximum number of tools returned per ``tool_search`` call.
            Defaults to 5.
        ranker: Ranking function ``(tools, query, top_k) -> tools``. Defaults
            to :func:`keyword_rank`, a pure-stdlib keyword scorer. Pass a
            custom ranker to use embeddings or another strategy.

    Raises:
        ValueError: If ``searchable`` is empty or ``top_k`` is not positive.
    """

    def __init__(
        self,
        searchable: list[type[Node]],
        *,
        top_k: int = 5,
        ranker: Ranker | None = None,
    ) -> None:
        if not searchable:
            raise ValueError("searchable must contain at least one tool node.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        self._searchable = list(searchable)
        self._searchable_names: frozenset[str] = frozenset(
            node.tool_info().name for node in self._searchable
        )
        self._top_k = top_k
        self._ranker: Ranker = ranker if ranker is not None else keyword_rank

        # Build the tool_search node from a closure so the function's __name__
        # is "tool_search" (the name the model will call).
        searchable_tools = [node.tool_info() for node in self._searchable]
        active_ranker = self._ranker
        active_top_k = self._top_k

        async def tool_search(query: str) -> str:
            """Search the available tool catalog for tools matching a query.

            Call this whenever you need a capability that is not in your current
            tool list. The matching tools will be available on your next turn.

            Args:
                query: What you are trying to do or the capability you need,
                    for example "create a Jira issue" or "send a Slack message".

            Returns:
                Names and one-line descriptions of the best-matching tools.
                An empty result means no tool in the catalog matched the query.
            """
            q = query.strip()
            if not q:
                return "No query provided."
            hits = active_ranker(searchable_tools, q, active_top_k)
            if not hits:
                return f"No tools matched '{q}'."
            lines = [f"Found {len(hits)} tool(s) matching '{q}':"]
            for tool in hits:
                first_line = tool.detail.splitlines()[0] if tool.detail else ""
                lines.append(f"- {tool.name}: {first_line}")
            return "\n".join(lines)

        self._tool_search_fn: RTFunction = rt.function_node(tool_search)
        self._tool_search_name: str = self._tool_search_fn.node_type.tool_info().name
        super().__init__(self._middleware_fn)

    @property
    def tool_nodes(self) -> list[type[Node]]:
        """The ``tool_search`` node followed by every searchable tool node.

        Pass ``*search.tool_nodes`` to the agent's ``tool_nodes`` argument so
        the agent's registry contains both the search tool and every deferred
        tool it may reveal.
        """
        return [self._tool_search_fn.node_type, *self._searchable]

    async def _middleware_fn(
        self,
        call: Callable[
            [MessageHistory, type[BaseModel] | None, list[Tool] | None],
            Awaitable[Response],
        ],
        message_history: MessageHistory,
        schema: type[BaseModel] | None,
        tools: list[Tool] | None,
    ) -> Response:
        if tools is None:
            return await call(message_history, schema, tools)

        found_names = self._found_tool_names(message_history)

        filtered: list[Tool] = []
        for tool in tools:
            if tool.name not in self._searchable_names:
                # Always visible: keep as-is (includes tool_search itself).
                filtered.append(tool)
            elif tool.name in found_names:
                # Previously revealed by a tool_search call: re-add.
                filtered.append(tool)

        return await call(message_history, schema, filtered)

    def _found_tool_names(self, message_history: MessageHistory) -> set[str]:
        """Collect tool names the model has previously found via ``tool_search``.

        Scans the history for ToolMessage responses from the ``tool_search``
        tool and parses the names out of ``"- name: description"`` lines. Only
        names that are actually in the searchable catalog are accepted, so
        untrusted text in descriptions cannot inject extra tools.
        """
        found: set[str] = set()
        for message in message_history:
            if not isinstance(message, ToolMessage):
                continue
            if message.name != self._tool_search_name:
                continue
            for line in message.text.splitlines():
                match = _RESULT_NAME_RE.match(line)
                if match and match.group(1) in self._searchable_names:
                    found.add(match.group(1))
        return found
