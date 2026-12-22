from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from types import MappingProxyType
from weakref import ReferenceType, ref

from pydantic import BaseModel

from railtracks.built_nodes._types import LLM_CALL
from railtracks.context.central import get_current_scope, is_context_present
from railtracks.context.scope_link import ScopeLink
from railtracks.context.session_context import ScopeEntry, ScopeKind
from railtracks.events.send import emit
from railtracks.events.tool import ToolCallLabelEvent
from railtracks.llm import MessageHistory, Response, ToolMessage
from railtracks.llm.middleware import ModelOnlyMiddleware
from railtracks.llm.tools.tool import Tool
from railtracks.utils.logging.create import get_rt_logger

logger = get_rt_logger(__name__)

_LabelFormatter = str | Callable[[Mapping[str, object], str], str]
_LabelCache = set[tuple[int, str, str, str]]
_MAX_LABEL_LENGTH = 200
_TOOL_ERROR_PREFIX = "There was an error during tool execution: "


def _result_keys(history: MessageHistory) -> _LabelCache:
    return {
        (index, message.tool_call_id, message.name, message.text)
        for index, message in enumerate(history)
        if isinstance(message, ToolMessage)
    }


class ToolStepLabeler(ModelOnlyMiddleware):
    """Record deterministic labels for completed tool calls before the next model call.

    Formatters are format strings using tool arguments or callables receiving a
    read-only argument mapping and the tool result text. Unconfigured tools and
    failed formatters use the tool name. Tool messages remain unchanged.

    Args:
        formatters: Mapping from tool name to a format string or callable.
    """

    def __init__(
        self, *, formatters: Mapping[str, _LabelFormatter] | None = None
    ) -> None:
        self._formatters = dict(formatters or {})
        self._labels_by_scope: dict[
            int, tuple[ReferenceType[ScopeLink[ScopeEntry]], _LabelCache]
        ] = {}
        self._labels_lock = threading.RLock()
        super().__init__(self._middleware_fn)

    async def _middleware_fn(
        self,
        call: LLM_CALL,
        message_history: MessageHistory,
        schema: type[BaseModel] | None,
        tools: list[Tool] | None,
    ) -> Response:
        labels = self._labels_for_run(message_history)
        pending = {}
        for index, message in enumerate(message_history):
            for tool_call in message.tool_calls:
                pending[tool_call.identifier] = tool_call
            if not isinstance(message, ToolMessage):
                continue
            tool_call = pending.pop(message.tool_call_id, None)
            arguments = tool_call.arguments if tool_call is not None else {}
            key = (index, message.tool_call_id, message.name, message.text)
            if key in labels:
                continue
            label = self._label(message.name, arguments, message.text)
            try:
                await emit(
                    ToolCallLabelEvent(
                        tool_call_id=message.tool_call_id,
                        tool_name=message.name,
                        label=label,
                    )
                )
                labels.add(key)
            except Exception as error:  # noqa: BLE001 - annotations must not stop the agent
                logger.warning("Tool step labelling failed: %r", error)
        return await call(message_history, schema, tools)

    def _label(
        self, tool_name: str, arguments: Mapping[str, object], result: str
    ) -> str:
        formatter = self._formatters.get(tool_name)
        if formatter is None:
            return self._shorten(tool_name)
        if isinstance(formatter, str) and result.startswith(_TOOL_ERROR_PREFIX):
            return self._shorten(tool_name)
        try:
            candidate = (
                formatter.format_map(arguments)
                if isinstance(formatter, str)
                else formatter(MappingProxyType(dict(arguments)), result)
            )
            if not isinstance(candidate, str) or not candidate.strip():
                raise ValueError("Tool formatter must return a nonempty string")
            return self._shorten(candidate)
        except Exception as error:  # noqa: BLE001 - bad formatters are non-fatal
            logger.warning("Tool formatter failed: %r", error)
            return self._shorten(tool_name)

    @staticmethod
    def _shorten(label: str) -> str:
        if len(label) <= _MAX_LABEL_LENGTH:
            return label
        return label[: _MAX_LABEL_LENGTH - 1] + "…"

    def _labels_for_run(self, message_history: MessageHistory) -> _LabelCache:
        scope = get_current_scope() if is_context_present() else None
        node_scope = (
            scope.find_link(lambda entry: entry.kind is ScopeKind.NODE)
            if scope is not None
            else None
        )
        if node_scope is None:
            return set()

        scope_id = id(node_scope)
        with self._labels_lock:
            cached = self._labels_by_scope.get(scope_id)
            if cached is not None and cached[0]() is node_scope:
                return cached[1]

            owner_ref = ref(self)

            def remove_collected_scope(
                scope_ref: ReferenceType[ScopeLink[ScopeEntry]],
            ) -> None:
                owner = owner_ref()
                if owner is not None:
                    owner._remove_scope_labels(scope_id, scope_ref)

            self._labels_by_scope[scope_id] = (
                ref(node_scope, remove_collected_scope),
                _result_keys(message_history),
            )
            return self._labels_by_scope[scope_id][1]

    def _remove_scope_labels(
        self,
        scope_id: int,
        scope_ref: ReferenceType[ScopeLink[ScopeEntry]],
    ) -> None:
        with self._labels_lock:
            cached = self._labels_by_scope.get(scope_id)
            if cached is not None and cached[0] is scope_ref:
                del self._labels_by_scope[scope_id]
