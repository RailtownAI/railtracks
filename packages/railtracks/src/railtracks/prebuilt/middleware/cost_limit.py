from __future__ import annotations

import math
from collections import OrderedDict
from typing import Awaitable, Callable

from pydantic import BaseModel

from railtracks.context.central import get_session_identity, is_context_present
from railtracks.exceptions.errors import ContextError
from railtracks.llm.history import MessageHistory
from railtracks.llm.middleware import ModelOnlyMiddleware
from railtracks.llm.response import Response
from railtracks.llm.tools.tool import Tool

# Spend outlives its session so a finished run's total stays readable.
# Keeping only the most recent bounds that without limiting real concurrency.
_MAX_TRACKED_SESSIONS = 64


class CostLimit(ModelOnlyMiddleware):
    """Refuse model calls once the session's spend reaches ``max_cost``.

    Model-level middleware (``model_middleware=`` only). It runs once per model
    round trip, tool loops included. Before each call it compares the session's
    accumulated spend against ``max_cost`` and raises
    :class:`CostLimitExceededError` without sending the request if the cap has
    been reached. After each call it adds ``response.message_info.total_cost``::

        import railtracks as rt
        from railtracks.prebuilt import middleware

        rt.agent_node(
            "Agent",
            llm=rt.llm.OpenAILLM(model_name="gpt-6-luna"),
            model_middleware=[middleware.CostLimit(max_cost=0.50)],
        )

    The spend is tracked per session, resetting to zero when a new one begins. A
    single ``CostLimit`` instance shared across agents within the same session
    enforces a combined budget.

    Spend is checked before a call and recorded after it, so calls already in
    flight when the cap is reached can still complete and overshoot it by up to
    their own cost. A call that raises an error records no spend, since its cost
    is not reported.

    If a response carries no ``total_cost`` (some backends do not report one),
    the middleware fails closed: it raises :class:`CostLimitExceededError`
    rather than counting that call as free.

    Finished sessions' spend stays readable via :attr:`spent`, capped at the 64
    most recent sessions.

    Args:
        max_cost: Spend, in the units ``total_cost`` is reported in, at which
            calls are refused. Must be greater than zero.
        custom_message: Message to raise once the limit is reached. Defaults to
            ``"Maximum cost exceeded"``.

    Raises:
        ValueError: If ``max_cost`` is not a number greater than zero.
        CostLimitExceededError: Once the session's spend has reached
            ``max_cost``, or when a response reports no cost.
    """

    def __init__(
        self,
        max_cost: float,
        custom_message: str | None = None,
    ):
        if (
            isinstance(max_cost, bool)
            or not isinstance(max_cost, (int, float))
            or not math.isfinite(max_cost)
            or max_cost <= 0
        ):
            raise ValueError(f"max_cost must be a finite number > 0, got {max_cost!r}")
        self._max_cost = max_cost
        self._custom_message = custom_message
        # Keyed by session_id, or None outside a run; least-recently-used first.
        self._session_spend: OrderedDict[str | None, float] = OrderedDict()
        self._last_session_id: str | None = None
        super().__init__(self._middleware_fn)

    @property
    def max_cost(self) -> float:
        """The spend at which calls are refused."""
        return self._max_cost

    def _current_session_id(self) -> str | None:
        """Return the active session ID, or ``None`` if not inside a run."""
        if is_context_present():
            try:
                return get_session_identity().session_id
            except ContextError:
                return None
        return None

    def _inspection_key(self) -> str | None:
        """Return the live session, or the last counted one when outside a run."""
        if is_context_present():
            return self._current_session_id()
        return self._last_session_id

    @property
    def spent(self) -> float:
        """Spend in the active session, or the run that just finished.

        Returns 0 for a session evicted by the 64-session retention cap.
        """
        return self._session_spend.get(self._inspection_key(), 0.0)

    def reset(self) -> None:
        """Reset the spend that :attr:`spent` reads."""
        self._session_spend.pop(self._inspection_key(), None)

    def reset_all(self) -> None:
        """Reset spend for all sessions."""
        self._session_spend.clear()
        self._last_session_id = None

    def _limit_error(self, default: str) -> CostLimitExceededError:
        return CostLimitExceededError(self._custom_message or default)

    async def _middleware_fn(
        self,
        call: Callable[
            [MessageHistory, type[BaseModel] | None, list[Tool] | None],
            Awaitable[Response],
        ],
        message_history: MessageHistory,
        schema: type[BaseModel] | None,
        tools: list[Tool] | None,
    ):
        # Live session only: a call outside a run must not spend a finished
        # run's budget, so unlike _inspection_key this never falls back.
        sess_id = self._current_session_id()
        # Read-modify-write is safe under one event loop: no await between them.
        spent = self._session_spend.get(sess_id, 0.0)
        if spent >= self._max_cost:
            raise self._limit_error("Maximum cost exceeded")

        response = await call(message_history, schema, tools)

        total_cost = response.message_info.total_cost
        if total_cost is None:
            raise self._limit_error(
                "Model response reported no total_cost; refusing to continue "
                "because the spend cannot be accounted for"
            )

        self._session_spend[sess_id] = spent + total_cost
        self._session_spend.move_to_end(sess_id)
        self._last_session_id = sess_id
        while len(self._session_spend) > _MAX_TRACKED_SESSIONS:
            self._session_spend.popitem(last=False)
        return response


class CostLimitExceededError(Exception):
    """Raised when a :class:`CostLimit` refuses a model call."""
