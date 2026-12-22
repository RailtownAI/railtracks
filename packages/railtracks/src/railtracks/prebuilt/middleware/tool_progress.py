from __future__ import annotations

from typing import Any

from typing_extensions import Never

from railtracks.interaction import broadcast
from railtracks.middleware.core import Middleware


class ToolProgress(Middleware[Any, Any, Never]):
    """Broadcast a message when the wrapped call starts, and another when it finishes.

    Node middleware (``middleware=``) that wraps a slow tool so a live UI can show
    progress instead of going quiet until the call returns::

        import railtracks as rt
        from railtracks.prebuilt import middleware

        search_notes = rt.function_node(
            search_notes_impl,
            middleware=[middleware.ToolProgress("Searching the docs")],
        )

    Pass the ``broadcast_callback`` you want to receive these messages to
    :class:`rt.Session` or :class:`rt.Flow` (or set it via ``rt.set_config``).

    The default start message is ``"{label}..."`` and the default finish message
    is ``"{label} done"``; pass ``finish_message`` to use something else. The
    finish message is only broadcast once the call returns: a call that raises
    skips it, so the UI never reports completion for a tool that actually failed.

    Args:
        label: Name shown to the user for this tool, e.g. ``"Searching the docs"``.
        finish_message: Message broadcast once the call succeeds. Defaults to
            ``"{label} done"``.
    """

    def __init__(self, label: str, *, finish_message: str | None = None):
        self._start_message = f"{label}..."
        self._finish_message = finish_message or f"{label} done"
        super().__init__(self._middleware_fn)

    async def _middleware_fn(self, call, *args, **kwargs):
        await broadcast(self._start_message)
        result = await call(*args, **kwargs)
        await broadcast(self._finish_message)
        return result
