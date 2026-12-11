"""Fetch backends for the prebuilt web search tools.

``FetchBackend`` is pure stdlib (a Protocol) and imported eagerly.
Concrete backends require optional dependencies, so they are loaded lazily on
first access; importing this package for the protocol alone stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .protocol import FetchBackend

if TYPE_CHECKING:
    from .browser import BrowserFetch
    from .http import HttpFetch

__all__ = [
    "FetchBackend",
    "BrowserFetch",
    "HttpFetch",
]


def __getattr__(name: str):
    if name == "BrowserFetch":
        from .browser import BrowserFetch

        return BrowserFetch
    if name == "HttpFetch":
        from .http import HttpFetch

        return HttpFetch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
