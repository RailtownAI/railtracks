from __future__ import annotations

import asyncio
from types import TracebackType
from typing import TYPE_CHECKING, Literal

import litellm
import trafilatura
from litellm.litellm_core_utils.url_utils import validate_url

from ..models import FetchResult

if TYPE_CHECKING:
    from playwright.async_api import Browser, Playwright, Route

_DEFAULT_MAX_CHARS = 20_000
_DEFAULT_TIMEOUT = 30.0
_WAIT_UNTIL_VALUES = {"commit", "domcontentloaded", "load", "networkidle"}


class BrowserFetch:
    """Fetch pages with a reusable headless Chromium browser.

    This backend renders JavaScript before extracting readable page text. It
    requires the ``websearch-browser`` extra and installed Chromium binaries.
    The browser starts on the first fetch and stays open until ``close()`` is
    awaited or the backend's async context is exited.

    Args:
        wait_until: Playwright navigation state to wait for before extraction.
        timeout: Navigation timeout in seconds.
        max_chars: Maximum extracted characters to return before a marker.
    """

    def __init__(
        self,
        *,
        wait_until: Literal[
            "commit", "domcontentloaded", "load", "networkidle"
        ] = "networkidle",
        timeout: float = _DEFAULT_TIMEOUT,
        max_chars: int = _DEFAULT_MAX_CHARS,
    ) -> None:
        if wait_until not in _WAIT_UNTIL_VALUES:
            raise ValueError(
                f"wait_until must be one of {sorted(_WAIT_UNTIL_VALUES)}, got {wait_until!r}"
            )
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0")
        if (
            not isinstance(max_chars, int)
            or isinstance(max_chars, bool)
            or max_chars < 1
        ):
            raise ValueError("max_chars must be a positive integer")

        self._wait_until = wait_until
        self._timeout = timeout
        self._max_chars = max_chars
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._start_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._active_condition = asyncio.Condition()
        self._active_fetches = 0
        self._closed = False

    async def __aenter__(self) -> BrowserFetch:
        if self._closed:
            raise RuntimeError("BrowserFetch is closed")
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the reused browser and stop Playwright; safe to call twice."""
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            async with self._active_condition:
                await self._active_condition.wait_for(lambda: self._active_fetches == 0)

            browser, self._browser = self._browser, None
            playwright, self._playwright = self._playwright, None
            try:
                if browser is not None:
                    await browser.close()
            finally:
                if playwright is not None:
                    await playwright.stop()

    async def fetch(self, url: str) -> FetchResult:
        try:
            await self._begin_fetch()
        except RuntimeError as e:
            return FetchResult(url=url, is_error=True, error_message=repr(e))

        try:
            return await self._fetch(url)
        except Exception as e:
            return FetchResult(
                url=url,
                is_error=True,
                error_message=f"Fetch failed: {e!r}",
            )
        finally:
            await self._end_fetch()

    async def _begin_fetch(self) -> None:
        async with self._active_condition:
            if self._closed:
                raise RuntimeError("BrowserFetch is closed")
            self._active_fetches += 1

    async def _end_fetch(self) -> None:
        async with self._active_condition:
            self._active_fetches -= 1
            if self._active_fetches == 0:
                self._active_condition.notify_all()

    async def _fetch(self, url: str) -> FetchResult:
        validation_error = await self._validate_initial_url(url)
        if validation_error is not None:
            return validation_error

        try:
            browser = await self._get_browser()
        except ImportError:
            return FetchResult(
                url=url,
                is_error=True,
                error_message=(
                    "BrowserFetch requires the optional 'websearch-browser' extra. "
                    'Install it with `uv pip install "railtracks[websearch-browser]"`.'
                ),
            )
        except Exception as e:
            if _is_missing_browser_binary(e):
                return FetchResult(
                    url=url,
                    is_error=True,
                    error_message=(
                        "Playwright is installed, but Chromium is missing. "
                        "Install it with `playwright install chromium`."
                    ),
                )
            return FetchResult(
                url=url,
                is_error=True,
                error_message=f"Fetch failed: {e!r}",
            )

        rendered = await self._render_page(browser, url)
        if isinstance(rendered, FetchResult):
            return rendered
        return self._extract_result(url, rendered)

    async def _validate_initial_url(self, url: str) -> FetchResult | None:
        if not litellm.user_url_validation:
            return None
        try:
            await asyncio.to_thread(validate_url, url)
        except Exception as e:
            return FetchResult(
                url=url,
                is_error=True,
                error_message=f"Fetch failed: {e!r}",
            )
        return None

    async def _render_page(self, browser: Browser, url: str) -> str | FetchResult:
        context = await browser.new_context(service_workers="block")
        try:
            blocked_navigation: list[str] = []

            async def validate_request(route: Route) -> None:
                if not litellm.user_url_validation:
                    await route.continue_()
                    return
                try:
                    await asyncio.to_thread(validate_url, route.request.url)
                except Exception as e:
                    if route.request.is_navigation_request():
                        blocked_navigation.append(repr(e))
                    await route.abort()
                    return
                await route.continue_()

            await context.route("**/*", validate_request)
            page = await context.new_page()
            try:
                await page.goto(
                    url,
                    wait_until=self._wait_until,
                    timeout=int(self._timeout * 1000),
                )
                html = await page.content()
            except Exception as e:
                if blocked_navigation:
                    return FetchResult(
                        url=url,
                        is_error=True,
                        error_message=f"Fetch failed: {blocked_navigation[-1]}",
                    )
                return FetchResult(
                    url=url,
                    is_error=True,
                    error_message=f"Fetch failed: {e!r}",
                )
        finally:
            await context.close()
        return html

    def _extract_result(self, url: str, html: str) -> FetchResult:
        text = trafilatura.extract(html) or ""
        if not text:
            return FetchResult(
                url=url,
                is_error=True,
                error_message=(
                    "Page fetched but no extractable content (possibly "
                    "JS-rendered, blocked, or paywalled)."
                ),
            )

        total_chars = len(text)
        if total_chars > self._max_chars:
            text = (
                text[: self._max_chars]
                + f"\n\n[truncated after {self._max_chars} characters; "
                f"page has {total_chars} characters]"
            )

        metadata = trafilatura.extract_metadata(html)
        title = metadata.title if metadata is not None else None
        return FetchResult(url=url, title=title, text=text)

    async def _get_browser(self) -> Browser:
        async with self._start_lock:
            if self._closed:
                raise RuntimeError("BrowserFetch is closed")
            if self._browser is not None and self._browser.is_connected():
                return self._browser

            from playwright.async_api import async_playwright

            if self._playwright is not None:
                await self._playwright.stop()
                self._playwright = None

            playwright = await async_playwright().start()
            self._playwright = playwright
            try:
                self._browser = await playwright.chromium.launch()
            except Exception:
                await playwright.stop()
                self._playwright = None
                raise
            return self._browser


def _is_missing_browser_binary(error: Exception) -> bool:
    return "executable doesn't exist" in str(error).lower()
