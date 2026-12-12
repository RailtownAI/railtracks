from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import ModuleType, SimpleNamespace

import litellm
import pytest

pytest.importorskip("trafilatura")

import railtracks.prebuilt.tools.websearch.fetch.browser as browser_module  # noqa: E402
from railtracks.prebuilt.tools.websearch.fetch import (  # noqa: E402
    BrowserFetch,
    FetchBackend,
)

_HTML = "<html><head><title>Rendered title</title></head><body><p>Rendered body text.</p></body></html>"


class _FakePage:
    def __init__(
        self,
        *,
        error: Exception | None = None,
        on_goto: Callable[[str, str, int], Awaitable[None]] | None = None,
    ) -> None:
        self.error = error
        self.on_goto = on_goto
        self.goto_calls: list[tuple[str, str, int]] = []

    async def goto(self, url: str, *, wait_until: str, timeout: int) -> None:
        self.goto_calls.append((url, wait_until, timeout))
        if self.error is not None:
            raise self.error
        if self.on_goto is not None:
            await self.on_goto(url, wait_until, timeout)

    async def content(self) -> str:
        return _HTML


class _FakeContext:
    def __init__(self, page: _FakePage) -> None:
        self.page = page
        self.closed = False
        self.route_handler = None
        self.websocket_handler = None
        self.cdp_session = _FakeCDPSession()

    async def route(self, pattern: str, handler) -> None:
        assert pattern == "**/*"
        self.route_handler = handler

    async def route_web_socket(self, pattern: str, handler) -> None:
        assert pattern == "**/*"
        self.websocket_handler = handler

    async def new_page(self) -> _FakePage:
        return self.page

    async def new_cdp_session(self, page: _FakePage) -> _FakeCDPSession:
        assert page is self.page
        return self.cdp_session

    async def close(self) -> None:
        self.closed = True


class _FakeCDPSession:
    def __init__(self) -> None:
        self.handlers = {}
        self.commands: list[tuple[str, dict[str, object]]] = []

    def on(self, event: str, handler) -> None:
        self.handlers[event] = handler

    async def send(self, method: str, params: dict[str, object]) -> None:
        self.commands.append((method, params))


class _FakeBrowser:
    def __init__(
        self,
        errors: list[Exception | None] | None = None,
        on_goto: Callable[[str, str, int], Awaitable[None]] | None = None,
    ) -> None:
        self.errors = errors or []
        self.on_goto = on_goto
        self.contexts: list[_FakeContext] = []
        self.close_count = 0
        self.connected = True

    def is_connected(self) -> bool:
        return self.connected

    async def new_context(self, *, service_workers: str) -> _FakeContext:
        assert service_workers == "block"
        error = self.errors.pop(0) if self.errors else None
        context = _FakeContext(_FakePage(error=error, on_goto=self.on_goto))
        self.contexts.append(context)
        return context

    async def close(self) -> None:
        self.close_count += 1
        self.connected = False


class _FakePlaywright:
    def __init__(self, browser: _FakeBrowser) -> None:
        self.browser = browser
        self.launch_count = 0
        self.stop_count = 0
        self.chromium = self

    async def launch(self) -> _FakeBrowser:
        self.launch_count += 1
        if self.launch_count > 1:
            raise AssertionError("BrowserFetch launched more than once")
        return self.browser

    async def stop(self) -> None:
        self.stop_count += 1


class _FakePlaywrightManager:
    def __init__(self, playwright: _FakePlaywright) -> None:
        self.playwright = playwright
        self.start_count = 0

    async def start(self) -> _FakePlaywright:
        self.start_count += 1
        return self.playwright


@pytest.fixture
def fake_playwright(
    monkeypatch,
) -> tuple[_FakePlaywrightManager, _FakeBrowser]:
    browser = _FakeBrowser()
    playwright = _FakePlaywright(browser)
    manager = _FakePlaywrightManager(playwright)
    playwright_api = ModuleType("playwright.async_api")
    playwright_api.async_playwright = lambda: manager
    playwright_package = ModuleType("playwright")
    playwright_package.__path__ = []
    playwright_package.async_api = playwright_api
    monkeypatch.setitem(sys.modules, "playwright", playwright_package)
    monkeypatch.setitem(sys.modules, "playwright.async_api", playwright_api)
    monkeypatch.setattr(
        browser_module, "validate_url", lambda url: (url, "example.com")
    )
    return manager, browser


def test_browser_fetch_implements_fetch_backend():
    assert isinstance(BrowserFetch(), FetchBackend)


async def test_browser_is_reused_and_closed_once(fake_playwright):
    manager, browser = fake_playwright
    backend = BrowserFetch(wait_until="networkidle", timeout=2)

    first = await backend.fetch("https://example.com/one")
    second = await backend.fetch("https://example.com/two")

    assert first.is_error is False
    assert second.is_error is False
    assert manager.start_count == 1
    assert manager.playwright.launch_count == 1
    assert len(browser.contexts) == 2
    assert all(context.closed for context in browser.contexts)
    assert browser.contexts[0].page.goto_calls == [
        ("https://example.com/one", "networkidle", 2000)
    ]

    await backend.close()
    await backend.close()

    assert browser.close_count == 1
    assert manager.playwright.stop_count == 1


async def test_fetch_failure_closes_context_and_browser_context_closes_playwright(
    fake_playwright,
):
    manager, browser = fake_playwright
    browser.errors.append(RuntimeError("navigation failed"))
    backend = BrowserFetch()

    result = await backend.fetch("https://example.com/one")
    assert result.is_error is True
    assert "navigation failed" in (result.error_message or "")
    assert browser.contexts[0].closed is True

    async with backend:
        next_result = await backend.fetch("https://example.com/two")
        assert next_result.is_error is False

    assert browser.close_count == 1
    assert manager.playwright.stop_count == 1


async def test_browser_missing_binary_has_install_instructions(monkeypatch):
    browser = _FakeBrowser()
    playwright = _FakePlaywright(browser)
    manager = _FakePlaywrightManager(playwright)

    async def missing_browser() -> _FakeBrowser:
        raise RuntimeError("BrowserType.launch: Executable doesn't exist at path")

    playwright_api = ModuleType("playwright.async_api")
    playwright_api.async_playwright = lambda: manager
    playwright_package = ModuleType("playwright")
    playwright_package.__path__ = []
    playwright_package.async_api = playwright_api
    monkeypatch.setitem(sys.modules, "playwright", playwright_package)
    monkeypatch.setitem(sys.modules, "playwright.async_api", playwright_api)
    monkeypatch.setattr(playwright, "launch", missing_browser)
    monkeypatch.setattr(
        browser_module, "validate_url", lambda url: (url, "example.com")
    )

    result = await BrowserFetch().fetch("https://example.com")

    assert result.is_error is True
    assert "playwright install chromium" in (result.error_message or "")
    assert manager.playwright.stop_count == 1


async def test_blocked_url_does_not_start_browser(monkeypatch, fake_playwright):
    def block_url(url: str) -> None:
        raise ValueError("blocked address")

    monkeypatch.setattr(browser_module, "validate_url", block_url)
    manager, _ = fake_playwright

    result = await BrowserFetch().fetch("http://127.0.0.1/")

    assert result.is_error is True
    assert "blocked address" in (result.error_message or "")
    assert manager.start_count == 0


async def test_missing_playwright_extra_has_install_instructions(monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.async_api", None)
    monkeypatch.setattr(
        browser_module, "validate_url", lambda url: (url, "example.com")
    )

    result = await BrowserFetch().fetch("https://example.com")

    assert result.is_error is True
    assert "websearch-browser" in (result.error_message or "")


async def test_extracted_text_is_truncated_with_kept_and_total_lengths(
    monkeypatch, fake_playwright
):
    monkeypatch.setattr(
        browser_module.trafilatura, "extract", lambda html: "abcdefghijkl"
    )
    monkeypatch.setattr(
        browser_module.trafilatura,
        "extract_metadata",
        lambda html: SimpleNamespace(title="Rendered title"),
    )
    backend = BrowserFetch(max_chars=5)

    result = await backend.fetch("https://example.com")

    assert result.is_error is False
    assert result.title == "Rendered title"
    assert result.text == (
        "abcde\n\n[truncated after 5 characters; page has 12 characters]"
    )


async def test_browser_fetch_reads_javascript_rendered_content_after_redirect(
    monkeypatch,
):
    pytest.importorskip("playwright.async_api")

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/page")
                self.end_headers()
                return
            body = (
                "<html><head><title>Before render</title></head><body>"
                "<script>document.body.innerHTML = '<h1>Rendered headline</h1>' + "
                "'<p>JavaScript filled this page with readable content.</p>'</script>"
                "</body></html>"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    host, port = server.server_address
    url = f"http://{host}:{port}/redirect"
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"{host}:{port}"])
    backend = BrowserFetch()

    try:
        result = await backend.fetch(url)
        if result.is_error and "Chromium is missing" in (result.error_message or ""):
            pytest.skip("Chromium browser binary is not installed")
        assert result.is_error is False
        assert result.title == "Rendered headline"
        assert "Rendered headline" in result.text
        assert "JavaScript filled this page" in result.text
    finally:
        await backend.close()
        server.shutdown()
        server.server_close()
        thread.join()


async def test_browser_fetch_blocks_private_redirect_before_following(monkeypatch):
    pytest.importorskip("playwright.async_api")
    destination_hits: list[str] = []

    class _DestinationHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            destination_hits.append(self.path)
            body = _HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    destination_server = ThreadingHTTPServer(("127.0.0.1", 0), _DestinationHandler)
    destination_thread = Thread(
        target=destination_server.serve_forever, kwargs={"poll_interval": 0.01}
    )
    destination_thread.start()
    destination_host, destination_port = destination_server.server_address
    destination_url = f"http://{destination_host}:{destination_port}/private"

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", destination_url)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    redirect_server = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    redirect_thread = Thread(
        target=redirect_server.serve_forever, kwargs={"poll_interval": 0.01}
    )
    redirect_thread.start()
    redirect_host, redirect_port = redirect_server.server_address
    redirect_url = f"http://{redirect_host}:{redirect_port}/redirect"
    monkeypatch.setattr(
        litellm, "user_url_allowed_hosts", [f"{redirect_host}:{redirect_port}"]
    )
    backend = BrowserFetch(wait_until="domcontentloaded")

    try:
        result = await backend.fetch(redirect_url)
        if result.is_error and "Chromium is missing" in (result.error_message or ""):
            pytest.skip("Chromium browser binary is not installed")

        assert result.is_error is True
        assert destination_hits == []
    finally:
        await backend.close()
        redirect_server.shutdown()
        redirect_server.server_close()
        redirect_thread.join()
        destination_server.shutdown()
        destination_server.server_close()
        destination_thread.join()


async def test_close_waits_for_in_flight_fetch(fake_playwright):
    entered_navigation = asyncio.Event()
    finish_navigation = asyncio.Event()

    async def block_navigation(url: str, wait_until: str, timeout: int) -> None:
        entered_navigation.set()
        await finish_navigation.wait()

    manager, _ = fake_playwright
    monkeypatch_browser = _FakeBrowser(on_goto=block_navigation)
    monkeypatch_playwright = _FakePlaywright(monkeypatch_browser)
    manager.playwright = monkeypatch_playwright
    manager.playwright.chromium = manager.playwright
    backend = BrowserFetch()
    fetch_task = asyncio.create_task(backend.fetch("https://example.com"))
    await asyncio.sleep(0.1)
    assert not fetch_task.done(), (
        fetch_task.result().error_message if fetch_task.done() else None
    )
    await asyncio.wait_for(entered_navigation.wait(), timeout=2)
    close_task = asyncio.create_task(backend.close())
    await asyncio.sleep(0)

    assert monkeypatch_browser.close_count == 0

    finish_navigation.set()
    await fetch_task
    await close_task

    assert monkeypatch_browser.close_count == 1
    assert manager.playwright.stop_count == 1


async def test_close_allows_an_accepted_fetch_to_finish_url_validation(
    monkeypatch, fake_playwright
):
    validation_started = asyncio.Event()
    finish_validation = asyncio.Event()
    manager, browser = fake_playwright
    backend = BrowserFetch()

    async def hold_validation(url: str):
        validation_started.set()
        await finish_validation.wait()
        return None

    monkeypatch.setattr(backend, "_validate_initial_url", hold_validation)
    fetch_task = asyncio.create_task(backend.fetch("https://example.com"))
    await asyncio.wait_for(validation_started.wait(), timeout=2)
    close_task = asyncio.create_task(backend.close())
    await asyncio.sleep(0)
    finish_validation.set()

    result = await fetch_task
    await close_task

    assert result.is_error is False
    assert browser.close_count == 1
    assert manager.playwright.stop_count == 1


async def test_websocket_private_address_is_refused(monkeypatch, fake_playwright):
    manager, browser = fake_playwright
    checked_urls: list[str] = []

    def validate(url: str) -> None:
        checked_urls.append(url)
        if "127.0.0.1" in url:
            raise ValueError("blocked address")

    monkeypatch.setattr(browser_module, "validate_url", validate)
    backend = BrowserFetch()
    result = await backend.fetch("https://example.com")
    context = browser.contexts[0]

    class _FakeWebSocketRoute:
        url = "wss://127.0.0.1/private"

        def __init__(self):
            self.closed = None
            self.connected = False

        async def close(self, *, code: int, reason: str) -> None:
            self.closed = (code, reason)

        def connect_to_server(self) -> None:
            self.connected = True

    websocket = _FakeWebSocketRoute()
    await context.websocket_handler(websocket)
    await backend.close()

    assert result.is_error is False
    assert "https://127.0.0.1/private" in checked_urls
    assert websocket.closed == (1008, "websocket URL refused")
    assert websocket.connected is False
    assert manager.playwright.stop_count == 1


async def test_cancelled_close_can_be_retried_after_in_flight_fetch(fake_playwright):
    entered_navigation = asyncio.Event()
    finish_navigation = asyncio.Event()

    async def block_navigation(url: str, wait_until: str, timeout: int) -> None:
        entered_navigation.set()
        await finish_navigation.wait()

    manager, _ = fake_playwright
    browser = _FakeBrowser(on_goto=block_navigation)
    manager.playwright = _FakePlaywright(browser)
    manager.playwright.chromium = manager.playwright
    backend = BrowserFetch()
    fetch_task = asyncio.create_task(backend.fetch("https://example.com"))
    await asyncio.wait_for(entered_navigation.wait(), timeout=2)

    close_task = asyncio.create_task(backend.close())
    await asyncio.sleep(0)
    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task

    finish_navigation.set()
    await fetch_task
    await backend.close()

    assert browser.close_count == 1
    assert manager.playwright.stop_count == 1
