"""FastAPI + uvicorn visualizer server (requires railtracks[visual])."""

import errno
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlencode

import uvicorn
from fastapi import FastAPI, Request
from fastapi import Path as PathParam
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from railtracks.paths import resolve_railtracks_home

from .constants import DEFAULT_PORT
from .io import print_error, print_status, print_success, print_warning
from .viz_api import router as viz_api_router
from .viz_api._logging import debug_event, exception_event, is_debug

app = FastAPI(
    title="railtracks visualizer API",
    description=(
        "HTTP surface behind the railtracks visualizer.\n\n"
        "**v1 (stable)** — file-based JSON endpoints on the bare `/api/…` "
        "paths. Serves the legacy visualizer (`railtracks viz --legacy`).\n\n"
        "**v2 (beta)** — event-stream endpoints backed by DuckDB on "
        "`/api/v2/…`. Under active development; shapes may change."
    ),
    openapi_tags=[
        {
            "name": "sessions",
            "description": "Session listing, per-session detail, and graph.",
        },
        {
            "name": "llm-traces",
            "description": "One row per LLM round trip, across sessions.",
        },
        {
            "name": "events",
            "description": "Raw event log — one row per event in the stream.",
        },
        {
            "name": "middleware",
            "description": "Middleware roll-ups, outcomes, and filter options.",
        },
        {
            "name": "v1 (stable)",
            "description": "Frozen file-based endpoints the legacy UI depends on.",
        },
    ],
)
# The standalone browser and packaged Electron builds are same-origin. Local
# development servers may use another port, so permit HTTP origins only when
# their host is an explicit loopback name/address. In particular, never reflect
# arbitrary web origins: traces can contain prompts, tool output, and secrets.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^http://(?:localhost|127\.0\.0\.1)(?::\d{1,5})?$",
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_v2_request(request: Request, call_next):
    """Log one structured completion record for every v2 API request."""
    if not request.url.path.startswith("/api/v2"):
        return await call_next(request)

    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        exception_event(
            "request_failed",
            "Unhandled visualizer request failure",
            method=request.method,
            path=request.url.path,
        )
        raise

    debug_event(
        "request_completed",
        method=request.method,
        path=request.url.path,
        query_params=list(request.query_params.multi_items()),
        status_code=response.status_code,
        duration_ms=round((time.perf_counter() - started) * 1000, 3),
    )
    return response


# The v2 event-stream API, under its own `/api/v2` prefix so it sits beside the
# frozen v1 endpoints below rather than shadowing them. Included here, before the
# catch-all at the bottom of this file, because FastAPI matches in registration
# order and `/{full_path:path}` matches every remaining path — a router included
# after it would never be reached.
app.include_router(viz_api_router)

#: Which UI subdir under the railtracks home the catch-all serves from. The
#: default is the v2 UI in ``beta-ui/``; ``RailtracksServer(ui_subdir="ui")``
#: swaps in the legacy one before ``server.run()`` fires.
_UI_SUBDIR: str = "beta-ui"

#: The port the UI is on. When the data has its own port, that one redirects here
#: instead of serving a second UI. ``None`` serves the UI on every port.
_UI_PORT: int | None = None

# v1 session files are keyed by UUID-like identifiers. Keep legacy alphanumeric
# ids working, but reject path separators and glob metacharacters before the
# value reaches the filesystem.
_SESSION_GUID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$"

# Containment is checked in the ``normalized path + startswith base + sep`` shape
# that matches CodeQL's ``py/path-injection`` GOOD example. It is a genuine
# runtime guard against symlink escape and ``..`` segments; the two v1 endpoints
# below still light up ``py/path-injection`` at scan time because their design —
# read a file whose name comes from URL input — is what the query is designed
# to flag. The guard here is what the tests in ``tests/unit_tests/cli/test_cli.py``
# cover; the CodeQL false positives are tracked separately for dismissal.


def get_railtracks_dir() -> Path:
    """Get the .railtracks directory path"""
    return resolve_railtracks_home()


def get_data_dir(subdir: str) -> Path:
    """Get a data subdirectory path (e.g. evaluations, sessions)"""
    return get_railtracks_dir() / "data" / subdir


@app.get("/api/evaluations", tags=["v1 (stable)"])
async def get_evaluations():
    """Get all evaluation JSON files from .railtracks/data/evaluations/"""
    evaluations_dir = get_data_dir("evaluations")
    evaluations = []

    if evaluations_dir.exists():
        for file_path in evaluations_dir.glob("*.json"):
            try:
                with open(file_path, encoding="utf-8") as f:
                    content = json.load(f)
                    evaluations.append(content)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
                print_error(f"Error reading evaluation file {file_path.name}: {e}")

    return JSONResponse(content=evaluations)


# The v1 API, file-based and frozen.
#
# These stay exactly where they are, on the bare `/api/...` paths, because the
# legacy visualizer build (`railtracks viz --legacy`) is what calls them and it
# cannot be changed. The UI an ordinary `railtracks viz` serves calls v2, which
# lives under `/api/v2` instead. That keeps the legacy client working untouched
# and makes "which API am I talking to" answerable from the URL alone.
#
# The two shapes are genuinely different, not versions of one thing: v1 returns a
# `runs` array per session with no rolled-up `status`, and feeding it to the v2
# SPA crashes it on the first missing field. Serving both is what lets that
# difference be harmless.


@app.get("/api/sessions", tags=["v1 (stable)"])
async def get_sessions():
    """Get all session JSON files from .railtracks/data/sessions/ (v1)"""
    sessions_dir = get_data_dir("sessions")
    sessions = []

    if sessions_dir.exists():
        for file_path in sessions_dir.glob("*.json"):
            try:
                with open(file_path, encoding="utf-8") as f:
                    content = json.load(f)
                    sessions.append(content)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
                print_error(f"Error reading session file {file_path.name}: {e}")

    return JSONResponse(content=sessions)


def _find_session_file(sessions_dir: Path, guid: str) -> Path | None:
    """Return the JSON file for ``guid`` under ``sessions_dir``, or ``None``.

    The stable writer produces either ``{guid}.json`` or, when the flow has a
    name, ``{flow_name}_{guid}.json``. Both are looked up here; the resolved
    path is contained-checked against ``sessions_dir`` before it is returned,
    so a symlink escape or a ``..`` segment is treated as "not found" rather
    than raising.

    Split out of :func:`get_session` for readability, and so the containment
    check is stated once per lookup rather than duplicated inline.
    """
    sessions_prefix = str(sessions_dir) + os.sep

    try:
        direct_file = (sessions_dir / f"{guid}.json").resolve()
    except (OSError, RuntimeError, ValueError):
        direct_file = None
    if (
        direct_file is not None
        and str(direct_file).startswith(sessions_prefix)
        and direct_file.is_file()
    ):
        return direct_file

    # Enumerate the directory and compare names, so no user input is
    # interpolated into a glob expression.
    expected_suffix = f"_{guid}.json"
    for candidate in sessions_dir.glob("*.json"):
        if not candidate.name.endswith(expected_suffix):
            continue
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if not str(resolved).startswith(sessions_prefix):
            continue
        if resolved.is_file():
            return resolved

    return None


@app.get("/api/sessions/{guid}", tags=["v1 (stable)"])
async def get_session(
    guid: str = PathParam(..., pattern=_SESSION_GUID_PATTERN),
):
    """Get a specific session JSON file by GUID from .railtracks/data/sessions/ (v1)"""
    sessions_dir = get_data_dir("sessions").resolve()
    file_path = _find_session_file(sessions_dir, guid)
    if file_path is None:
        return JSONResponse(content={"error": "Session not found"}, status_code=404)

    try:
        with open(file_path, encoding="utf-8") as f:
            content = json.load(f)
        return JSONResponse(content=content)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print_error(f"Invalid JSON in {file_path.name}: {e}")
        return JSONResponse(content={"error": "Invalid JSON"}, status_code=400)
    except Exception as e:
        print_error(f"Error reading session file {file_path.name}: {e}")
        return JSONResponse(content={"error": "Internal Server Error"}, status_code=500)


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_ui_or_404(full_path: str, request: Request):
    """Serve UI files with SPA routing fallback (catch-all route)"""
    if full_path.startswith("api/"):
        return JSONResponse(content={"error": "Not Found"}, status_code=404)

    # The port the request arrived on, not the one its `Host` header claims.
    port = request.scope["server"][1]
    if _UI_PORT is not None and port != _UI_PORT:
        if full_path:
            return JSONResponse(content={"error": "Not Found"}, status_code=404)
        return RedirectResponse(_ui_link(_UI_PORT, port))

    ui_dir = (get_railtracks_dir() / _UI_SUBDIR).resolve()

    if not full_path:
        index_file = ui_dir / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        return JSONResponse(content={"error": "File not found"}, status_code=404)

    ui_prefix = str(ui_dir) + os.sep
    try:
        ui_file = (ui_dir / full_path).resolve()
    except (OSError, RuntimeError, ValueError):
        return JSONResponse(content={"error": "Not Found"}, status_code=404)
    if not str(ui_file).startswith(ui_prefix):
        # Reject ``..`` segments and symlinks that resolve outside the selected
        # UI bundle. The visualizer may run beside secrets such as ``.env``.
        return JSONResponse(content={"error": "Not Found"}, status_code=404)

    if ui_file.exists() and ui_file.is_file():
        return FileResponse(str(ui_file))
    index_file = ui_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse(content={"error": "File not found"}, status_code=404)


def _ui_link(ui_port: int, data_port: int) -> str:
    """The address that opens the UI on the data this project serves."""
    if ui_port == data_port:
        # A forwarded port changes the page's address, so don't name one here.
        return f"http://localhost:{ui_port}/?source=self"
    source = {
        "source": f"http://localhost:{data_port}",
        "name": get_railtracks_dir().parent.name,
    }
    return f"http://localhost:{ui_port}/?{urlencode(source, safe=':/')}"


def _listen(port: int) -> list[socket.socket]:
    """Listen on the port at every address `localhost` resolves to."""
    sockets = []
    # Two `localhost` lines in /etc/hosts can return the same address twice.
    for family, _, _, _, address in dict.fromkeys(
        socket.getaddrinfo("localhost", port, type=socket.SOCK_STREAM)
    ):
        try:
            sockets.append(socket.create_server(address, family=family))
        except OSError as e:
            # `localhost` can resolve to ::1 on a machine that has IPv6 turned off.
            if e.errno not in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL):
                raise
    return sockets


class RailtracksServer:
    """Serves a project's data, and the UI unless another process already does.

    Args:
        port: The port of the project's data.
        ui_subdir: The folder under the railtracks home that holds the UI.
        legacy: Whether that UI is the legacy one.
        ui_port: The port of the UI. Defaults to `port`.
        ui_running: Whether another process already serves the UI on `ui_port`.
    """

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        ui_subdir: str = "beta-ui",
        legacy: bool = False,
        ui_port: int | None = None,
        ui_running: bool = False,
    ):
        self.port = port
        self.ui_subdir = ui_subdir
        self.legacy = legacy
        self.ui_port = port if ui_port is None else ui_port
        self.ui_running = ui_running
        self.running = False
        self.config = None

    def _open_sockets(self) -> list[socket.socket] | None:
        """Listen on both ports, or return `None` when uvicorn can open the only one."""
        if self.ui_running or self.ui_port == self.port:
            return None
        try:
            return _listen(self.port) + _listen(self.ui_port)
        except OSError as e:
            print_error(
                f"Could not listen on ports {self.port} and {self.ui_port}: {e!r}"
            )
            sys.exit(1)

    def start(self):
        """Start the FastAPI server"""
        global _UI_SUBDIR, _UI_PORT
        _UI_SUBDIR = self.ui_subdir
        _UI_PORT = self.ui_port
        self.running = True

        sockets = self._open_sockets()

        print_success(f"🚀 railtracks server running at http://localhost:{self.port}")
        if self.ui_port != self.port:
            already = " (already running)" if self.ui_running else ""
            print_status(f"🖥️  UI: http://localhost:{self.ui_port}{already}")
        if not self.ui_running:
            print_status(
                f"📁 Serving files from: {get_railtracks_dir() / self.ui_subdir}"
            )
        print_status(f"📖 Interactive API docs: http://localhost:{self.port}/docs")

        if is_debug():
            print_status("📋 API endpoints:")
            print_status("   GET  /api/evaluations - Get all evaluation JSON files")
            print_status("   v1 (stable, file-based):")
            print_status("   GET  /api/sessions - Get all session JSON files")
            print_status(
                "   GET  /api/sessions/{guid} - Get a specific session by GUID"
            )
            print_status("   v2 (beta, event-stream):")
            for route in viz_api_router.routes:
                path = getattr(route, "path", None)
                if path:
                    print_status(f"   GET  {path}")

        print_status("Press Ctrl+C to stop the server")

        if not self.legacy:
            print_warning(
                "⚠️  Beta mode — this UI and the /api/v2 endpoints are under active "
                "development. Shapes, filter params and response fields may change "
                "between releases without warning. Use `railtracks viz --legacy` "
                "for a version that doesn't change."
            )

        def open_browser():
            time.sleep(1)
            url = (
                f"http://localhost:{self.port}"
                if self.legacy
                else _ui_link(self.ui_port, self.port)
            )
            print_status(f"Opening browser to {url}")
            try:
                webbrowser.open(url)
            except Exception as e:
                print_warning(f"Could not open browser automatically: {e}")
                print_status(f"Please manually open: {url}")

        browser_thread = threading.Thread(target=open_browser)
        browser_thread.daemon = True
        browser_thread.start()

        try:
            config = uvicorn.Config(
                app,
                host="localhost",
                port=self.port,
                log_level="info",
                access_log=False,
            )
            server = uvicorn.Server(config)
            self.config = config
            server.run(sockets=sockets)
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        """Stop the server and cleanup"""
        if self.running:
            print_status("Shutting down railtracks...")
            self.running = False

            print_success("railtracks stopped.")
