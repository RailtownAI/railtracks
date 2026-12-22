#!/usr/bin/env python3

"""
railtracks - A Python development server with JSON API
Usage: railtracks [command]

Commands:
  init    Initialize railtracks environment (setup directories, download UI)
  viz     Start the railtracks development server

- Checks to see if there is a .railtracks directory
- If not, it creates one, with a .gitignore inside that keeps it out of git
- If there is a build directory, it runs the build command
- If there is a .railtracks directory, it starts the server

For testing purposes, you can add `alias railtracks="python railtracks.py"` to your .bashrc or .zshrc
"""

from __future__ import annotations

import errno
import http.client
import importlib.util
import os
import socket
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from colorama import Fore, Style

from railtracks.paths import ensure_gitignore, resolve_railtracks_home

from ._agents_md import CLAUDE_IMPORT, FileChange, MalformedBlockError, write_agents_md
from ._skillkit import (
    CLAUDE,
    CODEX,
    COPILOT,
    CURSOR,
    InstallTarget,
    Skill,
    discover_skills,
    install_skill_directory,
)
from .constants import (
    BETA_UI_URL_ENV,
    DEFAULT_PORT,
    LEGACY_PORT,
    UI_LINK_TAG,
    cli_directory,
    cli_name,
    legacy_ui_url,
    ui_url,
)
from .io import (
    _print_update_available,
    print_error,
    print_status,
    print_success,
    print_warning,
)

# ---------------------------------------------------------------------------
# Skill registry — derived from the bundled skill directories on disk
# ---------------------------------------------------------------------------

# The rich objects are the source of truth for everything about a bundled skill;
# `SKILLS` is the lighter meta view used for help output and lookups. Both are
# populated on first use by `_load_skills`.
SKILL_REGISTRY: dict[str, Skill]
SKILLS: dict[str, dict]

# Tool name -> where and how its skills install. Also the source of the tool list.
_TOOL_TARGETS: dict[str, InstallTarget] = {
    "claude": CLAUDE,
    "codex": CODEX,
    "copilot": COPILOT,
    "cursor": CURSOR,
}

SUPPORTED_TOOLS = tuple(_TOOL_TARGETS)


def _load_skills() -> None:
    """Discover the bundled skills into `SKILL_REGISTRY`/`SKILLS`, once, on first use.

    Deferred rather than run at import: `railtracks.cli.io` is pulled in by unrelated
    code paths (`rt.connect`, the visualizer), so scanning — and possibly raising on
    — every bundled `SKILL.md` at import time would take down callers that never
    touch skill management. This reaches only someone actually running `railtracks add`.
    """
    if "SKILL_REGISTRY" in globals():
        return
    registry = discover_skills()
    globals()["SKILL_REGISTRY"] = registry
    globals()["SKILLS"] = {name: skill.as_meta() for name, skill in registry.items()}


def _registry() -> dict[str, Skill]:
    """The bundled skills as `Skill` objects, discovering them on first use."""
    _load_skills()
    return globals()["SKILL_REGISTRY"]


def _skills() -> dict[str, dict]:
    """The bundled skills as the lighter meta view, discovering them on first use."""
    _load_skills()
    return globals()["SKILLS"]


def __getattr__(name: str):
    """Lazy exports: the skill registry (deferred discovery) and visual-only server bits."""
    if name in ("SKILL_REGISTRY", "SKILLS"):
        _load_skills()
        return globals()[name]
    if name == "app":
        from . import viz_server

        return viz_server.app
    if name == "RailtracksServer":
        from .viz_server import RailtracksServer

        return RailtracksServer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_script_directory():
    """Get the directory where this script is located"""
    return Path(__file__).parent.absolute()


def _visual_dependencies_available() -> bool:
    return (
        importlib.util.find_spec("fastapi") is not None
        and importlib.util.find_spec("uvicorn") is not None
    )


def _warn_if_visual_deps_missing() -> None:
    if _visual_dependencies_available():
        return
    print_warning(
        "The visualizer (railtracks viz) requires extra dependencies. "
        "Install with: pip install 'railtracks[visual]'."
    )


def is_port_in_use(port):
    """Check if a port is already in use on any address `localhost` resolves to"""
    addresses = socket.getaddrinfo("localhost", None, type=socket.SOCK_STREAM)
    for family, kind, _, _, (host, _, *scope) in addresses:
        try:
            # Binding to localhost can succeed while another app listens on every
            # address, which would hide that app. So see if anything answers first.
            with socket.socket(family, kind) as sock:
                sock.settimeout(0.2)
                if sock.connect_ex((host, port, *scope)) == 0:
                    return True
            with socket.socket(family, kind) as sock:
                # Matches how the server binds, so a port it just released counts as free.
                if os.name == "posix":
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((host, port, *scope))
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                return True
    return False


def _serves_shared_ui(port: int) -> bool:
    """Whether the UI on this local port can show another server's data."""
    # Without the empty handler, an `http_proxy` setting also applies to localhost.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://localhost:{port}/", timeout=2) as response:
            page = response.read(64 * 1024)
    except (OSError, http.client.HTTPException):
        return False
    return UI_LINK_TAG.encode() in page


def _find_ui(port: int, legacy: bool) -> tuple[int, bool]:
    """Pick the port of the UI that shows the data on `port`.

    Every project shares the UI on `DEFAULT_PORT`. The legacy UI can only show the
    server it came from, so it stays on the data's own port.

    Returns:
        The UI's port, and whether another process already serves it.
    """
    if legacy or port == DEFAULT_PORT:
        return port, False
    if not is_port_in_use(DEFAULT_PORT):
        return DEFAULT_PORT, False
    if _serves_shared_ui(DEFAULT_PORT):
        return DEFAULT_PORT, True

    print_warning(
        f"Port {DEFAULT_PORT} is taken by another app or an older railtracks UI, so "
        f"this project gets its own UI on port {port}. To share an older railtracks "
        f"UI, run `{cli_name} update` in its project first."
    )
    return port, False


def create_railtracks_dir():
    """Create .railtracks directory if it doesn't exist and keep it out of git"""
    railtracks_dir = resolve_railtracks_home()
    if not railtracks_dir.exists():
        print_status(f"Creating {cli_directory} directory...")
        railtracks_dir.mkdir(parents=True, exist_ok=True)
        print_success(f"Created {railtracks_dir}")
    else:
        print_status(f"Using existing {railtracks_dir}")

    if ensure_gitignore(railtracks_dir):
        print_success(f"Added a .gitignore inside {cli_directory} so git skips it")


def _ui_subdir(legacy: bool) -> str:
    return "ui" if legacy else "beta-ui"


def _ui_url(legacy: bool) -> str:
    if legacy:
        return legacy_ui_url
    return os.environ.get(BETA_UI_URL_ENV, ui_url)


def _ui_version_filename(legacy: bool) -> str:
    return ".ui_version" if legacy else ".beta_ui_version"


def _ui_label(legacy: bool) -> str:
    return "legacy UI" if legacy else "UI"


def get_stored_ui_version(legacy: bool = False):
    """Get the stored UI version (ETag) from disk"""
    version_file = resolve_railtracks_home() / _ui_version_filename(legacy)
    try:
        if version_file.exists():
            return version_file.read_text().strip()
    except Exception:
        pass
    return None


def save_ui_version(version: str, legacy: bool = False):
    """Save the UI version (ETag) to disk"""
    version_file = resolve_railtracks_home() / _ui_version_filename(legacy)
    try:
        version_file.write_text(version)
    except Exception:
        pass


def get_remote_ui_version(legacy: bool = False):
    """Get the remote UI version (ETag or Last-Modified) via HEAD request"""
    url = _ui_url(legacy)
    if not url:
        return None
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.headers.get("ETag") or response.headers.get("Last-Modified")
    except Exception:
        return None


def check_for_ui_update(legacy: bool = False):
    """Check if there's an updated UI available and notify the user"""
    stored = get_stored_ui_version(legacy)
    if stored is None:
        return
    remote = get_remote_ui_version(legacy)
    if remote is not None and remote != stored:
        _print_update_available(legacy)


def download_and_extract_ui(legacy: bool = False):
    """Download the latest frontend UI and extract it to .railtracks/beta-ui or ui"""
    url = _ui_url(legacy)
    label = _ui_label(legacy)
    if not url:
        print_error(
            f"No download URL configured for the {label}. "
            f"Set {BETA_UI_URL_ENV} to a UI zip URL, or stage a build in "
            f"{resolve_railtracks_home() / _ui_subdir(legacy)}."
        )
        sys.exit(1)

    ui_dir = resolve_railtracks_home() / _ui_subdir(legacy)

    print_status(f"Downloading latest {label}...")

    temp_zip_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as temp_file:
            temp_zip_path = temp_file.name

        print_status(f"Downloading from: {url}")
        ui_version = None
        with urllib.request.urlopen(url) as response:
            ui_version = response.headers.get("ETag") or response.headers.get(
                "Last-Modified"
            )
            with open(temp_zip_path, "wb") as f:
                f.write(response.read())

        ui_dir.mkdir(parents=True, exist_ok=True)

        print_status(f"Extracting {label} files...")
        with zipfile.ZipFile(temp_zip_path, "r") as zip_ref:
            zip_ref.extractall(ui_dir)

        if ui_version:
            save_ui_version(ui_version, legacy)

        print_success(f"{label} downloaded and extracted successfully")
        print_status(f"{label} files available in: {ui_dir}")
        _warn_if_visual_deps_missing()

    except urllib.error.URLError as e:
        print_error(f"Failed to download {label}: {e}")
        print_error("Please check your internet connection and try again")
        sys.exit(1)
    except zipfile.BadZipFile as e:
        print_error(f"Failed to extract {label} zip file: {e}")
        print_error("The downloaded file may be corrupted")
        sys.exit(1)
    except Exception as e:
        print_error(f"Unexpected error during {label} download/extraction: {e}")
        sys.exit(1)
    finally:
        if temp_zip_path and os.path.exists(temp_zip_path):
            os.unlink(temp_zip_path)


def init_railtracks():
    """Initialize the railtracks environment"""
    print_status("Initializing railtracks environment...")

    create_railtracks_dir()

    download_and_extract_ui()

    print_success("railtracks initialization completed!")
    print_status("You can now run 'railtracks viz' to start the server")


def update_railtracks(legacy: bool = False):
    """Update the frontend UI to the latest version"""
    label = _ui_label(legacy)
    print_status(f"Updating the {label} to the latest version...")
    download_and_extract_ui(legacy=legacy)
    print_success(f"{label} updated successfully!")


# ---------------------------------------------------------------------------
# `railtracks add` command
# ---------------------------------------------------------------------------


def add_skill(spec: str, force: bool = False) -> list[Path] | None:
    """Parse <tool>:<skill-name|all> and install skills for the given AI coding tool.

    Returns the files written for a single-skill install; returns None for a bulk
    `all` install.
    """
    skills = _skills()

    if ":" not in spec:
        print_error(
            f"Invalid format '{spec}'. Expected '<tool>:<skill>', e.g. 'claude:agent-builder'."
        )
        print_status(f"Supported tools: {', '.join(SUPPORTED_TOOLS)}")
        print_status(f"Available skills: {', '.join(skills)}")
        sys.exit(1)

    tool, skill_name = spec.split(":", 1)
    tool = tool.lower()

    if tool not in _TOOL_TARGETS:
        print_error(
            f"Unknown tool '{tool}'. Supported tools: {', '.join(SUPPORTED_TOOLS)}"
        )
        sys.exit(1)
    target = _TOOL_TARGETS[tool]

    if skill_name != "all" and skill_name not in skills:
        print_error(
            f"Unknown skill '{skill_name}'. Available skills: {', '.join(skills)}"
        )
        sys.exit(1)

    registry = _registry()
    if skill_name != "all":
        return install_skill_directory(registry[skill_name], target, force)

    # Bulk install: every bundled skill for this tool. An installer exits 0 when the
    # user declines an overwrite; treat that as a skip and continue. Any other exit is
    # a real failure and propagates, stopping the run.
    installed = skipped = 0
    for name in skills:
        if name not in registry:
            print_error(
                f"Unknown skill '{name}'. Available skills: {', '.join(skills)}"
            )
            sys.exit(1)
        try:
            install_skill_directory(registry[name], target, force)
        except SystemExit as exc:
            if exc.code != 0:
                raise
            skipped += 1
            print_status(f"Skipped '{name}'; continuing with remaining skills.")
        else:
            installed += 1

    print_status(f"Finished: {installed} installed, {skipped} skipped.")
    return None


def list_skills() -> None:
    """Print the bundled skills and the assistants they can be installed for."""
    rst = Style.RESET_ALL
    bold = Style.BRIGHT
    dim = Style.DIM
    cyan = Fore.CYAN
    green = Fore.GREEN

    print()
    print(f"  {bold}Available skills:{rst}")
    print()
    for skill_name, meta in _skills().items():
        print(f"  {cyan}{bold}{skill_name}{rst}  {dim}{meta['argument_hint']}{rst}")
        print(f"    {meta['description']}")
        print()
    print(f"  {bold}Supported tools:{rst}  {', '.join(SUPPORTED_TOOLS)}")
    print()
    print(f"  {dim}Install with:{rst}  {green}{cli_name} add <tool>:<skill>{rst}")
    print(f"  {dim}Install all:{rst}   {green}{cli_name} add <tool>:all{rst}")
    print()


# ---------------------------------------------------------------------------
# `railtracks agents-md` command
# ---------------------------------------------------------------------------


def run_agents_md(args: list[str]) -> None:
    """Write the managed Railtracks block into `AGENTS.md` and import it from `CLAUDE.md`."""
    if args:
        print_error(f"Unexpected argument(s): {' '.join(args)}")
        print_status(f"Usage: {cli_name} agents-md")
        sys.exit(1)
    try:
        changes = write_agents_md(Path.cwd())
    except MalformedBlockError as e:
        print_error(repr(e))
        print_status("Fix or remove the markers in AGENTS.md, then rerun.")
        sys.exit(1)
    for path, change in changes:
        message = f"{change.value} {path.name}"
        if path.name == "CLAUDE.md" and change is FileChange.CREATED:
            message = f"Created CLAUDE.md with an {CLAUDE_IMPORT} import"
        elif path.name == "CLAUDE.md" and change is FileChange.UPDATED:
            message = f"Added an {CLAUDE_IMPORT} import to CLAUDE.md"
        print_success(message)


def _print_help():
    """Print styled help output."""
    rst = Style.RESET_ALL
    bold = Style.BRIGHT
    dim = Style.DIM
    cyan = Fore.CYAN
    green = Fore.GREEN
    yellow = Fore.YELLOW

    def cmd(name, description):
        return f"  {cyan}{bold}{name:<10}{rst}  {description}"

    def example(invocation, comment):
        return f"  {green}{invocation}{rst}  {dim}# {comment}{rst}"

    print()
    print(f"  {cyan}{bold}{cli_name}{rst}  {dim}— AI agent framework{rst}")
    print()
    print(f"  {bold}Usage:{rst}  {cli_name} {yellow}<command>{rst}")
    print()
    print(f"  {bold}Commands:{rst}")
    print(
        cmd(
            "init",
            f"Initialize {cli_name} environment (setup directories, download the visualizer UI)",
        )
    )
    print(
        cmd(
            "update",
            f"Update the visualizer UI  {dim}(--legacy updates the legacy UI){rst}",
        )
    )
    print(
        cmd(
            "viz",
            f"Start the visualizer on port {DEFAULT_PORT}  {dim}(--port N moves this project's data to port N, --legacy serves the legacy UI on {LEGACY_PORT}, --debug enables per-request query logging){rst}",
        )
    )
    print(
        cmd(
            "add",
            f"Install AI coding assistant skills  {dim}(<tool>:all for all skills; --list to see them){rst}",
        )
    )
    print(
        cmd(
            "agents-md",
            f"Write Railtracks rules into AGENTS.md  {dim}(and import it from CLAUDE.md){rst}",
        )
    )
    print()
    print(f"  {bold}Examples:{rst}")
    print(example(f"{cli_name} init", "Initialize visualizer environment"))
    print(example(f"{cli_name} viz", "Start visualizer web app"))
    print(
        example(
            f"{cli_name} add claude:agent-builder",
            "Install agent-builder skill for Claude Code",
        )
    )
    print(
        example(
            f"{cli_name} add claude:all",
            "Install all bundled skills for Claude Code",
        )
    )
    print(
        example(
            f"{cli_name} add codex:agent-builder",
            "Install agent-builder skill for Codex",
        )
    )
    print(
        example(
            f"{cli_name} add copilot:agent-builder",
            "Install agent-builder skill for GitHub Copilot",
        )
    )
    print(
        example(
            f"{cli_name} add cursor:agent-builder",
            "Install agent-builder skill for Cursor",
        )
    )
    print(
        example(
            f"{cli_name} add --list",
            "List every bundled skill and supported tool",
        )
    )
    print(
        example(
            f"{cli_name} agents-md",
            "Add always-on Railtracks rules for coding agents",
        )
    )
    print()


def _exit_visual_deps_missing() -> None:
    print_error("The visualizer requires optional dependencies.")
    print_status("Install with: pip install 'railtracks[visual]'")
    sys.exit(1)


def _run_add(args: list[str]) -> None:
    """Handle `railtracks add`: list bundled skills, or install one or all."""
    if any(a in ("--list", "-l") for a in args):
        list_skills()
        return

    force = "--force" in args
    args = [a for a in args if a != "--force"]

    if not args or args[0].startswith("-"):
        print_error(
            "Usage: railtracks add [--force] <tool>:<skill> | railtracks add --list"
        )
        print_status(f"Supported tools: {', '.join(SUPPORTED_TOOLS)}")
        print_status(f"Available skills: {', '.join(_skills())}")
        sys.exit(1)

    add_skill(args[0], force=force)


def _parse_legacy(command: str, flags: list[str]) -> bool:
    """Whether the flags pick the legacy UI. `--beta` is accepted but does nothing."""
    legacy = "--legacy" in flags
    if "--beta" in flags:
        if legacy:
            print_error("`--beta` and `--legacy` can't be used together.")
            sys.exit(1)
        print_status(
            f"`--beta` is no longer needed: `{cli_name} {command}` does the same."
        )
    return legacy


def _parse_port(flags: list[str], default: int) -> int:
    """Read `--port N` or `--port=N` from the flags, exiting on an invalid port."""
    value = None
    for i, flag in enumerate(flags):
        if flag == "--port":
            value = flags[i + 1] if i + 1 < len(flags) else ""
        elif flag.startswith("--port="):
            value = flag.removeprefix("--port=")

    if value is None:
        return default
    if not (value.isdecimal() and 1 <= int(value) <= 65535):
        got = f", got {value!r}" if value else ""
        print_error(f"`--port` needs an integer from 1 to 65535{got}.")
        sys.exit(1)
    return int(value)


def _run_viz(flags: list[str]) -> None:
    """Handle `railtracks viz`: serve this project's data, and the UI if none is running."""
    if not _visual_dependencies_available():
        _exit_visual_deps_missing()

    legacy = _parse_legacy("viz", flags)
    debug = "--debug" in flags
    port = _parse_port(flags, default=LEGACY_PORT if legacy else DEFAULT_PORT)
    ui_subdir = _ui_subdir(legacy)

    if is_port_in_use(port):
        print_error(
            f"Port {port} is in use. Stop the other server, or pass `--port` "
            "to use another one."
        )
        sys.exit(1)

    ui_port, ui_running = _find_ui(port, legacy)

    from .viz_api._logging import set_debug
    from .viz_server import RailtracksServer

    set_debug(debug)
    create_railtracks_dir()

    if not ui_running:
        ui_index = resolve_railtracks_home() / ui_subdir / "index.html"
        if not ui_index.exists():
            print_status(f"{_ui_label(legacy)} not found — downloading...")
            download_and_extract_ui(legacy=legacy)

        update_thread = threading.Thread(
            target=check_for_ui_update, args=(legacy,), daemon=True
        )
        update_thread.start()

    server = RailtracksServer(
        port=port,
        ui_subdir=ui_subdir,
        legacy=legacy,
        ui_port=ui_port,
        ui_running=ui_running,
    )
    server.start()


def main():
    """Main function"""
    if len(sys.argv) < 2:
        _print_help()
        sys.exit(1)

    command = sys.argv[1]

    flags = sys.argv[2:]

    if command == "init":
        init_railtracks()
    elif command == "update":
        update_railtracks(legacy=_parse_legacy(command, flags))
    elif command == "viz":
        _run_viz(flags)
    elif command == "add":
        _run_add(sys.argv[2:])
    elif command == "agents-md":
        run_agents_md(sys.argv[2:])
    else:
        print(f"{Fore.RED}Unknown command: {command}{Style.RESET_ALL}")
        print(
            f"{Style.DIM}Available commands: init, update, viz, add, agents-md{Style.RESET_ALL}"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
