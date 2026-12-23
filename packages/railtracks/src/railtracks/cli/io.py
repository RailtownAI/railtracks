"""CLI terminal I/O helpers (stdlib + colorama only)."""

import os
import sys
from pathlib import Path

from colorama import Fore, Style

from .constants import cli_name


def _print(message: str) -> None:
    """Print a message, with a `?` for each character the output can't encode.

    On Windows, output sent to a file or a pipe usually can't encode emoji.
    """
    encoding = sys.stdout.encoding or "utf-8"
    print(message.encode(encoding, errors="replace").decode(encoding))


def print_status(message: str) -> None:
    _print(f"[{cli_name}] {message}")


def print_success(message: str) -> None:
    _print(f"[{cli_name}] {message}")


def _colorize(message: str, color: str) -> str:
    if os.environ.get("NO_COLOR") is not None or not sys.stdout.isatty():
        return message
    return f"{color}{message}{Style.RESET_ALL}"


def print_warning(message: str) -> None:
    _print(_colorize(f"[{cli_name}] {message}", Fore.YELLOW))


def print_error(message: str) -> None:
    _print(_colorize(f"[{cli_name}] {message}", Fore.RED))


def _print_update_available(legacy: bool = False) -> None:
    command = f"{cli_name} update{' --legacy' if legacy else ''}"
    print(
        f"{Fore.YELLOW}[{cli_name}] A newer UI is available! "
        f"Run '{command}' to upgrade.{Style.RESET_ALL}"
    )


def confirm_overwrite(path: Path) -> bool:
    """Prompt the user before overwriting `path`. Returns True to proceed."""
    try:
        answer = (
            input(f"[{cli_name}] '{path}' already exists. Overwrite? [y/N] ")
            .strip()
            .lower()
        )
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes")
