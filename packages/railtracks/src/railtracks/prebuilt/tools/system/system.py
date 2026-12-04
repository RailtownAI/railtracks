from __future__ import annotations

import math
import os
import shlex
from collections.abc import Iterable
from pathlib import Path

import railtracks as rt
from railtracks.built_nodes.function.base import RTFunction
from railtracks.utils.logging.create import get_rt_logger

from .._base import ToolSet
from .local import LocalSystemBackend
from .models import SystemResult
from .protocol import SystemBackend

logger = get_rt_logger(__name__)


def _program_key(program: str) -> str:
    name = Path(program).name
    if os.name != "nt":
        return name

    name = name.casefold()
    path_ext = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    for extension in path_ext.split(";"):
        extension = extension.strip().casefold()
        if extension and name.endswith(extension):
            return name[: -len(extension)]
    return name


def _validate_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout must be a finite, positive number of seconds.")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite, positive number of seconds.")
    return float(timeout)


class SystemToolSet(ToolSet):
    """Run one-shot commands with explicit, bounded execution policy.

    This tool gives an LLM the ability to execute programs. It is not a
    sandbox: allowed programs retain all permissions of the harness process.
    Use a narrow allow-list and an isolated backend for untrusted commands.

    Args:
        cwd: Working directory for every command. Defaults to the current
            directory when the toolset is constructed.
        allow: Executable names that may be run. ``None`` disables the
            allow-list only when ``unrestricted=True`` is also supplied.
        timeout: Default per-command timeout in seconds. It cannot be disabled.
        max_chars: Maximum number of original characters retained from each of
            stdout and stderr, split between the head and tail. The truncation
            notice is additional.
        unrestricted: Explicit acknowledgement required with ``allow=None``.
        backend: Execution environment. Defaults to ``LocalSystemBackend``.
    """

    def __init__(
        self,
        *,
        cwd: str | Path | None = None,
        allow: Iterable[str] | None = None,
        timeout: float = 60.0,
        max_chars: int = 10_000,
        unrestricted: bool = False,
        backend: SystemBackend | None = None,
    ) -> None:
        if allow is None and not unrestricted:
            raise ValueError(
                "allow=None requires unrestricted=True. Prefer an explicit "
                "executable allow-list."
            )
        if isinstance(allow, str):
            raise TypeError(
                "allow must be an iterable of executable names, not a string."
            )
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or max_chars <= 0
        ):
            raise ValueError("max_chars must be a positive integer.")

        names = None if allow is None else tuple(allow)
        allowed_names = None
        if names is not None:
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError("Every allow-list entry must be a non-empty string.")
            allowed_names = frozenset(_program_key(name) for name in names)

        self.cwd = str((Path(cwd) if cwd is not None else Path.cwd()).resolve())
        self.allow = names
        self.timeout = _validate_timeout(timeout)
        self.max_chars = max_chars
        self.unrestricted = unrestricted
        self.backend = backend if backend is not None else LocalSystemBackend()
        self._allowed_names = allowed_names

    @staticmethod
    def _format_result(result: SystemResult) -> str:
        exit_code = result.exit_code if result.exit_code is not None else "unavailable"
        lines = [f"Exit code: {exit_code}"]
        if result.timed_out:
            lines.append("Timed out: true")
        if result.error:
            lines.append(f"Error: {result.error}")
        lines.extend(
            [
                "",
                "Stdout:",
                result.stdout or "<empty>",
                "",
                "Stderr:",
                result.stderr or "<empty>",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _failure(message: str) -> str:
        return SystemToolSet._format_result(SystemResult(error=message))

    async def run(self, command: str, timeout: float | None = None) -> str:
        """Execute one command without a shell and return its captured output.

        Shell operators such as pipes, redirects, and ``;`` are not interpreted.
        Quote arguments containing spaces using normal shell-style quoting.

        Args:
            command: Command and arguments, for example ``"pytest -q"``.
            timeout: Optional positive override for the configured timeout.

        Returns:
            A readable block containing the exit code, timeout or launch errors,
            and independently bounded stdout and stderr sections.
        """
        try:
            effective_timeout = (
                self.timeout if timeout is None else _validate_timeout(timeout)
            )
        except ValueError as exc:
            return self._failure(str(exc))

        try:
            arguments = shlex.split(command)
        except (AttributeError, ValueError) as exc:
            return self._failure(f"Invalid command: {exc}")
        if not arguments:
            return self._failure("Command cannot be empty.")

        try:
            resolved = await self.backend.resolve(arguments[0], cwd=self.cwd)
        except Exception as exc:
            logger.error(f"System executable resolution failed: {exc}")
            return self._failure(f"Could not resolve executable: {exc}")
        if resolved is None:
            return self._failure(f"Executable not found: {arguments[0]!r}.")

        resolved_name = _program_key(resolved)
        if self._allowed_names is not None and resolved_name not in self._allowed_names:
            return self._failure(
                f"Executable {Path(resolved).name!r} is not in the allow-list."
            )

        try:
            result = await self.backend.run(
                [resolved, *arguments[1:]],
                cwd=self.cwd,
                timeout=effective_timeout,
                max_chars=self.max_chars,
            )
        except Exception as exc:
            logger.error(f"System command execution failed for {resolved!r}: {exc}")
            return self._failure(f"Command execution failed: {exc}")
        return self._format_result(result)

    @classmethod
    def prompt(cls) -> str:
        return (
            "Use run(command) for one-shot builds, tests, formatters, and other "
            "commands that finish on their own. Commands run without a shell, so "
            "pipes, redirects, and shell expansions are unavailable. Check the "
            "exit code and both output sections. A non-zero exit code or a "
            "timeout means the command did not complete successfully. Do not "
            "attempt executables outside the configured allow-list."
        )

    def tool_set(self) -> list[RTFunction]:
        return [rt.function_node(self.run)]
