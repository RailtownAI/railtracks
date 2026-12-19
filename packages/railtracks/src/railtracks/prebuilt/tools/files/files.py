"""Prebuilt file access toolset for agents."""

from __future__ import annotations

import asyncio
from pathlib import Path
from weakref import WeakKeyDictionary

import railtracks as rt
from railtracks.built_nodes.function.base import RTFunction

from .._base import ToolSet
from .local import LocalFileBackend
from .protocol import FileBackend

_DEFAULT_MAX_CHARS = 20_000
_MAX_LINE_CHARS = 500
_MAX_SCAN_RESULTS = 500


def _cap_line(line: str) -> str:
    if len(line) <= _MAX_LINE_CHARS:
        return line
    return f"{line[:_MAX_LINE_CHARS]}... (+{len(line) - _MAX_LINE_CHARS} chars)"


def _take_within_chars(lines: list[str], max_chars: int) -> tuple[list[str], bool]:
    kept: list[str] = []
    used = 0
    for line in lines:
        cost = len(line) + (1 if kept else 0)
        if kept and used + cost > max_chars:
            return kept, True
        if not kept and len(line) > max_chars:
            return [line[:max_chars]], True
        kept.append(line)
        used += cost
    return kept, False


def _cap_lines(
    lines: list[str],
    max_chars: int,
    *,
    more_available: bool = False,
    suffix: str | None = None,
) -> str:
    kept, truncated = _take_within_chars(lines, max_chars)
    body = "\n".join(kept)
    if truncated or more_available:
        note = suffix or f"[truncated at {max_chars} chars]"
        return f"{body}\n\n{note}" if body else note
    return body


class FileToolSet(ToolSet):
    """Prebuilt file access tools for an agent (read, list, find, grep, write, edit).

    Warning:
        The default local backend runs with the permissions of the host Python
        process and is **not** a security sandbox. ``confine=True`` is only a
        lightweight guardrail against accidental path mistakes, and no files
        are hidden by default. For untrusted inputs or workspaces, gate calls
        with middleware (such as ``pre_verifier``) or inject an isolated
        container backend.

    Args:
        root: Base directory for the default :class:`LocalFileBackend`. Cannot
            be combined with ``backend``. Defaults to ``"."``.
        writable: When True (default), expose ``write_file`` and ``edit_file``
            alongside the read/search tools. Set to False for read-only agents.
        confine: Forwarded to :class:`LocalFileBackend` when ``backend`` is
            omitted. Rejects resolved paths outside ``root``.
        max_chars: Maximum characters returned by read, list, find, or grep
            calls before truncating. Defaults to ``20_000``.
        backend: Optional custom :class:`FileBackend` implementation. Cannot be
            combined with ``root``.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        writable: bool = True,
        confine: bool = True,
        max_chars: int = _DEFAULT_MAX_CHARS,
        backend: FileBackend | None = None,
    ) -> None:
        if backend is not None and root is not None:
            raise ValueError("Pass either 'root' or 'backend', not both.")
        self.backend: FileBackend = (
            backend
            if backend is not None
            else LocalFileBackend(root if root is not None else ".", confine=confine)
        )
        self.writable = writable
        self.max_chars = max_chars
        self._write_locks: WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Lock
        ] = WeakKeyDictionary()

    def _write_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._write_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._write_locks[loop] = lock
        return lock

    async def read_file(
        self,
        path: str,
        offset: int | None = None,
        limit: int | None = None,
    ) -> str:
        """Read a UTF-8 text file and return 1-based line-numbered content.

        Args:
            path: File path relative to the workspace root.
            offset: Optional 1-based line number to start reading from.
            limit: Optional maximum number of lines to return.
        """
        if offset is not None and offset < 1:
            raise ValueError("offset must be a 1-based positive integer.")
        if limit is not None and limit < 1:
            raise ValueError("limit must be a positive integer.")

        all_lines = (await self.backend.read_text(path)).splitlines()
        if not all_lines:
            return "(empty file)"

        start = offset or 1
        if start > len(all_lines):
            return f"No lines at or after offset {start} in '{path}'."

        end = (
            len(all_lines) if limit is None else min(len(all_lines), start - 1 + limit)
        )
        numbered = [
            f"{i}: {line}"
            for i, line in enumerate(all_lines[start - 1 : end], start=start)
        ]

        kept, truncated = _take_within_chars(numbered, self.max_chars)
        next_line = start + len(kept)
        body = "\n".join(kept)
        has_more = next_line <= len(all_lines)
        if truncated:
            hint = f"; pass offset={next_line} to continue" if has_more else ""
            return f"{body}\n\n[truncated at {self.max_chars} chars{hint}]"
        if has_more:
            return (
                f"{body}\n\n[more lines available; pass offset={next_line} to continue]"
            )
        return body

    async def write_file(self, path: str, content: str) -> str:
        """Create or overwrite a UTF-8 text file, creating missing parent directories.

        Args:
            path: File path to create or overwrite.
            content: Full UTF-8 text content to write.
        """
        async with self._write_lock():
            await self.backend.write_text(path, content)
        return f"Wrote {len(content.encode('utf-8'))} bytes to '{path}'."

    async def edit_file(
        self,
        path: str,
        old: str,
        new: str,
        replace_all: bool = False,
    ) -> str:
        """Replace exact text in an existing UTF-8 file.

        Args:
            path: Path to the file to edit.
            old: Exact non-empty substring to replace.
            new: Replacement substring.
            replace_all: Replace every occurrence instead of requiring a unique match.
        """
        if not old:
            raise ValueError("The 'old' text to replace must not be empty.")

        async with self._write_lock():
            text = await self.backend.read_text(path)
            target_old, target_new = old, new
            if target_old not in text and "\r\n" in text and "\r\n" not in target_old:
                target_old = target_old.replace("\n", "\r\n")
                target_new = target_new.replace("\n", "\r\n")

            count = text.count(target_old)
            if count == 0:
                raise ValueError(f"Target text was not found in '{path}'.")
            if count > 1 and not replace_all:
                raise ValueError(
                    f"Target text matched {count} times in '{path}'; "
                    "provide more context or set replace_all=True."
                )

            updated = (
                text.replace(target_old, target_new)
                if replace_all
                else text.replace(target_old, target_new, 1)
            )
            await self.backend.write_text(path, updated)

        replaced = count if replace_all else 1
        noun = "occurrence" if replaced == 1 else "occurrences"
        return f"Edited '{path}' (replaced {replaced} {noun})."

    async def list_dir(self, path: str = ".") -> str:
        """List immediate subdirectories (trailing ``/``) and files (with byte sizes).

        Args:
            path: Directory path relative to the workspace root. Defaults to ``"."``.
        """
        entries = sorted(
            await self.backend.list_dir(path),
            key=lambda e: (not e.is_dir, e.name.lower()),
        )
        if not entries:
            return "(empty directory)"
        lines = [
            f"{e.name}/"
            if e.is_dir
            else (f"{e.name} ({e.size} B)" if e.size is not None else e.name)
            for e in entries
        ]
        return _cap_lines(
            lines,
            self.max_chars,
            suffix=f"[truncated at {self.max_chars} chars; {len(entries)} total entries]",
        )

    async def find_files(self, pattern: str, path: str = ".") -> str:
        """Find files matching a glob pattern (e.g. ``"*.py"`` or ``"src/**/*.py"``).

        Args:
            pattern: Glob pattern to match filenames or relative paths.
            path: Subdirectory to search under. Defaults to ``"."``.
        """
        matches = await self.backend.glob(pattern, path, _MAX_SCAN_RESULTS + 1)
        if not matches:
            return f"No files matched '{pattern}' under '{path}'."
        more = len(matches) > _MAX_SCAN_RESULTS
        return _cap_lines(
            matches[:_MAX_SCAN_RESULTS], self.max_chars, more_available=more
        )

    async def grep(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
    ) -> str:
        """Search UTF-8 text files (or a single file) for lines matching a regex.

        Args:
            pattern: Python regular expression to match against each line.
            path: Directory or single file to search. Defaults to ``"."``.
            glob: Optional glob filter (e.g. ``"*.py"``).
        """
        matches = await self.backend.grep(pattern, path, glob, _MAX_SCAN_RESULTS + 1)
        if not matches:
            return f"No matches for '{pattern}' in '{path}'."
        more = len(matches) > _MAX_SCAN_RESULTS
        lines = [
            f"{m.path}:{m.line_no}: {_cap_line(m.line)}"
            for m in matches[:_MAX_SCAN_RESULTS]
        ]
        return _cap_lines(lines, self.max_chars, more_available=more)

    @classmethod
    def prompt(cls) -> str:
        return (
            "Use the file tools to inspect and work with files in the workspace. "
            "Start with list_dir(), find_files(), or grep() to locate files before "
            "reading them. Use read_file() with offset and limit for large files. "
            "Always read a file before modifying it; when write tools are available, "
            "prefer edit_file() over write_file() for targeted changes."
        )

    def tool_set(self) -> list[RTFunction]:
        tools: list[RTFunction] = [
            rt.function_node(self.read_file),
            rt.function_node(self.list_dir),
            rt.function_node(self.find_files),
            rt.function_node(self.grep),
        ]
        if self.writable:
            tools.extend(
                [
                    rt.function_node(self.write_file),
                    rt.function_node(self.edit_file),
                ]
            )
        return tools
