from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import railtracks as rt
from railtracks.built_nodes.function.base import RTFunction

from .._base import ToolSet
from .backend import FileBackend, LocalFileBackend


class FileToolSet(ToolSet):
    """Prebuilt file reading, writing, editing, and search tools.

    Args:
        root: Directory used by the default local backend. All resolved paths,
            including symlink targets, must remain inside this directory.
        writable: Whether to expose ``write`` and ``edit``. Defaults to ``False``.
        max_chars: Maximum file content characters returned by ``read`` before
            the truncation marker. Defaults to 20,000.
        backend: Optional custom backend. When omitted, a ``LocalFileBackend``
            is created with ``root``.

    Raises:
        ValueError: If ``max_chars`` is less than one.
    """

    def __init__(
        self,
        root: str | Path = ".",
        writable: bool = False,
        max_chars: int = 20_000,
        backend: FileBackend | None = None,
    ) -> None:
        if max_chars < 1:
            raise ValueError("max_chars must be at least 1")
        self.backend: FileBackend = (
            backend if backend is not None else LocalFileBackend(root)
        )
        self.writable = writable
        self.max_chars = max_chars

    def read(
        self, path: str, offset: int | None = None, limit: int | None = None
    ) -> str:
        """Read UTF-8 file text with line numbers and bounded output.

        Args:
            path: File path, relative to the configured root unless absolute.
            offset: One-based first line to return. Defaults to the first line.
            limit: Maximum number of lines to return. Defaults to all lines.

        Returns:
            Line-numbered text, a truncation marker, or a readable error.
        """
        return self.backend.read(path, offset, limit, self.max_chars)

    def write(self, path: str, content: str) -> str:
        """Create or overwrite a UTF-8 text file inside the configured root.

        Args:
            path: Destination file path.
            content: Complete text content to write.

        Returns:
            A confirmation or a readable error.
        """
        return self.backend.write(path, content)

    def edit(self, path: str, old: str, new: str) -> str:
        """Replace one unique occurrence in a UTF-8 text file.

        Args:
            path: File path to edit.
            old: Exact text that must occur exactly once.
            new: Replacement text.

        Returns:
            A confirmation or a readable error explaining why no edit occurred.
        """
        return self.backend.edit(path, old, new)

    def list_dir(self, path: str = ".") -> str:
        """List directory entries with their type and size.

        Args:
            path: Directory path, relative to the configured root unless absolute.

        Returns:
            Newline-separated entries or a readable error.
        """
        return self.backend.list_dir(path)

    def find(self, pattern: str) -> str:
        """Find files matching a glob pattern.

        Args:
            pattern: Glob such as ``*.py`` or ``**/*.md``.

        Returns:
            Sorted root-relative file paths or a readable error.
        """
        return self.backend.find(pattern)

    def grep(self, pattern: str, glob: str | None = None) -> str:
        """Search UTF-8 file contents with a regular expression.

        Args:
            pattern: Python regular expression to search for.
            glob: Optional file glob such as ``**/*.py``. Defaults to all files.

        Returns:
            Matches formatted as ``path:line: text``, or a readable error.
        """
        return self.backend.grep(pattern, glob)

    @classmethod
    def prompt(cls) -> str:
        """Return system guidance for using the file tools safely."""
        return (
            "Use the file tools to inspect and edit text files inside the configured "
            "root. Use relative paths where possible. Read before editing, use offset "
            "and limit to inspect large files in windows, and use find or grep to "
            "locate relevant files. edit requires old to match exactly once; never "
            "assume an edit succeeded without checking the returned message. Paths "
            "escaping the root, binary files, and non-UTF-8 content are refused."
        )

    def tool_set(self) -> list[RTFunction]:
        """Return read-only tools and, when enabled, mutation tools."""
        functions: list[Callable[..., str]] = [self.read]
        if self.writable:
            functions.extend([self.write, self.edit])
        functions.extend([self.list_dir, self.find, self.grep])
        return [rt.function_node(func) for func in functions]
