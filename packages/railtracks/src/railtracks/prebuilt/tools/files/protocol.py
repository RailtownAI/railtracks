"""Backend protocol and minimal data types for the prebuilt file toolset."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class FileEntry:
    """Immediate child returned by :meth:`FileBackend.list_dir`."""

    name: str
    is_dir: bool
    size: int | None = None


@dataclass(frozen=True)
class GrepMatch:
    """Single regex match returned by :meth:`FileBackend.grep`."""

    path: str
    line_no: int
    line: str


@runtime_checkable
class FileBackend(Protocol):
    """Async I/O boundary behind :class:`FileToolSet`.

    Backends own where files live (local disk, a container, remote storage) and
    return raw data. :class:`FileToolSet` owns editing, formatting, windowing,
    and output truncation so every backend exposes identical agent behavior.
    """

    @abstractmethod
    async def read_text(self, path: str) -> str:
        """Read a UTF-8 text file verbatim without newline translation."""
        pass

    @abstractmethod
    async def write_text(self, path: str, content: str) -> None:
        """Write UTF-8 text verbatim without newline translation, creating parents."""
        pass

    @abstractmethod
    async def list_dir(self, path: str) -> list[FileEntry]:
        """Return immediate entries in directory ``path``."""
        pass

    @abstractmethod
    async def glob(self, pattern: str, path: str, limit: int) -> list[str]:
        """Return up to ``limit`` sorted file paths matching ``pattern`` under ``path``."""
        pass

    @abstractmethod
    async def grep(
        self, pattern: str, path: str, glob: str | None, limit: int
    ) -> list[GrepMatch]:
        """Return up to ``limit`` regex matches across UTF-8 files under ``path``."""
        pass
