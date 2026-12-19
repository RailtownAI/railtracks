"""Local filesystem implementation of FileBackend."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from .protocol import FileEntry, GrepMatch

_BINARY_SNIFF_BYTES = 8_192


def _is_binary(path: Path) -> bool:
    with path.open("rb") as fh:
        return b"\x00" in fh.read(_BINARY_SNIFF_BYTES)


class LocalFileBackend:
    """Async local-disk :class:`FileBackend` offloaded via ``asyncio.to_thread``.

    Args:
        root: Base directory for relative paths. Defaults to ``"."``.
        confine: When True (default), reject resolved paths outside ``root`` as
            a lightweight guardrail against accidental path mistakes. This is
            not an operating-system security sandbox.
    """

    def __init__(self, root: str | Path = ".", *, confine: bool = True) -> None:
        self.root = Path(root).resolve()
        self.confine = confine

    def _resolve(self, raw_path: str) -> Path:
        if not raw_path:
            raise ValueError("Path must not be empty.")
        target = (self.root / raw_path).resolve()
        if self.confine and not target.is_relative_to(self.root):
            raise ValueError(f"Path '{raw_path}' escapes the workspace root.")
        return target

    def _rel(self, target: Path) -> str:
        try:
            return target.relative_to(self.root).as_posix() or "."
        except ValueError:
            return target.as_posix()

    def _is_allowed_file(self, candidate: Path) -> bool:
        try:
            resolved = candidate.resolve()
        except OSError:
            return False
        return (
            not self.confine or resolved.is_relative_to(self.root)
        ) and resolved.is_file()

    def _iter_glob(self, base: Path, pattern: str) -> list[Path]:
        if not pattern:
            raise ValueError("Glob pattern must not be empty.")
        norm = pattern.replace("\\", "/")
        raw = base.rglob(norm) if "/" not in norm else base.glob(norm)
        return sorted(
            (p for p in raw if self._is_allowed_file(p)), key=lambda p: self._rel(p)
        )

    def _read_text_sync(self, path: str) -> str:
        target = self._resolve(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: '{path}'.")
        if target.is_dir():
            raise IsADirectoryError(
                f"Path '{path}' is a directory; use list_dir instead."
            )
        raw = target.read_bytes()
        if b"\x00" in raw[:_BINARY_SNIFF_BYTES]:
            raise ValueError(f"Binary file '{path}' cannot be read as text.")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File '{path}' is not valid UTF-8 text.") from exc

    def _write_text_sync(self, path: str, content: str) -> None:
        target = self._resolve(path)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Path '{path}' is an existing directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))

    def _list_dir_sync(self, path: str) -> list[FileEntry]:
        target = self._resolve(path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: '{path}'.")
        if not target.is_dir():
            raise NotADirectoryError(
                f"Path '{path}' is not a directory; use read_file instead."
            )
        entries: list[FileEntry] = []
        for item in target.iterdir():
            is_dir = item.is_dir()
            size = None if is_dir or not item.exists() else item.stat().st_size
            entries.append(FileEntry(name=item.name, is_dir=is_dir, size=size))
        return entries

    def _glob_sync(self, pattern: str, path: str, limit: int) -> list[str]:
        base = self._resolve(path)
        if not base.is_dir():
            raise NotADirectoryError(f"Search path '{path}' is not a directory.")
        return [self._rel(p) for p in self._iter_glob(base, pattern)[:limit]]

    def _grep_sync(
        self, pattern: str, path: str, glob: str | None, limit: int
    ) -> list[GrepMatch]:
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern: {exc.msg}") from exc

        base = self._resolve(path)
        if not base.exists():
            raise FileNotFoundError(f"Search path not found: '{path}'.")

        files = [base] if base.is_file() else self._iter_glob(base, glob or "*")
        matches: list[GrepMatch] = []
        for file_path in files:
            self._scan_file(file_path, compiled, matches, limit)
            if len(matches) >= limit:
                break
        return matches

    def _scan_file(
        self,
        file_path: Path,
        compiled: re.Pattern[str],
        matches: list[GrepMatch],
        limit: int,
    ) -> None:
        try:
            if _is_binary(file_path):
                return
            rel = self._rel(file_path)
            with file_path.open("r", encoding="utf-8") as fh:
                for line_no, raw in enumerate(fh, start=1):
                    line = raw.rstrip("\r\n")
                    if compiled.search(line):
                        matches.append(GrepMatch(path=rel, line_no=line_no, line=line))
                        if len(matches) >= limit:
                            return
        except (UnicodeDecodeError, OSError):
            return

    async def read_text(self, path: str) -> str:
        return await asyncio.to_thread(self._read_text_sync, path)

    async def write_text(self, path: str, content: str) -> None:
        await asyncio.to_thread(self._write_text_sync, path, content)

    async def list_dir(self, path: str) -> list[FileEntry]:
        return await asyncio.to_thread(self._list_dir_sync, path)

    async def glob(self, pattern: str, path: str, limit: int) -> list[str]:
        return await asyncio.to_thread(self._glob_sync, pattern, path, limit)

    async def grep(
        self, pattern: str, path: str, glob: str | None, limit: int
    ) -> list[GrepMatch]:
        return await asyncio.to_thread(self._grep_sync, pattern, path, glob, limit)
