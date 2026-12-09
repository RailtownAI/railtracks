from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class FileBackend(Protocol):
    """File operations used by ``FileToolSet``.

    Implementations must keep file access inside their configured root and
    return readable error strings for expected failures rather than raising.
    """

    def read(
        self,
        path: str,
        offset: int | None,
        limit: int | None,
        max_chars: int,
    ) -> str:
        """Return line-numbered text from a bounded window of a file."""
        ...

    def write(self, path: str, content: str) -> str:
        """Create or overwrite a UTF-8 text file."""
        ...

    def edit(self, path: str, old: str, new: str) -> str:
        """Replace one unique occurrence of a string in a UTF-8 text file."""
        ...

    def list_dir(self, path: str) -> str:
        """List entries with their type and size."""
        ...

    def find(self, pattern: str) -> str:
        """Find files matching a glob pattern."""
        ...

    def grep(self, pattern: str, glob: str | None) -> str:
        """Search file contents with a regular expression."""
        ...


class LocalFileBackend:
    """A UTF-8 file backend confined to a resolved local directory.

    Args:
        root: Directory that all resolved paths must remain inside.

    Raises:
        ValueError: If ``root`` is not an existing directory.
    """

    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"File tool root is not a directory: {self.root}")

    def _resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        resolved = (
            candidate if candidate.is_absolute() else self.root / candidate
        ).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError:
            raise ValueError(
                f"Path escapes the configured root {self.root}: {path!r}"
            ) from None
        return resolved

    def _display_path(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    @staticmethod
    def _require_file(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"File does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Not a regular file: {path}")

    @staticmethod
    def _require_directory(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Not a directory: {path}")

    def _files_matching(self, pattern: str):
        if not pattern:
            raise ValueError("Glob pattern must not be empty")
        for candidate in self.root.glob(pattern):
            try:
                resolved = self._resolve(str(candidate))
            except ValueError:
                continue
            if resolved.is_file():
                yield resolved

    @staticmethod
    def _read_window(
        resolved: Path,
        path: str,
        start: int,
        limit: int | None,
        max_chars: int,
    ) -> str:
        chunks: list[str] = []
        selected = 0
        kept_chars = 0
        total_chars = 0

        with resolved.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line_number < start:
                    continue
                if limit is not None and selected >= limit:
                    break
                if "\x00" in line:
                    raise ValueError(f"Binary file is not supported: {path!r}")

                selected += 1
                formatted = f"{line_number:>6}\t{line}"
                total_chars += len(formatted)
                remaining = max_chars - kept_chars
                if remaining > 0:
                    chunk = formatted[:remaining]
                    chunks.append(chunk)
                    kept_chars += len(chunk)

        if selected == 0:
            return "No lines in the requested range."

        text = "".join(chunks)
        if total_chars > kept_chars:
            text += (
                f"\n\n[truncated: showing first {kept_chars} of "
                f"{total_chars} characters]"
            )
        return text

    def read(
        self,
        path: str,
        offset: int | None,
        limit: int | None,
        max_chars: int,
    ) -> str:
        try:
            start = 1 if offset is None else offset
            if start < 1:
                raise ValueError("offset must be at least 1")
            if limit is not None and limit < 1:
                raise ValueError("limit must be at least 1")
            if max_chars < 1:
                raise ValueError("max_chars must be at least 1")

            resolved = self._resolve(path)
            self._require_file(resolved)
            return self._read_window(resolved, path, start, limit, max_chars)
        except (OSError, UnicodeError, ValueError, TypeError, RuntimeError) as e:
            return f"Error: {e!r}"

    def write(self, path: str, content: str) -> str:
        try:
            resolved = self._resolve(path)
            if resolved.exists() and resolved.is_dir():
                raise ValueError(f"Cannot overwrite a directory: {path!r}")
            resolved.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} characters to {self._display_path(resolved)}."
        except (OSError, UnicodeError, ValueError, TypeError, RuntimeError) as e:
            return f"Error: {e!r}"

    def edit(self, path: str, old: str, new: str) -> str:
        try:
            if not old:
                raise ValueError("old must not be empty")
            resolved = self._resolve(path)
            self._require_file(resolved)
            text = resolved.read_text(encoding="utf-8")
            if "\x00" in text:
                raise ValueError(f"Binary file is not supported: {path!r}")

            occurrences = text.count(old)
            if occurrences == 0:
                raise ValueError(f"old was not found in {path!r}")
            if occurrences != 1:
                raise ValueError(
                    f"old must match exactly once; found {occurrences} occurrences"
                )

            resolved.write_text(text.replace(old, new, 1), encoding="utf-8")
            return f"Edited {self._display_path(resolved)} with one replacement."
        except (OSError, UnicodeError, ValueError, TypeError, RuntimeError) as e:
            return f"Error: {e!r}"

    def list_dir(self, path: str) -> str:
        try:
            resolved = self._resolve(path)
            self._require_directory(resolved)
            entries: list[str] = []
            for entry in sorted(resolved.iterdir(), key=lambda item: item.name):
                try:
                    target = self._resolve(str(entry))
                except ValueError:
                    entries.append(f"symlink\t-\t{entry.name} -> outside root")
                    continue
                if target.is_dir():
                    entries.append(f"directory\t-\t{entry.name}/")
                elif target.is_file():
                    entries.append(f"file\t{target.stat().st_size}\t{entry.name}")
                else:
                    entries.append(f"other\t-\t{entry.name}")
            return "\n".join(entries) if entries else "No entries."
        except (OSError, UnicodeError, ValueError, TypeError, RuntimeError) as e:
            return f"Error: {e!r}"

    def find(self, pattern: str) -> str:
        try:
            matches = sorted(
                {self._display_path(path) for path in self._files_matching(pattern)}
            )
            return "\n".join(matches) if matches else "No matches."
        except (
            OSError,
            UnicodeError,
            ValueError,
            TypeError,
            RuntimeError,
            NotImplementedError,
        ) as e:
            return f"Error: {e!r}"

    def grep(self, pattern: str, glob: str | None) -> str:
        try:
            regex = re.compile(pattern)
            matches: list[str] = []
            for resolved in self._files_matching(glob or "**/*"):
                display = self._display_path(resolved)
                try:
                    with resolved.open("r", encoding="utf-8") as handle:
                        for line_number, line in enumerate(handle, start=1):
                            if "\x00" in line:
                                raise ValueError("binary file skipped")
                            if regex.search(line):
                                matches.append(
                                    f"{display}:{line_number}: {line.rstrip()}"
                                )
                except (OSError, UnicodeError, ValueError, RuntimeError) as e:
                    matches.append(f"{display}: Error: {e!r}")
            return "\n".join(matches) if matches else "No matches."
        except (
            OSError,
            UnicodeError,
            ValueError,
            TypeError,
            RuntimeError,
            NotImplementedError,
            re.error,
        ) as e:
            return f"Error: {e!r}"
