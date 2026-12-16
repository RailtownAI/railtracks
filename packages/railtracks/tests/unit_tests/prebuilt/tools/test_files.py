import asyncio
import os

import pytest
import railtracks as rt
from railtracks.prebuilt.tools import FileToolSet, KeyValueMemoryToolSet, ToDoToolSet
from railtracks.prebuilt.tools.files import (
    FileBackend,
    FileEntry,
    GrepMatch,
    LocalFileBackend,
)


def test_exports_defaults_and_tool_names(tmp_path):
    assert rt.prebuilt.tools.FileToolSet is FileToolSet
    assert isinstance(LocalFileBackend(tmp_path), FileBackend)

    ts = FileToolSet(root=tmp_path)
    assert ts.writable is True
    assert [t.node_type.tool_info().name for t in ts.tool_set()] == [
        "read_file",
        "list_dir",
        "find_files",
        "grep",
        "write_file",
        "edit_file",
    ]
    assert len(FileToolSet.prompt()) > 0

    ro = FileToolSet(root=tmp_path, writable=False)
    assert [t.node_type.tool_info().name for t in ro.tool_set()] == [
        "read_file",
        "list_dir",
        "find_files",
        "grep",
    ]

    with pytest.raises(ValueError, match="not both"):
        FileToolSet(root=tmp_path, backend=LocalFileBackend(tmp_path))

    all_names = [
        t.node_type.tool_info().name
        for t in (
            *ts.tool_set(),
            *ToDoToolSet().tool_set(),
            *KeyValueMemoryToolSet().tool_set(),
        )
    ]
    assert len(all_names) == len(set(all_names))


async def test_read_file_window_truncation_and_binary(tmp_path):
    (tmp_path / "notes.txt").write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"head\n\x00binary\ntail\n")
    (tmp_path / "bad.txt").write_bytes(b"\xff\xfe")

    ts = FileToolSet(root=tmp_path)
    assert await ts.read_file("notes.txt") == "1: alpha\n2: beta\n3: gamma\n4: delta"
    assert await ts.read_file("empty.txt") == "(empty file)"

    window = await ts.read_file("notes.txt", offset=2, limit=2)
    assert "2: beta\n3: gamma" in window and "offset=4" in window

    with pytest.raises(ValueError, match="Binary"):
        await ts.read_file("bin.dat", offset=3)
    with pytest.raises(ValueError, match="UTF-8"):
        await ts.read_file("bad.txt")
    with pytest.raises(FileNotFoundError):
        await ts.read_file("missing.txt")

    # Continuation hint stays intact even when lines approach max_chars.
    (tmp_path / "exact.txt").write_text(
        "\n".join(["a" * 28, "b" * 28, "c" * 28, "d" * 28]), encoding="utf-8"
    )
    hinted = await FileToolSet(root=tmp_path, max_chars=100).read_file(
        "exact.txt", limit=3
    )
    assert "[more lines available; pass offset=4 to continue]" in hinted


async def test_write_edit_line_endings_and_parallel_edits(tmp_path):
    ts = FileToolSet(root=tmp_path)
    out = await ts.write_file("sub/app.py", "a = 1\nb = 1\nc = 2\n")
    assert out == "Wrote 18 bytes to 'sub/app.py'."

    assert "replaced 1 occurrence" in await ts.edit_file("sub/app.py", "c = 2", "c = 3")
    with pytest.raises(ValueError, match="matched 2 times"):
        await ts.edit_file("sub/app.py", "= 1", "= 9")
    assert "replaced 2 occurrences" in await ts.edit_file(
        "sub/app.py", "= 1", "= 9", replace_all=True
    )
    assert (tmp_path / "sub/app.py").read_bytes() == b"a = 9\nb = 9\nc = 3\n"

    # Preserve LF on Windows and CRLF on POSIX.
    crlf = tmp_path / "win.txt"
    crlf.write_bytes(b"first\r\nsecond\r\nthird\r\n")
    await ts.edit_file("win.txt", "first\nsecond", "FIRST\nSECOND")
    assert crlf.read_bytes() == b"FIRST\r\nSECOND\r\nthird\r\n"

    # Parallel edits against the same file must not drop an update.
    (tmp_path / "shared.txt").write_bytes(b"alpha\nbeta\n")
    await asyncio.gather(
        ts.edit_file("shared.txt", "alpha", "ALPHA"),
        ts.edit_file("shared.txt", "beta", "BETA"),
    )
    assert (tmp_path / "shared.txt").read_bytes() == b"ALPHA\nBETA\n"


async def test_list_dir_find_files_and_grep(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text(
        "def hi():\n    return 'hello'\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text("MSG=hello\n", encoding="utf-8")
    (tmp_path / "long.txt").write_text("hello " + "z" * 600 + "\n", encoding="utf-8")
    (tmp_path / "blob.bin").write_bytes(b"hello\n\x00bin\n")

    ts = FileToolSet(root=tmp_path)
    listing = (await ts.list_dir()).splitlines()
    assert listing[0] == "src/"
    assert any(line.startswith(".env (") for line in listing)

    assert await ts.find_files("*.py") == "src/a.py"
    assert await ts.find_files(".env") == ".env"

    assert await ts.grep("hello", glob="*.py") == "src/a.py:2:     return 'hello'"
    assert await ts.grep("hello", path="src/a.py") == "src/a.py:2:     return 'hello'"
    all_hits = await ts.grep("hello")
    assert ".env:1: MSG=hello" in all_hits
    assert "blob.bin" not in all_hits
    assert "(+" in all_hits and "chars)" in all_hits

    with pytest.raises(ValueError, match="Invalid regex"):
        await ts.grep("[bad")

    tight = FileToolSet(root=tmp_path, max_chars=25)
    assert "[truncated at 25 chars" in await tight.list_dir()
    assert "[truncated at 25 chars]" in await tight.grep("hello")


async def test_confinement_and_symlinks(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")

    confined = FileToolSet(root=ws, confine=True)
    with pytest.raises(ValueError, match="escapes"):
        await confined.read_file("../outside.txt")
    with pytest.raises(ValueError, match="escapes"):
        await confined.write_file("../new.txt", "no")
    assert "1: secret" in await FileToolSet(root=ws, confine=False).read_file(
        str(outside)
    )

    try:
        os.symlink(outside, ws / "link.txt")
    except OSError:
        return
    with pytest.raises(ValueError, match="escapes"):
        await confined.read_file("link.txt")
    assert "link.txt" not in await confined.find_files("*.txt")


class _MemoryBackend:
    """Minimal in-memory FileBackend verifying protocol & toolset behavior."""

    def __init__(self, files: dict[str, str]) -> None:
        self._files = dict(files)

    async def read_text(self, path: str) -> str:
        if path not in self._files:
            raise FileNotFoundError(path)
        return self._files[path]

    async def write_text(self, path: str, content: str) -> None:
        self._files[path] = content

    async def list_dir(self, path: str) -> list[FileEntry]:
        return [
            FileEntry(name=k, is_dir=False, size=len(v)) for k, v in self._files.items()
        ]

    async def glob(self, pattern: str, path: str, limit: int) -> list[str]:
        return list(self._files)[:limit]

    async def grep(
        self, pattern: str, path: str, glob: str | None, limit: int
    ) -> list[GrepMatch]:
        return [GrepMatch(path="a.py", line_no=1, line="hello")][:limit]


async def test_custom_backend_gets_edit_windowing_and_rt_function_call():
    backend = _MemoryBackend({"a.py": "one\ntwo\nthree\n"})
    assert isinstance(backend, FileBackend)

    ts = FileToolSet(backend=backend)
    tools = {t.node_type.tool_info().name: t for t in ts.tool_set()}

    assert "2: two" in await tools["read_file"]("a.py", offset=2, limit=1)
    assert "replaced 1 occurrence" in await tools["edit_file"]("a.py", "two", "TWO")
    assert await tools["read_file"]("a.py") == "1: one\n2: TWO\n3: three"
    assert await tools["grep"]("hello") == "a.py:1: hello"
