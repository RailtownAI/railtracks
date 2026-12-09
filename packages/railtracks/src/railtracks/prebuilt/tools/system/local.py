from __future__ import annotations

import asyncio
import codecs
import os
import shutil
import signal
import subprocess
from collections.abc import Sequence
from pathlib import Path

from .models import SystemResult

_READ_SIZE = 64 * 1024


class _OutputCollector:
    """Keep only the head and tail of a stream while draining all of it."""

    def __init__(self, max_chars: int) -> None:
        self._max_chars = max_chars
        self._head_size = (max_chars + 1) // 2
        self._tail_size = max_chars - self._head_size
        self._head = ""
        self._tail = ""
        self._total_chars = 0

    def add(self, text: str) -> None:
        if not text:
            return

        self._total_chars += len(text)
        head_remaining = self._head_size - len(self._head)
        head_take = min(head_remaining, len(text))
        if head_take:
            self._head += text[:head_take]

        remainder = text[head_take:]
        if self._tail_size:
            self._tail = (self._tail + remainder)[-self._tail_size :]

    def render(self) -> str:
        if self._total_chars <= self._max_chars:
            return self._head + self._tail

        omitted = self._total_chars - self._max_chars
        notice = (
            f"\n... [{omitted} characters omitted; kept the first "
            f"{self._head_size} and last {self._tail_size} characters] ...\n"
        )
        return self._head + notice + self._tail


async def _read_stream(stream: asyncio.StreamReader | None, max_chars: int) -> str:
    if stream is None:
        return ""

    collector = _OutputCollector(max_chars)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while chunk := await stream.read(_READ_SIZE):
        collector.add(decoder.decode(chunk))
    collector.add(decoder.decode(b"", final=True))
    return collector.render()


async def _kill_process_group(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return

    if os.name == "nt":
        # CREATE_NEW_PROCESS_GROUP does not kill descendants on Windows.
        # taskkill /T terminates the tree rooted at the direct child.
        try:
            completed = await asyncio.to_thread(
                subprocess.run,
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
            if completed.returncode == 0:
                return
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            # start_new_session=True makes the child's PID its process group ID.
            os.killpg(process.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            pass

    try:
        process.kill()
    except ProcessLookupError:
        pass


class LocalSystemBackend:
    """Execute commands directly on the local machine without a shell."""

    async def resolve(self, program: str, *, cwd: str) -> str | None:
        path = Path(program)
        if path.is_absolute() or path.parent != Path("."):
            if not path.is_absolute():
                path = Path(cwd) / path
            return shutil.which(str(path))
        return shutil.which(program)

    async def run(
        self,
        command: Sequence[str],
        *,
        cwd: str,
        timeout: float,
        max_chars: int,
    ) -> SystemResult:
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        )
        start_new_session = os.name != "nt"

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                creationflags=creationflags,
                start_new_session=start_new_session,
            )
        except OSError as exc:
            return SystemResult(error=f"Could not start command: {exc}")

        stdout_task = asyncio.create_task(_read_stream(process.stdout, max_chars))
        stderr_task = asyncio.create_task(_read_stream(process.stderr, max_chars))
        timed_out = False

        try:
            await asyncio.wait_for(process.wait(), timeout=timeout)
        except TimeoutError:
            timed_out = True
            await _kill_process_group(process)
        except asyncio.CancelledError:
            await _kill_process_group(process)
            await process.wait()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise
        except Exception:
            await _kill_process_group(process)
            await process.wait()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise

        await process.wait()
        stdout, stderr = await asyncio.gather(stdout_task, stderr_task)
        error = None
        if timed_out:
            error = (
                f"Command exceeded the {timeout:g}-second timeout; "
                "its process group was terminated."
            )
        return SystemResult(
            exit_code=process.returncode,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            error=error,
        )
