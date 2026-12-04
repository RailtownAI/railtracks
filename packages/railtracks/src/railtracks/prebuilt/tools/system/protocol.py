from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .models import SystemResult


@runtime_checkable
class SystemBackend(Protocol):
    """Resolves and executes commands in a particular system environment.

    Implementations may target the local machine or an isolated environment.
    Commands are argument sequences, never shell command lines. The toolset
    resolves the executable through this protocol before applying its allow-list
    and passes the resolved executable back to ``run``.
    """

    @abstractmethod
    async def resolve(self, program: str, *, cwd: str) -> str | None:
        """Resolve ``program`` to an executable path, or return ``None``."""
        pass

    @abstractmethod
    async def run(
        self,
        command: Sequence[str],
        *,
        cwd: str,
        timeout: float,
        max_chars: int,
    ) -> SystemResult:
        """Execute one command and return its bounded output."""
        pass
