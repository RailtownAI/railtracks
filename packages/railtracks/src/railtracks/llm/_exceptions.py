from __future__ import annotations

import sys


class _ColoredError:
    """Terminal colouring shared by this package's error roots.

    Not an ``Exception`` subclass, so mixing it in does not give the roots a common
    ancestor.
    """

    # ANSI color codes for terminal output
    BOLD_RED = "\033[1m\033[91m"
    RED = "\033[91m"
    BOLD_GREEN = "\033[1m\033[92m"
    GREEN = "\033[92m"
    RESET = "\033[0m"

    @classmethod
    def _color(cls, text, color_code):
        """Colours text for a terminal; leaves it plain when stderr is redirected (a log
        file, CI), so the codes don't end up there."""
        if not _stderr_is_terminal():
            return str(text)
        return f"{color_code}{text}{cls.RESET}"


class ProviderError(_ColoredError, Exception):
    """
    Base class for failures that happen while talking to a model provider.

    Covers the model misbehaving, an unknown model, and exhausted retries. Errors about
    *defining* a tool are a separate root -- see
    :class:`railtracks.llm.tools.tool.ToolCreationError`.

    Raised only by direct model calls. Inside a node these surface as
    :class:`railtracks.exceptions.LLMError`.
    """


class ProviderTimeoutError(ProviderError):
    """The provider did not answer in time."""


class ProviderRateLimitError(ProviderError):
    """The provider rejected the call for rate/quota reasons."""


class ProviderAuthenticationError(ProviderError):
    """The provider rejected the credentials. Retrying will not help."""


class RetryError(ProviderError):
    """
    Raised when every attempt of a retried call fails.

    The retried call can be an LLM call (``retry_approach=`` on a model) or a whole
    node (``middleware.Retry``), so the message names neither. It names the last
    exception instead, for example
    ``Failed after 2 attempts (exponential retry): GatewayTimeout: gateway did not respond``.
    Without exceptions in ``exception_list``, ``message`` takes its place.
    """

    def __init__(
        self,
        retry_method: str,
        message: str,
        notes: list[str],
        exception_list: list[Exception],
    ):
        last = exception_list[-1] if exception_list else None
        if last is None:
            detail = message
        else:
            try:
                text = str(last)
            except Exception:
                # A broken __str__ must not replace the RetryError with its own error.
                text = ""
            detail = f"{type(last).__name__}: {text}" if text else type(last).__name__
        attempts = len(exception_list)
        noun = "attempt" if attempts == 1 else "attempts"
        full_message = (
            f"Failed after {attempts} {noun} ({retry_method} retry): {detail}"
        )
        self.message = message
        self.notes = notes
        self.exception_list = exception_list
        super().__init__(full_message)


def _stderr_is_terminal() -> bool:
    try:
        return sys.stderr.isatty()
    except (AttributeError, ValueError):
        # no stderr at all (pythonw), or one that has been closed
        return False
