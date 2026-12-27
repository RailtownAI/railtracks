from .._exceptions import ProviderError
from ..history import MessageHistory


class ModelError(ProviderError):
    """
    Any Large Language Model (LLM) error.
    """

    def __init__(
        self,
        reason: str,
        message_history: MessageHistory = None,
    ):
        self.reason = reason
        self.message_history = message_history

        message = f"{self._color('Failure reason: ', self.BOLD_RED)}{self._color(reason, self.RED)}"
        super().__init__(message)

    def __str__(self):
        base = super().__str__()
        if not self.message_history:
            return self._color(base, self.RED)

        try:
            count = len(self.message_history)
        except TypeError:
            count = None

        summary = (
            f"{count} message(s) redacted; "
            "call err.format_verbose() to render or read err.message_history"
            if count is not None
            else "message history redacted; "
            "call err.format_verbose() to render or read err.message_history"
        )
        detail = self._color("Message History: ", self.BOLD_GREEN) + self._color(
            summary, self.GREEN
        )
        notes_str = "\n" + self._color("Details:\n", self.BOLD_GREEN) + f"  {detail}"
        return f"\n{self._color(base, self.RED)}{notes_str}"

    def format_verbose(self) -> str:
        """Render the exception with the full input ``MessageHistory`` embedded."""
        base = super().__str__()
        if not self.message_history:
            return self._color(base, self.RED)

        mh_str = str(self.message_history)
        indented_mh = "\n".join("    " + line for line in mh_str.splitlines())
        detail = self._color("Message History:\n", self.BOLD_GREEN) + self._color(
            indented_mh, self.GREEN
        )
        notes_str = "\n" + self._color("Details:\n", self.BOLD_GREEN) + f"  {detail}"
        return f"\n{self._color(base, self.RED)}{notes_str}"


class ModelNotFoundError(ProviderError):
    def __init__(self, reason: str, notes: list[str] = None):
        self.reason = reason
        self.notes = notes or []
        super().__init__(reason)

    def __str__(self):
        base = super().__str__()
        if self.notes:
            notes_str = (
                "\n"
                + self._color("Tips to debug:\n", self.GREEN)
                + "\n".join(self._color(f"- {note}", self.GREEN) for note in self.notes)
            )
            return f"\n{self._color(base, self.RED)}{notes_str}"
        return self._color(base, self.RED)


class FunctionCallingNotSupportedError(ModelError):
    """Error raised when a model does not support function calling."""

    def __init__(self, model_name: str):
        super().__init__(
            reason=f"Model {model_name} does not support function calling. Chat with tools is not supported."
        )


class AttachmentNotSupportedError(ModelError, ValueError):
    """Error raised when a model cannot accept an attachment's modality.

    Also a `ValueError`, matching the base wrapper's PDF-support rejection.
    """

    def __init__(self, model_name: str, mime_type: str | None, reason: str):
        super().__init__(
            reason=(
                f"Model {model_name} does not accept "
                f"{mime_type or 'this'} attachments: {reason}"
            )
        )


class UnsupportedHyperparameterError(ModelError):
    """Error raised when a model does not support a given common LLM hyperparameter."""

    def __init__(self, model_name: str, hyperparameter: str, value):
        super().__init__(
            reason=(
                f"Model {model_name} does not support '{hyperparameter}' "
                f"(got {hyperparameter}={value!r})."
            )
        )


class MutuallyExclusiveHyperparametersError(ModelError):
    """Error raised when two or more common hyperparameters cannot be combined for
    this model."""

    def __init__(self, model_name: str, hyperparameters: list[str], values: dict):
        joined = " and ".join(f"'{p}'" for p in hyperparameters)
        super().__init__(
            reason=(
                f"Model {model_name} does not support specifying {joined} together "
                f"(got {values!r}). Use only one."
            )
        )


class BuiltInToolNotSupportedError(ModelError):
    """Error raised when a model cannot run a built-in tool it was given."""

    def __init__(self, model_name: str, tool_name: str, reason: str):
        super().__init__(
            reason=f"Model {model_name} cannot run the built-in tool {tool_name}: {reason}"
        )


class WebSearchOptionsNotSupportedError(ModelError):
    """Error raised when `web_search_options` is set on a model that does not take it."""

    def __init__(self, model_name: str):
        super().__init__(
            reason=(
                f"Model {model_name} does not accept 'web_search_options'; it would be "
                "dropped and the model would answer without searching. Ask for the "
                "provider's own search with builtin_tools=[WebSearch()] instead."
            )
        )


class WebSearchDeclaredTwiceError(ModelError):
    """Error raised when a web search is asked for as a built-in tool and as
    `web_search_options` at once."""

    def __init__(self, model_name: str):
        super().__init__(
            reason=(
                f"Model {model_name} was given a web search twice: once in "
                "builtin_tools=[WebSearch(...)] and once as 'web_search_options'. "
                "litellm appends its translation of 'web_search_options' to the tools "
                "already there, so the provider would receive the same search tool in "
                "two entries. Drop 'web_search_options' and carry its settings on the "
                "tool, e.g. WebSearch(search_context_size='high')."
            )
        )
