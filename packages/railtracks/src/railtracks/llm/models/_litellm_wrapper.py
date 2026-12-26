from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import mimetypes
import threading
import time
import wave
from abc import ABC
from json import JSONDecodeError
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    ClassVar,
    Dict,
    Generator,
    Iterable,
    List,
    Literal,
    Mapping,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    cast,
    overload,
)

import litellm
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Function,
    ModelResponse,
    ModelResponseStream,
)
from pydantic import BaseModel, Field

from .._exceptions import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    RetryError,
)
from ..attachment_formats import detect_mime
from ..builtin_tools import (
    BuiltInTool,
    WebSearch,
    model_rejects_web_search,
    to_provider_tool,
)
from ..content import Citation, ToolCall
from ..history import MessageHistory
from ..message import (
    AssistantMessage,
    Attachment,
    ContentPart,
    Message,
    Modality,
    Role,
    ToolMessage,
    content_text,
)
from ..model import ModelBase
from ..response import (
    INCOMPLETE_FINISH_REASONS,
    MediaChunk,
    MessageInfo,
    Response,
    StreamItem,
)
from ..retries import RetryApproach
from ..tools import Tool
from ..tools.parameters import Parameter
from ..tools.tool import ToolCreationError
from ._hyperparameter_support import (
    default_reasoning_effort_for_tools,
    find_mutually_exclusive_conflict,
    is_hyperparameter_supported,
)
from ._model_exception_base import (
    AttachmentNotSupportedError,
    BuiltInToolNotSupportedError,
    ModelError,
    MutuallyExclusiveHyperparametersError,
    UnsupportedHyperparameterError,
    WebSearchDeclaredTwiceError,
    WebSearchOptionsNotSupportedError,
)

# Nest under the "RT" logger tree so RT's handlers/config apply, without importing
# railtracks.utils upward (the llm package is deliberately isolated).
logger = logging.getLogger("RT.litellm_wrapper")

_TBaseModel = TypeVar("_TBaseModel", bound=BaseModel)

# Sentinel marking normal end-of-stream on the sync→async bridge queue (see
# `_bridge_sync_stream` / `_pump_sync_stream`). A dedicated object avoids colliding with any
# legitimate streamed value.
_STREAM_DONE = object()

# Dropped unsupported parameters from the request to the model.
litellm.drop_params = True
litellm.modify_params = True

# this flag is only used in two places in litellm
# https://github.com/search?q=repo%3ABerriAI%2Flitellm%20suppress_debug_info&type=code
litellm.suppress_debug_info = True


def _retrieve_worker_exception(task: asyncio.Task[Any]) -> None:
    """Mark a bridge worker task's failure as retrieved, treating cancellation as nothing to
    retrieve.

    `Task.exception()` *re-raises* `CancelledError` on a cancelled task instead of returning
    it. Called from a done-callback, that raise has nowhere to go and asyncio reports it as
    `Exception in callback` -- a traceback on stderr for a run that otherwise succeeded.
    """
    if not task.cancelled():
        task.exception()


def _process_single_parameter(p: Parameter) -> tuple[str, Dict[str, Any], bool]:
    """
    Process a single parameter and return (name, prop_dict, is_required).
    We now just defer entirely to each Parameter instance's .to_json_schema() method.
    """
    prop_dict = p.to_json_schema()
    return p.name, prop_dict, p.required


def _handle_set_of_parameters(
    parameters: List[Parameter],
    sub_property: bool = False,
) -> Dict[str, Any]:
    """
    Handle a set of Parameter instances and convert to JSON schema.
    If sub_property is True, returns just the properties dict, else return full schema.
    """
    props: Dict[str, Any] = {}
    required: list[str] = []

    for p in parameters:
        name, prop_dict, is_required = _process_single_parameter(p)
        props[name] = prop_dict
        if is_required:
            required.append(name)

    if sub_property:
        return props
    else:
        schema = {
            "type": "object",
            "properties": props,
        }
        if required:
            schema["required"] = required
        return schema


def _parameters_to_json_schema(
    parameters: List[Parameter] | None,
) -> Dict[str, Any]:
    """
    Turn a set of Parameter instances
    into a JSON Schema dict accepted by litellm.completion.
    """
    if parameters is None:
        return {}

    if isinstance(parameters, Iterable) and all(
        isinstance(x, Parameter) for x in parameters
    ):
        return _handle_set_of_parameters(list(parameters))

    raise ToolCreationError(
        message=f"Unable to parse Tool.parameters. It was {parameters}",
        notes=[
            "Tool.parameters must be a set of Parameter objects",
        ],
    )


# Ordered most-specific first; litellm's Timeout subclasses APIConnectionError.
_LITELLM_ERROR_MAP: tuple[tuple[type[Exception], type[ProviderError]], ...] = (
    (litellm.exceptions.Timeout, ProviderTimeoutError),
    (litellm.exceptions.RateLimitError, ProviderRateLimitError),
    (litellm.exceptions.AuthenticationError, ProviderAuthenticationError),
)


def classify_provider_error(exc: BaseException) -> type[ProviderError] | None:
    """The `ProviderError` subclass that best describes `exc`, or None if none do.

    Looks through a `RetryError` at what was actually retried, so an exhausted retry of
    timeouts classifies as a timeout, whether the attempts raised litellm's errors or
    already-translated ones.
    """
    if isinstance(exc, RetryError):
        underlying = exc.exception_list[-1] if exc.exception_list else None
        return classify_provider_error(underlying) if underlying else None
    if isinstance(exc, ProviderError):
        return type(exc)
    for litellm_type, provider_type in _LITELLM_ERROR_MAP:
        if isinstance(exc, litellm_type):
            return provider_type
    return None


def _model_in_litellm_catalog(model_name: str) -> bool:
    """True if litellm has capability metadata for this model name.

    Custom deployment names (Azure Foundry etc.) route through litellm but
    have no entry in the capability catalog, so any `supports_*` probe on
    them returns False regardless of what the underlying model can actually
    do. This helper lets callers distinguish "litellm knows the answer is
    False" from "litellm has no idea, don't trust the probe."
    """
    if model_name in litellm.model_cost:
        return True
    try:
        routed_model, _, _, _ = litellm.get_llm_provider(model=model_name)
    except Exception:
        return False
    return routed_model in litellm.model_cost


# OpenAI's `input_audio.format` names; other subtypes pass through as they are.
_INPUT_AUDIO_FORMATS = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/vnd.wave": "wav",
}


# OpenAI's output `audio.format` names; `pcm16` is headerless 16-bit PCM, the format it streams.
_OUTPUT_AUDIO_MIME_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "pcm16": "audio/pcm",
}


def _image_part(attachment: Attachment) -> Dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": attachment.encoding or attachment.url},
    }


def _file_part(attachment: Attachment) -> Dict[str, Any]:
    """Build a `file` part; litellm reads `format` for Gemini and Anthropic and drops it for OpenAI."""
    mime_type = attachment.mime_type
    fallback_ext = mimetypes.guess_extension(mime_type or "") or ""
    file: Dict[str, str] = {
        # A URL here relies on litellm's Gemini transform reading `file_data` as a file URI.
        "file_data": attachment.encoding or attachment.url,
        "filename": attachment.filename or f"attachment{fallback_ext}",
    }
    if mime_type is not None:
        file["format"] = mime_type
    return {"type": "file", "file": file}


def _audio_part(attachment: Attachment) -> Dict[str, Any]:
    """Build an `input_audio` part, which needs the bytes; an audio URL goes as a `file` part."""
    payload = attachment.base64
    if payload is None:
        return _file_part(attachment)
    mime_type = attachment.mime_type or ""
    return {
        "type": "input_audio",
        "input_audio": {
            "data": payload,
            "format": _INPUT_AUDIO_FORMATS.get(mime_type, mime_type.partition("/")[2]),
        },
    }


_CONTENT_PART_BUILDERS: Dict[Modality, Callable[[Attachment], Dict[str, Any]]] = {
    "image": _image_part,
    "audio": _audio_part,
    "video": _file_part,
    "document": _file_part,
    "file": _file_part,
}


def _to_litellm_tool(tool: Tool) -> Dict[str, Any]:
    """
    Convert your Tool object into the dict format for litellm.completion.
    """
    # parameters may be None
    json_schema = _parameters_to_json_schema(tool.parameters)
    litellm_tool = {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.detail,
            "parameters": json_schema,
        },
    }
    return litellm_tool


def _attach_provider_metadata(
    assistant_msg: AssistantMessage, source: Any
) -> AssistantMessage:
    """Copy the reasoning and the citations a provider returned from a litellm message
    or delta onto the assistant message.

    `reasoning_content` (text), `thinking_blocks` (signed structured blocks) and the
    citations of a built-in search are only present on `source` when the provider
    surfaced them, so each is read off it defensively. Returns the same message for
    convenient chaining.
    """
    assistant_msg.reasoning_content = getattr(source, "reasoning_content", None)
    assistant_msg.thinking_blocks = getattr(source, "thinking_blocks", None)
    assistant_msg.citations = _extend_citations([], source) or None
    return assistant_msg


def _citation(raw: Any) -> Citation | None:
    """One citation from a provider's own citation or annotation entry.

    OpenAI returns `url_citation` annotations, flat on the Responses route and nested
    under an inner `url_citation` on Chat Completions; Anthropic returns search-result
    locations. Anything without a url is not a source and is skipped.
    """
    fields = raw if isinstance(raw, Mapping) else getattr(raw, "__dict__", {})
    inner = fields.get("url_citation")
    if isinstance(inner, Mapping):
        fields = inner
    url = fields.get("url")
    if not isinstance(url, str):
        return None
    title = fields.get("title")
    cited_text = fields.get("cited_text")
    return Citation(
        url=url,
        title=title if isinstance(title, str) else None,
        cited_text=cited_text if isinstance(cited_text, str) else None,
    )


def _raw_citations(source: Any) -> List[Any]:
    """The provider's own citation entries on a litellm message or delta, in order.

    Providers place them differently: OpenAI on `annotations`, Anthropic under
    `provider_specific_fields` as `citations` (grouped per content block when buffered)
    or a single `citation` per streamed delta.
    """
    provider_fields = getattr(source, "provider_specific_fields", None) or {}
    raw_citations: List[Any] = list(getattr(source, "annotations", None) or [])
    for group in provider_fields.get("citations") or []:
        raw_citations.extend(group if isinstance(group, (list, tuple)) else [group])
    single = provider_fields.get("citation")
    if single is not None:
        raw_citations.append(single)
    return raw_citations


def _extend_citations(citations: List[Citation], source: Any) -> List[Citation]:
    """Add the citations `source` carries that are not collected already.

    A provider restates a source it cited earlier in a later streamed delta, so the
    same citation is only kept once. Returns the same list for convenient chaining.
    """
    for raw in _raw_citations(source):
        citation = _citation(raw)
        if citation is not None and citation not in citations:
            citations.append(citation)
    return citations


def _log_incomplete_finish(finish_reason: str | None, model_name: str) -> None:
    """Log an error when the model stopped before finishing its reply.

    The call still succeeds and returns whatever arrived, so the log is the only signal
    that the reply may be partial.

    Args:
        finish_reason: The `finish_reason` litellm reported for the turn, if any.
        model_name: The model that produced the reply, named in the log.
    """
    cause = INCOMPLETE_FINISH_REASONS.get(finish_reason or "")
    if cause is not None:
        logger.error(
            "The reply from %s %s (finish_reason=%r) and may be incomplete.",
            model_name,
            cause,
            finish_reason,
        )


def _reply_text(content: str | None, finish_reason: str | None) -> str | None:
    """Return the reply text, or `None` when the model stopped early with no text at all.

    An empty reply is only a valid answer when the model finished normally. Keying on an
    explicit early-stop `finish_reason` keeps empty keep-alive or metadata chunks, and a
    missing `finish_reason`, from ever turning a reply into an error.

    Args:
        content: The text the model returned, if any.
        finish_reason: The `finish_reason` litellm reported for the turn, if any.

    Returns:
        `content` unchanged, or `None` if it is empty and the turn ended early.
    """
    if not content and finish_reason in INCOMPLETE_FINISH_REASONS:
        return None
    return content


def _turn_content(
    text: str | None,
    finish_reason: str | None,
    *,
    media: Sequence[Attachment] = (),
    transcript: str = "",
    calls: Sequence[ToolCall] = (),
) -> List[ContentPart] | str | None:
    """The content of an assistant turn: its text, then any media, then any tool calls.

    A reply with audio and no text of its own takes the audio's transcript as its text.

    Args:
        text: The text the model returned, if any.
        finish_reason: The `finish_reason` litellm reported for the turn, if any.
        media: The audio and images the model returned.
        transcript: The transcript of the returned audio.
        calls: The tool calls the model made.

    Returns:
        The parts of the turn, or the reply text alone (see `_reply_text`) when the turn
        holds no media and no tool calls.
    """
    spoken = transcript if transcript and not text else text
    if not media and not calls:
        return _reply_text(spoken, finish_reason)
    return [*([spoken] if spoken else []), *media, *calls]


def _sent_parts(msg: Message) -> Sequence[ContentPart]:
    """The parts of a message to send to the provider.

    A model's own audio and images are left out of an assistant turn, since chat APIs
    such as OpenAI's and Anthropic's reject media there. Its text, which holds the
    audio transcript, still goes.
    """
    parts = cast(Sequence[ContentPart], msg.content)
    if msg.role != Role.assistant:
        return parts
    return [part for part in parts if not isinstance(part, Attachment)]


def _field(source: Any, name: str) -> Any:
    """Read `name` from a litellm object, or from the dict litellm passes in its place."""
    if isinstance(source, Mapping):
        return source.get(name)
    return getattr(source, name, None)


def _image_attachments(images: Iterable[Any] | None) -> List[Attachment]:
    """Turn litellm's `images` list into attachments.

    Only data URIs and remote URLs are taken, so a model's reply can never make
    railtracks read a local file; anything else is skipped with a warning.
    """
    attachments: List[Attachment] = []
    for item in images or ():
        image_url = _field(item, "image_url")
        url = image_url if isinstance(image_url, str) else _field(image_url, "url")
        try:
            if not isinstance(url, str) or not url:
                raise ValueError("The image has no URL.")
            attachments.append(
                Attachment(url) if url.startswith("data:") else Attachment.from_url(url)
            )
        except ValueError as e:
            logger.warning("Skipping an image the model returned: %r", e)
    return attachments


def _clip_mime(data: bytes, requested_mime: str | None) -> str:
    """The audio type of a clip whose first bytes are `data`.

    A requested type names the clip, except `pcm16` or none, where a header in the bytes
    wins, since some providers send WAV for `pcm16`. Only an audio header counts, since PCM
    samples can match another format's magic bytes (`00 00 01 00` also starts an `.ico`).
    """
    if requested_mime not in (None, "audio/pcm"):
        return requested_mime
    detected = detect_mime(data)
    return detected if detected and detected.startswith("audio/") else "audio/pcm"


def _decode_audio(encoded: Any) -> bytes:
    """Decode the base64 audio litellm hands over; missing or malformed data gives no bytes.

    Malformed audio is skipped with a warning rather than failing a turn whose text is fine.
    """
    if not encoded:
        return b""
    try:
        return base64.b64decode(encoded)
    except (TypeError, ValueError) as e:
        logger.warning("Skipping audio the model returned: %r", e)
        return b""


# OpenAI and Gemini send `pcm16` audio as 24 kHz mono 16-bit samples.
_PCM16_RATE = 24_000


def _pcm16_to_wav(pcm: bytes) -> bytes:
    """Wrap headerless `pcm16` samples in a WAV header, dropping a trailing half sample."""
    pcm = pcm[: len(pcm) - len(pcm) % 2]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_PCM16_RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()


def _audio_attachment(data: bytes, requested_mime: str | None) -> Attachment:
    """Wrap a whole returned clip as one attachment.

    Requested headerless `pcm16` becomes WAV, since few players or models read raw PCM;
    other headerless audio stays raw, since its sample rate is unknown.
    """
    mime = _clip_mime(data, requested_mime)
    if mime == requested_mime == "audio/pcm":
        return Attachment.from_bytes(_pcm16_to_wav(data), mime_type="audio/wav")
    return Attachment.from_bytes(data, mime_type=mime)


def _check_structured_finish(finish_reason: str | None) -> None:
    """Raise when a structured reply ended early, since its JSON is likely incomplete.

    Args:
        finish_reason: The `finish_reason` litellm reported for the turn, if any.

    Raises:
        ModelError: If `finish_reason` shows the model stopped before finishing.
    """
    cause = INCOMPLETE_FINISH_REASONS.get(finish_reason or "")
    if cause is not None:
        raise ModelError(
            reason=f"The structured reply {cause} (finish_reason={finish_reason!r}), "
            "so it cannot be parsed into the output schema."
        )


def _echo_reasoning(base: Dict[str, Any], msg: Message) -> None:
    """Echo reasoning/thinking back to the provider on every assistant turn, not just
    the tool-call branch's raw copy. litellm turns `thinking_blocks` into signed
    provider content blocks (which Anthropic requires to keep a thinking turn valid)
    and harmlessly ignores `reasoning_content`.
    """
    if not isinstance(msg, AssistantMessage):
        return
    if msg.thinking_blocks is not None:
        base["thinking_blocks"] = msg.thinking_blocks
    if msg.reasoning_content is not None:
        base["reasoning_content"] = msg.reasoning_content


class _StreamedMedia:
    """Collects the audio and images a stream returns, delta by delta.

    With `keep=False` it ignores every delta, for a reply that cannot hold media.
    """

    def __init__(self, audio_mime: str | None, *, keep: bool = True) -> None:
        self._keep = keep
        self._requested_mime = audio_mime
        self._audio_mime = audio_mime or "audio/pcm"
        self._audio = bytearray()
        self._images: List[Attachment] = []
        self.spoken = ""

    def feed(self, delta: Any, *, speak: bool = True) -> List[str | MediaChunk]:
        """Record the media in one stream delta and return what to yield.

        An audio transcript is the reply's text, so it is yielded as `str` chunks and kept in
        `spoken`, unless `speak` is False because the model already wrote text.
        """
        items: List[str | MediaChunk] = []
        if not self._keep:
            return items
        audio = _field(delta, "audio")
        if audio is not None:
            transcript = _field(audio, "transcript") or ""
            if transcript and speak:
                self.spoken += transcript
                items.append(transcript)
            data = _decode_audio(_field(audio, "data"))
            if data:
                if not self._audio:
                    self._audio_mime = _clip_mime(data, self._requested_mime)
                self._audio += data
                items.append(MediaChunk(data=data, mime_type=self._audio_mime))
        for image in _image_attachments(_field(delta, "images")):
            self._images.append(image)
            # A URL image has no bytes to stream; the final `Response` still holds it.
            if image.data is not None and image.mime_type is not None:
                items.append(MediaChunk(data=image.data, mime_type=image.mime_type))
        return items

    @property
    def attachments(self) -> List[Attachment]:
        """The whole turn's media: the audio as one attachment, then the images."""
        audio = bytes(self._audio)
        return [
            *([_audio_attachment(audio, self._requested_mime)] if audio else []),
            *self._images,
        ]


class StreamedToolCall(BaseModel):
    tool: ToolCall
    args: str | None = Field(default=None)  # accumulating string of arguments (in json)

    def load_args(self):
        try:
            self.tool.arguments = json.loads(self.args) if self.args else {}
        except JSONDecodeError as e:
            raise ValueError(
                f"Failed to decode tool call arguments: {str(e)}",
            )


class LiteLLMWrapper(ModelBase, ABC):
    """
    A large base class that wraps around a litellm model.

    Note that the model object should be interacted with via the methods provided in the wrapper class:
    - `chat`
    - `structured`
    - `chat_with_tools`
    - `astream_chat` (and the other `astream_*` per-call streaming methods)

    Each individual API should implement the required `abstract_methods` in order to allow users to interact with a
    model of that type.
    """

    _COMMON_HYPERPARAMETERS = (
        "temperature",
        "top_p",
        "max_tokens",
        "frequency_penalty",
        "presence_penalty",
        "reasoning_effort",
        "service_tier",
        "verbosity",
    )

    # Attachment modalities sent to the provider; others fail before the call, since
    # some litellm transforms drop parts they don't know. Providers widen it once checked.
    _ACCEPTED_MODALITIES: ClassVar[frozenset[Modality]] = frozenset(
        {"image", "document"}
    )

    def __init__(
        self,
        model_name: str,
        api_base: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        reasoning_effort: Literal["none", "minimal", "low", "medium", "high"]
        | None = None,
        service_tier: str | None = None,
        verbosity: Literal["low", "medium", "high"] | None = None,
        retry_approach: RetryApproach | None = None,
        builtin_tools: Sequence[BuiltInTool] | None = None,
        **kwargs: Any,
    ):
        """Initialize the litellm-backed model wrapper.

        Most callers construct a provider subclass (e.g. `rt.llm.OpenAILLM`) instead of
        this base class directly; see `ProviderLLMWrapper.__init__` for the full
        per-hyperparameter description of the common hyperparameters below (`top_p`,
        `max_tokens`, `frequency_penalty`, `presence_penalty`, `reasoning_effort`,
        `service_tier`, `verbosity`) and their known provider gotchas.

        Raises:
            UnsupportedHyperparameterError: If a common hyperparameter isn't supported
                by `model_name` (per litellm's schema or the manual denylist in
                `llm/models/_hyperparameter_support.py`).
            MutuallyExclusiveHyperparametersError: If two common hyperparameters can't
                be combined for this provider (currently: Anthropic `temperature` +
                `top_p`).
            BuiltInToolNotSupportedError: If a tool in `builtin_tools` has no form on
                this provider, or litellm's catalog says `model_name` cannot search.
            WebSearchOptionsNotSupportedError: If `web_search_options` is passed for a
                model that does not accept it.
            WebSearchDeclaredTwiceError: If a web search is asked for both in
                `builtin_tools` and as `web_search_options`.

        Note:
            No client-side validation of hyperparameter *values* is performed —
            invalid values are passed through as-is and surface as a provider-native
            error, except `verbosity`, which at least one provider (OpenAI) silently
            accepts even when invalid.
        """
        super().__init__(retry_approach=retry_approach)
        self._model_name = model_name
        self.api_base = api_base
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.reasoning_effort = reasoning_effort
        self.service_tier = service_tier
        self.verbosity = verbosity
        self.builtin_tools: Tuple[BuiltInTool, ...] = tuple(builtin_tools or ())
        self._extra_completion_kwargs = kwargs
        self._validate_web_search_declared_once()
        self._validate_common_hyperparameter_support()
        self._builtin_tool_payloads = self._translate_builtin_tools()

    def _validate_web_search_declared_once(self) -> None:
        """Reject a web search asked for as a built-in tool and as `web_search_options`.

        litellm appends its translation of `web_search_options` to the tools already in
        the request, so the provider would be sent the same search tool twice, with the
        settings on only one of them. Only a `WebSearch` counts here; a raw tool entry
        is sent exactly as given, and is the caller's to keep consistent.

        Raises:
            WebSearchDeclaredTwiceError: If both were given.
        """
        if "web_search_options" not in self._extra_completion_kwargs:
            return
        if any(isinstance(tool, WebSearch) for tool in self.builtin_tools):
            raise WebSearchDeclaredTwiceError(self._model_name)

    def _validate_common_hyperparameter_support(self) -> None:
        provider = (
            self.model_provider().lower() if hasattr(self, "model_provider") else None
        )
        if provider is None:
            return
        for name in self._COMMON_HYPERPARAMETERS:
            value = getattr(self, name)
            if value is not None and not is_hyperparameter_supported(
                self._model_name, provider, name
            ):
                raise UnsupportedHyperparameterError(self._model_name, name, value)

        hyperparameters_set = frozenset(
            name
            for name in self._COMMON_HYPERPARAMETERS
            if getattr(self, name) is not None
        )
        conflict = find_mutually_exclusive_conflict(provider, hyperparameters_set)
        if conflict:
            raise MutuallyExclusiveHyperparametersError(
                self._model_name,
                sorted(conflict),
                {name: getattr(self, name) for name in conflict},
            )

        if "web_search_options" in self._extra_completion_kwargs:
            if not is_hyperparameter_supported(
                self._model_name, provider or "", "web_search_options"
            ):
                raise WebSearchOptionsNotSupportedError(self._model_name)

    def _translate_builtin_tools(self) -> Tuple[Dict[str, Any], ...]:
        """The `builtin_tools` as this provider declares them, in the order they were given.

        Raises:
            BuiltInToolNotSupportedError: If a tool has no form on this provider, or
                litellm's catalog says this model cannot run it.
        """
        provider = (
            self.model_provider().lower() if hasattr(self, "model_provider") else ""
        )
        payloads: List[Dict[str, Any]] = []
        for tool in self.builtin_tools:
            if isinstance(tool, WebSearch) and model_rejects_web_search(
                self._model_name
            ):
                raise BuiltInToolNotSupportedError(
                    self._model_name,
                    type(tool).__name__,
                    "litellm's model catalog says it cannot search the web",
                )
            payload = to_provider_tool(tool, provider)
            if payload is None:
                raise BuiltInToolNotSupportedError(
                    self._model_name,
                    type(tool).__name__,
                    "railtracks does not translate it for this provider yet; pass the "
                    "provider's own tool entry as a dict instead",
                )
            payloads.append(payload)
        return tuple(payloads)

    def _completion_model_name(self) -> str:
        """The model string the call is made with; a provider overrides it to pick a route."""
        return self._model_name

    def _base_completion_kwargs(self) -> Dict[str, Any]:
        """Common kwargs shared by both `_invoke` and `_ainvoke`, merged in only if set."""
        kwargs: Dict[str, Any] = dict(self._extra_completion_kwargs)
        for name in (
            "api_base",
            "api_key",
            "temperature",
            "top_p",
            "max_tokens",
            "frequency_penalty",
            "presence_penalty",
            "reasoning_effort",
            "service_tier",
            "verbosity",
        ):
            value = getattr(self, name)
            if value is not None:
                kwargs[name] = value
        return kwargs

    @overload
    def _invoke(
        self,
        messages: MessageHistory,
        *,
        response_format: Any | None = ...,
        tools: list[Tool] | None = ...,
        stream: Literal[True],
    ) -> Tuple[CustomStreamWrapper, float]: ...

    @overload
    def _invoke(
        self,
        messages: MessageHistory,
        *,
        response_format: Any | None = ...,
        tools: list[Tool] | None = ...,
        stream: Literal[False] = ...,
    ) -> Tuple[ModelResponse, float]: ...

    def _call_provider(self, completion_function: Callable[[], _T]) -> _T:
        """Run the provider call, translating litellm's exceptions into ours.

        Classification must stay *outside* the retry wrapper: retry approaches match on
        litellm's own exception types, so translating earlier would stop retries firing.
        """
        try:
            if self.retry_approach is not None:
                return self.retry_approach.call_with_retry(completion_function)
            return completion_function()
        except ProviderError:
            # Already ours. `RetryError` in particular must keep its type, since that is
            # how callers detect exhausted retries.
            raise
        except Exception as e:
            provider_error = classify_provider_error(e)
            if provider_error is None:
                raise
            raise provider_error(str(e)) from e

    def _invoke(
        self,
        messages: MessageHistory,
        *,
        response_format: Any | None = None,
        tools: list[Tool] | None = None,
        stream: bool = False,
    ) -> Tuple[CustomStreamWrapper | ModelResponse, float]:
        """
        Internal helper that:
          1. Converts MessageHistory
          2. Merges default kwargs
          3. Calls litellm.completion

        This is a *blocking* call. Streaming rides litellm's synchronous
        `completion(stream=True)` API (bridged onto the event loop by `_bridge_sync_stream`);
        run it in a worker thread (e.g. `asyncio.to_thread`) from async contexts.

        Args:
            messages: The message history to send to the model.
            response_format: An optional response format (e.g. a pydantic schema).
            tools: The tools to make available to the model, if any.

        Returns:
            A `(completion, time)` tuple. When `stream=True`, `completion` is a
            `CustomStreamWrapper` and `time` is the request start time; when `stream=False`,
            `completion` is a `ModelResponse` and `time` is the completion latency. The
            overloads narrow the return type from the `stream` literal.
        """
        start_time = time.time()
        litellm_messages = [self._to_litellm_message(m) for m in messages]
        merged = self._base_completion_kwargs()

        if response_format is not None:
            merged["response_format"] = response_format

        if tools is not None or self._builtin_tool_payloads:
            # The provider's own tools follow the agent's, in the order declared.
            merged["tools"] = [
                *(_to_litellm_tool(t) for t in tools or []),
                *(dict(payload) for payload in self._builtin_tool_payloads),
            ]

        effective_reasoning_effort = default_reasoning_effort_for_tools(
            self._model_name,
            merged.get("reasoning_effort"),
            # #1394 is a conflict with function tools on `/v1/chat/completions`, so the
            # provider's own tools do not count towards it.
            has_tools=tools is not None,
        )
        if effective_reasoning_effort is not None:
            merged["reasoning_effort"] = effective_reasoning_effort

        if stream:
            # Some providers (e.g. Anthropic) only emit a usage chunk when this is set;
            # litellm passes it through to every provider, so it is always safe to send.
            merged.setdefault("stream_options", {"include_usage": True})

        def completion_function():
            return litellm.completion(
                model=self._completion_model_name(),
                messages=litellm_messages,
                stream=stream,
                **merged,
            )

        completion = self._call_provider(completion_function)

        if isinstance(completion, CustomStreamWrapper):
            return completion, start_time
        else:
            completion_time = time.time() - start_time
            return completion, completion_time

    def _output_audio_mime(self) -> str | None:
        """The MIME type of the audio this model was asked to return, from its `audio` option.

        None for a format railtracks does not know, so the audio's type is sniffed instead.
        """
        audio = self._extra_completion_kwargs.get("audio")
        audio_format = audio.get("format") if isinstance(audio, Mapping) else None
        if not isinstance(audio_format, str):
            return None
        return _OUTPUT_AUDIO_MIME_TYPES.get(audio_format.strip().lower())

    def _output_media(self, message: Any) -> Tuple[List[Attachment], str]:
        """Read the audio and images on a litellm message, with the audio's transcript."""
        media = _image_attachments(_field(message, "images"))
        audio = _field(message, "audio")
        if audio is None:
            return media, ""
        data = _decode_audio(_field(audio, "data"))
        if data:
            media.insert(0, _audio_attachment(data, self._output_audio_mime()))
        return media, _field(audio, "transcript") or ""

    # ================ START Streaming Handlers ===============
    async def _bridge_sync_stream(
        self,
        make_stream: Callable[[], Generator[StreamItem, None, Response]],
    ) -> AsyncGenerator[StreamItem, None]:
        """
        Run a *blocking* sync stream on a dedicated worker thread and surface its items as an
        async generator, without blocking the event loop.

        litellm's synchronous `completion(stream=True)` is better maintained than its async
        counterpart (the async path is prone to leaking noisy logs/warnings), so railtracks
        streams on the sync API and bridges the blocking iterator here. A single worker thread
        owns the underlying network stream for its whole lifetime — it is created, iterated,
        and closed on that one thread, so the stream object is never touched from more than one
        thread — while items are handed to the event loop through a thread-safe queue.

        Args:
            make_stream: A zero-arg factory (run *on the worker thread*) that opens the request
                and returns the sync `_stream_handler_base` generator of `str` and
                `MediaChunk` items followed by a final `Response`.

        Yields:
            StreamItem: chunks as they arrive, then the terminal `Response`.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()
        stop = threading.Event()

        worker = asyncio.ensure_future(
            asyncio.to_thread(self._pump_sync_stream, make_stream, loop, queue, stop)
        )
        try:
            while True:
                item = await queue.get()
                if item is _STREAM_DONE:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield cast(StreamItem, item)
        finally:
            # On early break, signal the worker to stop and retrieve its result so a late
            # failure isn't reported as "exception never retrieved" (via the helper, since a
            # cancelled worker has nothing to retrieve).
            stop.set()
            if worker.done():
                _retrieve_worker_exception(worker)
            else:
                worker.add_done_callback(_retrieve_worker_exception)

    @staticmethod
    def _pump_sync_stream(
        make_stream: Callable[[], Generator[StreamItem, None, Response]],
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[Any],
        stop: threading.Event,
    ) -> None:
        """Worker-thread half of `_bridge_sync_stream`.

        Opens, iterates, and closes the blocking stream entirely on the calling thread (so the
        network stream object is never touched from more than one thread), marshaling each item
        or a terminal `_STREAM_DONE` / exception  back to the loop thread via `queue`.
        """
        try:
            gen = make_stream()
        except BaseException as exc:  # noqa: BLE001 - marshaled to the consumer
            loop.call_soon_threadsafe(queue.put_nowait, exc)
            return
        try:
            for item in gen:
                loop.call_soon_threadsafe(queue.put_nowait, item)
                if stop.is_set():
                    break
        except BaseException as exc:  # noqa: BLE001 - marshaled to the consumer
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        else:
            loop.call_soon_threadsafe(queue.put_nowait, _STREAM_DONE)
        finally:
            gen.close()

    def _stream_handler_base(
        self,
        raw: CustomStreamWrapper,
        start_time: float,
        output_schema: Type[_TBaseModel] | None = None,
    ) -> Generator[StreamItem, None, Response]:
        """Turn a litellm stream into railtracks stream items.

        Yields each text delta as a `str` and each piece of audio or image output as a
        `MediaChunk`, then one final `Response` holding the whole turn, media included.
        """
        # Structured output is a pydantic model, which holds no media.
        media = _StreamedMedia(self._output_audio_mime(), keep=output_schema is None)
        accumulated_content = ""
        # Accumulate the human-readable reasoning text here; the signed `thinking_blocks`
        # are reassembled from the raw chunks after the stream drains (see below).
        accumulated_reasoning = ""
        # Whether any delta carried thinking blocks; gates the post-drain reassembly so a
        # non-reasoning stream never pays for it.
        saw_thinking_blocks = False
        # Sources a built-in search cited, from the deltas that carry them.
        citations: List[Citation] = []

        # Keep every raw chunk so litellm can reassemble the signed thinking blocks
        # for us once the stream drains (see `_assemble_thinking_blocks`).
        raw_chunks: List[Any] = []

        # fall back on empty message info if we don't get one from the stream.
        message_info = MessageInfo()
        # Calls still accumulating argument fragments, keyed by their stream index, and calls
        # already retired because their index got reused by a later call.
        active_tool_calls: Dict[int, StreamedToolCall] = {}
        completed_tool_calls: List[StreamedToolCall] = []
        stream_finished = False
        finish_reason: str | None = None

        for chunk in raw:
            raw_chunks.append(chunk)
            # Usage rides a separate chunk that different providers place differently
            # (alongside or after the `finish_reason` chunk), so take it wherever it turns up.
            if getattr(chunk, "usage", None) is not None:
                message_info = self.extract_message_info(
                    chunk, time.time() - start_time, requested_model=self._model_name
                )

            if stream_finished or not chunk.choices:
                # Keep draining so a trailing usage chunk is still seen.
                continue

            choice = chunk.choices[0]

            reasoning_delta = getattr(choice.delta, "reasoning_content", None)
            if reasoning_delta:
                accumulated_reasoning += reasoning_delta
            if getattr(choice.delta, "thinking_blocks", None):
                saw_thinking_blocks = True
            _extend_citations(citations, choice.delta)

            if choice.delta.tool_calls:
                # Some providers batch several calls into a single delta, so every entry
                # has to be consumed rather than just the first.
                for call in choice.delta.tool_calls:
                    self._handle_tool_call_delta(
                        call, active_tool_calls, completed_tool_calls
                    )

            # A delta can carry text beside tool calls, so it is read either way.
            if choice.delta.content:
                content = self._handle_content_delta(choice.delta.content)
                accumulated_content += content
                yield content

            yield from media.feed(choice.delta, speak=not accumulated_content)

            # Some providers put the last delta on the chunk that ends the turn.
            if self._is_stream_finished(choice):
                stream_finished = True
                finish_reason = choice.finish_reason

        # Finalize outside the loop so a stream that ends without a `finish_reason` chunk
        # still reports the calls it accumulated instead of silently dropping them.
        tools = self._finalize_remaining_tool_calls(
            active_tool_calls, completed_tool_calls
        )

        # Anthropic streams thinking as unsigned per-delta fragments with the signature
        # in a final block, so we let litellm's merge reassemble them from the raw chunks
        # rather than concatenating ourselves (see `_assemble_thinking_blocks`). Skipped
        # entirely when the stream carried no thinking blocks.
        thinking_blocks = (
            self._assemble_thinking_blocks(raw_chunks) if saw_thinking_blocks else None
        )

        _log_incomplete_finish(finish_reason, self._model_name)
        # The reply's text is exactly what streamed: any transcript spoken before the text.
        r = self._prepare_response(
            accumulated_content=media.spoken + accumulated_content,
            tools=tools,
            output_schema=output_schema,
            message_info=message_info,
            reasoning_content=accumulated_reasoning or None,
            thinking_blocks=thinking_blocks,
            citations=citations or None,
            finish_reason=finish_reason,
            media=media.attachments,
        )

        yield r
        return r

    @staticmethod
    def _assemble_thinking_blocks(raw_chunks: list) -> list[dict] | None:
        """Rebuild the signed `thinking_blocks` from the collected stream chunks.

        We hand the raw chunks back to litellm's own `stream_chunk_builder`, which
        merges the per-delta thinking fragments into whole, signed blocks (and drops
        blocks that unsigned providers never sign). A reassembly failure degrades to
        `None` (dropping only the thinking blocks, never the answer) and is logged
        rather than breaking the stream.
        """
        if not raw_chunks:
            return None
        try:
            built = litellm.stream_chunk_builder(chunks=raw_chunks)
            if built is None:
                return None
            blocks = getattr(built.choices[0].message, "thinking_blocks", None)
            return blocks or None
        except Exception as e:
            logger.debug("Failed to reassemble streamed thinking blocks: %r", e)
            return None

    def _prepare_response(
        self,
        *,
        accumulated_content: str,
        tools: list[ToolCall],
        output_schema: type[BaseModel] | None,
        message_info: MessageInfo,
        reasoning_content: str | None = None,
        thinking_blocks: list[dict] | None = None,
        citations: list[Citation] | None = None,
        finish_reason: str | None = None,
        media: Sequence[Attachment] = (),
    ) -> Response:
        """
        Build the final `Response` from what a stream accumulated.

        This function handles the normalization of the different response `content` types.
        Any `reasoning_content`/`thinking_blocks`/`citations` accumulated from the
        stream are attached to the built assistant message, and any audio and images
        become parts of it, as on the non-streaming paths. A plain reply with no text
        or media whose `finish_reason` shows it ended early gets `None` content, as the
        non-streaming paths do, and a structured one raises `ModelError` instead of
        failing to parse.
        """
        message_info.finish_reason = finish_reason
        structured_response: BaseModel | None = None

        if output_schema is not None:
            _check_structured_finish(finish_reason)
            structured_response = output_schema(**json.loads(accumulated_content))

        message: AssistantMessage[Any]
        if structured_response is not None:
            message = AssistantMessage(content=structured_response)
        else:
            message = AssistantMessage(
                content=_turn_content(
                    accumulated_content,
                    finish_reason,
                    media=media,
                    calls=tools,
                )
            )

        message.reasoning_content = reasoning_content
        message.thinking_blocks = thinking_blocks
        message.citations = citations
        return Response(message=message, message_info=message_info)

    def _is_stream_finished(self, choice) -> bool:
        """Check if the stream has finished.

        Any `finish_reason` the provider sets ends the turn. Matching on the reason itself
        would be provider-specific, and would drop the tool calls already accumulated by a
        truncated (`length`) or content-filtered turn.
        """
        return bool(choice.finish_reason)

    def _finalize_remaining_tool_calls(
        self,
        active_tool_calls: dict[int, StreamedToolCall],
        completed_tool_calls: Iterable[StreamedToolCall] = (),
    ) -> list[ToolCall]:
        """Parse the accumulated streamed tool calls and return them in the order the
        model emitted them.
        """
        tools: list[ToolCall] = []
        for tool_data in (*completed_tool_calls, *active_tool_calls.values()):
            if tool_data.args is not None:
                tool_data.load_args()
            tools.append(tool_data.tool)

        return tools

    def _handle_tool_call_delta(
        self,
        call,
        active_tool_calls: dict[int, StreamedToolCall],
        completed_tool_calls: list[StreamedToolCall] | None = None,
    ):
        """Process a tool call delta from the stream."""
        call_index = getattr(call, "index", None) or 0

        if call.id:  # New tool call starting
            self._start_new_tool_call(
                call, call_index, active_tool_calls, completed_tool_calls
            )
        else:  # Continue streaming arguments
            self._continue_tool_call_arguments(call, call_index, active_tool_calls)

    def _start_new_tool_call(
        self,
        call,
        call_index: int,
        active_tool_calls: dict[int, StreamedToolCall],
        completed_tool_calls: list[StreamedToolCall] | None = None,
    ):
        """Start a new tool call, retiring any previous one at the same index."""
        # A provider may reuse an index for a subsequent call; move the previous occupant to
        # the completed list.
        previous = active_tool_calls.pop(call_index, None)
        if previous is not None and completed_tool_calls is not None:
            completed_tool_calls.append(previous)

        # OpenAI and Anthropic send the id and name first and stream the arguments, whereas
        # Gemini packs the entire call+args into this one delta. Seeding from
        # `call.function.arguments` covers both.
        active_tool_calls[call_index] = StreamedToolCall(
            tool=ToolCall(identifier=call.id, name=call.function.name, arguments={}),
            args=(call.function.arguments or "") if call.function else "",
        )

    def _continue_tool_call_arguments(
        self, call, call_index: int, active_tool_calls: dict[int, StreamedToolCall]
    ):
        """Continue accumulating arguments for an existing tool call."""
        if call_index in active_tool_calls and call.function.arguments:
            active_tool_calls[call_index].args += call.function.arguments

    def _handle_content_delta(self, content) -> str:
        """Process content delta and return validated content string."""
        assert isinstance(content, str), "Content is not string"
        return content or ""

    # ================ END Streaming Handlers ===============

    # ================ START Per-call Streaming LLM calls ===============
    # These implement the ModelBase._astream_* extension points. Each one requests a streamed
    # response and returns an async generator yielding `str` and `MediaChunk` items followed by
    # a single final `Response`. They ride litellm's synchronous `completion(stream=True)` API, bridged onto the
    # event loop by `_bridge_sync_stream` (a dedicated worker thread), so the loop never blocks.

    async def _astream_chat(
        self, messages: MessageHistory
    ) -> AsyncGenerator[StreamItem, None]:
        def _open() -> Generator[StreamItem, None, Response]:
            raw, start_time = self._invoke(messages, stream=True)
            assert isinstance(raw, CustomStreamWrapper), (
                f"did not return streamed response, instead {type(raw)}"
            )
            return self._stream_handler_base(raw, start_time)

        async for item in self._bridge_sync_stream(_open):
            yield item

    async def _astream_chat_with_tools(
        self, messages: MessageHistory, tools: List[Tool]
    ) -> AsyncGenerator[StreamItem, None]:
        def _open() -> Generator[StreamItem, None, Response]:
            raw, start_time = self._invoke(messages, tools=tools, stream=True)
            assert isinstance(raw, CustomStreamWrapper), (
                f"did not return streamed response, instead {type(raw)}"
            )
            return self._stream_handler_base(raw, start_time)

        async for item in self._bridge_sync_stream(_open):
            yield item

    async def _astream_structured(
        self, messages: MessageHistory, schema: Type[BaseModel]
    ) -> AsyncGenerator[StreamItem, None]:
        def _open() -> Generator[StreamItem, None, Response]:
            raw, start_time = self._invoke(
                messages, response_format=schema, stream=True
            )
            assert isinstance(raw, CustomStreamWrapper), (
                f"did not return streamed response, instead {type(raw)}"
            )
            return self._stream_handler_base(raw, start_time, schema)

        async for item in self._bridge_sync_stream(_open):
            yield item

    def supports_streamed_tool_calling(self) -> bool:
        """Whether litellm can stream tool calls for this model.

        The catalog is only trusted for the models it actually covers, since a model it holds
        no metadata for would come back as unsupported. Those attempt the stream instead.
        """
        if not _model_in_litellm_catalog(self._model_name):
            return True
        return litellm.utils.supports_native_streaming(
            self._model_name, None
        ) and litellm.supports_function_calling(model=self._model_name)

    # ================ END Per-call Streaming LLM calls ===============

    # ================ START Base Handlers ==================

    def _chat_handle_base(self, raw: ModelResponse, info: MessageInfo):
        message = raw["choices"][0]["message"]
        finish_reason = raw.choices[0].finish_reason
        info.finish_reason = finish_reason
        _log_incomplete_finish(finish_reason, self._model_name)
        media, transcript = self._output_media(message)
        assistant_msg = _attach_provider_metadata(
            AssistantMessage(
                content=_turn_content(
                    message["content"],
                    finish_reason,
                    media=media,
                    transcript=transcript,
                )
            ),
            message,
        )
        return Response(message=assistant_msg, message_info=info)

    def _structured_handle_base(
        self,
        raw: ModelResponse,
        info: MessageInfo,
        schema: Type[BaseModel],
    ) -> Response:
        message = raw["choices"][0]["message"]
        finish_reason = raw.choices[0].finish_reason
        info.finish_reason = finish_reason
        _log_incomplete_finish(finish_reason, self._model_name)
        _check_structured_finish(finish_reason)
        parsed = schema(**json.loads(message["content"]))
        assistant_msg = _attach_provider_metadata(
            AssistantMessage(content=parsed), message
        )
        return Response(message=assistant_msg, message_info=info)

    def _chat_with_tools_handler_base(
        self, raw: ModelResponse, info: MessageInfo
    ) -> Response:
        """
        Handle the response from litellm.completion when using tools.
        """
        choice = raw.choices[0]
        info.finish_reason = choice.finish_reason
        _log_incomplete_finish(choice.finish_reason, self._model_name)

        media, transcript = self._output_media(choice.message)
        if not choice.message.tool_calls:
            # A turn without tool calls is a plain reply whatever its finish_reason, as in
            # the streaming path; a cut-off or filtered reply keeps any text it has.
            assistant_msg = _attach_provider_metadata(
                AssistantMessage(
                    content=_turn_content(
                        choice.message.content,
                        choice.finish_reason,
                        media=media,
                        transcript=transcript,
                    )
                ),
                choice.message,
            )
            return Response(message=assistant_msg, message_info=info)

        calls: List[ToolCall] = []
        for tc in choice.message.tool_calls or []:
            args = json.loads(tc.function.arguments)
            calls.append(
                ToolCall(identifier=tc.id, name=tc.function.name or "", arguments=args)
            )

        # Keep any text the model returned alongside the tool calls (e.g. "I will
        # check the weather in London for you"), it is part of the answer.
        assistant_msg = _attach_provider_metadata(
            AssistantMessage(
                content=_turn_content(
                    choice.message.content,
                    choice.finish_reason,
                    media=media,
                    transcript=transcript,
                    calls=calls,
                )
            ),
            choice.message,
        )

        # Preserve the raw litellm message so that provider-specific metadata
        # (e.g. Gemini thought_signature) is round-tripped back verbatim.
        assistant_msg.raw_litellm_message = choice.message
        return Response(message=assistant_msg, message_info=info)

    # ================ END Base Handlers ===============

    # ================ START Sync LLM calls ===============

    def _chat(self, messages: MessageHistory) -> Response:
        response, time = self._invoke(messages=messages)
        return self._chat_handle_base(
            response, self.extract_message_info(response, time)
        )

    def _structured(
        self, messages: MessageHistory, schema: Type[BaseModel]
    ) -> Response:
        try:
            model_resp, time = self._invoke(messages, response_format=schema)
            return self._structured_handle_base(
                model_resp,
                self.extract_message_info(model_resp, time),
                schema,
            )
        except JSONDecodeError as jde:
            raise jde
        except ProviderError:
            # Already classified by `_call_provider`. Re-wrapping as a `ModelError` would
            # erase the type callers branch on (timeout / rate limit / auth / exhausted
            # retries), leaving structured output as the one path that cannot be handled.
            raise
        except Exception as e:
            raise ModelError(
                reason="Structured LLM call failed",
                message_history=messages,
            ) from e

    def _chat_with_tools(self, messages: MessageHistory, tools: List[Tool]) -> Response:
        """
        Chat with the model using tools.

        Args:
            messages: The message history to use as context
            tools: The tools to make available to the model

        Returns:
            A Response containing either plain assistant text or ToolCall(s).
        """
        resp, time = self._invoke(messages, tools=tools)
        return self._chat_with_tools_handler_base(
            resp, self.extract_message_info(resp, time)
        )

    # ================ END Sync LLM calls ===============

    # ================ START Async LLM calls ===============
    # litellm's async API (`acompletion`) is intentionally not used: its sync counterpart is
    # better maintained and does not leak the noisy logs/warnings the async path is prone to.
    # The async surface is preserved by running the blocking sync calls on a worker thread
    # (`asyncio.to_thread`), exactly as the framework's buffered node path already does.

    async def _achat(self, messages: MessageHistory) -> Response:
        return await asyncio.to_thread(self._chat, messages)

    async def _astructured(
        self, messages: MessageHistory, schema: Type[BaseModel]
    ) -> Response:
        return await asyncio.to_thread(self._structured, messages, schema)

    async def _achat_with_tools(
        self, messages: MessageHistory, tools: List[Tool]
    ) -> Response:
        return await asyncio.to_thread(self._chat_with_tools, messages, tools)

    # ================ END Async LLM calls ===============

    def __str__(self) -> str:
        parts = self._model_name.split("/", 1)
        if len(parts) == 2:
            return f"LiteLLMWrapper(provider={parts[0]}, name={parts[1]})"
        return f"LiteLLMWrapper(name={self._model_name})"

    def model_name(self) -> str:
        """
        Returns the model name.
        """
        return self._model_name

    def _to_litellm_content(
        self, parts: Sequence[ContentPart]
    ) -> str | List[Dict[str, Any]]:
        """Build the litellm content for a message's text and attachments.

        Text-only content is sent as one string. Content with attachments is sent as a
        list of content parts in the message's order; empty text parts are left out,
        since some providers reject them. Tool calls are left out too; they go in the
        message's `tool_calls` field.
        """
        if not any(isinstance(part, Attachment) for part in parts):
            return content_text(parts)
        return [
            self._to_content_part(part)
            if isinstance(part, Attachment)
            else {"type": "text", "text": part}
            for part in parts
            if isinstance(part, Attachment) or (isinstance(part, str) and part)
        ]

    def _to_content_part(self, attachment: Attachment) -> Dict[str, Any]:
        """Build the litellm content part for one attachment.

        Override this to change how a provider sends one kind of part.

        Raises:
            AttachmentNotSupportedError: If the attachment's modality is not in
                `_ACCEPTED_MODALITIES`.
            ValueError: If the attachment is a PDF and litellm's catalog says the
                model does not take PDF input.
        """
        modality = attachment.modality
        # Checked before any builder, so an attachment that isn't sent is never base64-encoded.
        if modality not in self._ACCEPTED_MODALITIES:
            accepted = ", ".join(sorted(self._ACCEPTED_MODALITIES))
            hint = (
                " Render the PDF pages to images first."
                if modality == "document"
                else ""
            )
            raise AttachmentNotSupportedError(
                self._model_name,
                attachment.mime_type,
                f"{type(self).__name__} sends {accepted} attachments, not {modality}.{hint}",
            )
        # Models missing from litellm's catalog (custom deployments) skip the check.
        if (
            modality == "document"
            and _model_in_litellm_catalog(self._model_name)
            and not litellm.utils.supports_pdf_input(self._model_name)
        ):
            raise ValueError(
                f"Model {self._model_name!r} does not support PDF attachments. "
                "Use a PDF-capable model or render the PDF pages to images first."
            )
        return _CONTENT_PART_BUILDERS[modality](attachment)

    def _to_litellm_message(self, msg: Message) -> Dict[str, Any]:
        """
        Convert your Message (UserMessage, AssistantMessage, ToolMessage) into
        the simple dict format that litellm.completion expects.
        """
        base: Dict[str, Any] = {"role": msg.role}
        tool_calls = msg.tool_calls
        # handle the special case where the message is a tool so we have to link it to the tool id.
        if isinstance(msg, ToolMessage):
            base["name"] = msg.name
            base["tool_call_id"] = msg.tool_call_id
            base["content"] = self._to_litellm_content(msg.content)
        elif tool_calls:
            # Send back any text that came with the tool calls so the model sees
            # its own full turn on the next request.
            base["content"] = self._to_litellm_content(_sent_parts(msg))
            base["tool_calls"] = [
                ChatCompletionMessageToolCall(
                    function=Function(
                        arguments=tool_call.arguments, name=tool_call.name
                    ),
                    id=tool_call.identifier,
                    type="function",
                )
                for tool_call in tool_calls
            ]
            # Copy provider-specific metadata (e.g. Gemini thought_signature)
            # from the raw litellm message without returning it wholesale,
            # since msg.content may have been truncated and returning the raw
            # message would re-introduce tool_call_ids that lack responses.
            raw = getattr(msg, "raw_litellm_message", None)
            if raw is not None:
                _standard_fields = {
                    "role",
                    "content",
                    "tool_calls",
                    "function_call",
                    "name",
                    "audio",
                    "images",
                }
                raw_dict = (
                    raw
                    if isinstance(raw, dict)
                    else vars(raw)
                    if hasattr(raw, "__dict__")
                    else {}
                )
                for key, value in raw_dict.items():
                    if key not in _standard_fields and value is not None:
                        base[key] = value
        elif isinstance(msg.content, BaseModel):
            # searlize base model to string before passing along
            base["content"] = msg.content.model_dump_json()
        elif isinstance(msg.content, list):
            base["content"] = self._to_litellm_content(_sent_parts(msg))
        else:
            base["content"] = msg.content

        _echo_reasoning(base, msg)
        return base

    @classmethod
    def extract_message_info(
        cls,
        model_response: ModelResponse | ModelResponseStream,
        latency: float,
        requested_model: str | None = None,
    ) -> MessageInfo:
        """
        Create a Response object from a ModelResponse.

        Args:
            model_response (ModelResponse): The response from the model.
            latency (float): The latency of the response in seconds.
            requested_model (str | None): The model string the call was made with.
                Only needed on streamed responses, where litellm leaves `response_cost`
                unset and the cost has to be priced from the usage chunk; the model name the
                provider reports back lacks the routing prefix.

        Returns:
            MessageInfo: An object containing the details about the message info.
        """
        # litellm does not statically type these attributes (usage/_hidden_params are set
        # dynamically), so we go through Any; _return_none_on_error absorbs absent fields.
        raw: Any = model_response
        input_tokens = _return_none_on_error(lambda: raw.usage.prompt_tokens)
        output_tokens = _return_none_on_error(lambda: raw.usage.completion_tokens)
        model_name = _return_none_on_error(lambda: raw.model)
        system_fingerprint = _return_none_on_error(lambda: raw.system_fingerprint)
        total_cost = _return_none_on_error(lambda: raw._hidden_params["response_cost"])
        if total_cost is None:
            # Streamed responses carry no cost; usage pricing keeps cache discounts.
            total_cost = _return_none_on_error(
                lambda: litellm.completion_cost(
                    completion_response=raw, model=requested_model or raw.model
                )
            )

        return MessageInfo(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency=latency,
            model_name=model_name,
            total_cost=total_cost,
            system_fingerprint=system_fingerprint,
        )


_T = TypeVar("_T")


def _return_none_on_error(func: Callable[[], _T]) -> _T | None:
    try:
        return func()
    except:  # noqa: E722
        return None
