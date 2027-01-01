import asyncio
import base64
import os
from unittest.mock import MagicMock, patch

import litellm
import pytest
import requests
from railtracks.llm._exceptions import ProviderError
from railtracks.llm.history import MessageHistory
from railtracks.llm.message import AssistantMessage, Attachment, UserMessage
from railtracks.llm.models._model_exception_base import (
    AttachmentNotSupportedError,
    ModelError,
)
from railtracks.llm.models.local.ollama import OllamaLLM

# TODO: Remove with the notices in 1.5.0.
pytestmark = pytest.mark.filterwarnings(r"ignore:.*in railtracks 1\.5\.0:FutureWarning")


@pytest.fixture
def mock_response():
    """Fixture for mocking successful API response"""
    mock = MagicMock()
    mock.json.return_value = {"models": [{"name": "test-model"}, {"name": "llama2"}]}
    mock.raise_for_status.return_value = None
    return mock


@pytest.fixture
def mock_failed_response():
    """Fixture for mocking failed API response"""
    mock = MagicMock()
    mock.raise_for_status.side_effect = requests.exceptions.RequestException(
        "Connection failed"
    )
    return mock


def _show_response(capabilities=None, template=None):
    """A mocked `/api/show` response; leave `capabilities` out to mimic older servers."""
    show = {}
    if capabilities is not None:
        show["capabilities"] = capabilities
    if template is not None:
        show["template"] = template
    mock = MagicMock()
    mock.json.return_value = show
    return mock


PDF_DATA_URI = (
    "data:application/pdf;base64,"
    + base64.b64encode(b"%PDF-1.4\n%fake pdf\n%%EOF").decode()
)
IMAGE_DATA_URI = "data:image/png;base64,iVBORw0KGgo="


@pytest.mark.parametrize(
    "attachment,mime_type",
    [
        (PDF_DATA_URI, "application/pdf"),
        (Attachment.from_bytes(b"wav", mime_type="audio/wav"), "audio/wav"),
    ],
    ids=["pdf", "audio"],
)
def test_non_image_attachment_rejected(mock_response, attachment, mime_type):
    """Only images are sent: litellm's Ollama transform drops other parts (#1628)."""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
    message = UserMessage(content="Summarize this.", attachment=[attachment])

    with pytest.raises(AttachmentNotSupportedError, match=mime_type) as exc:
        ollama._to_litellm_message(message)
    assert isinstance(exc.value, ModelError)
    assert isinstance(exc.value, ValueError)


def test_pdf_in_history_fails_chat_before_completion(mock_response):
    """A PDF anywhere in the history fails the whole request without calling the model."""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
    messages = MessageHistory(
        [
            UserMessage(
                content="Here is the paper.",
                attachment=[IMAGE_DATA_URI, PDF_DATA_URI],
            ),
            AssistantMessage(content="Got it."),
            UserMessage(content="Summarize it."),
        ]
    )

    with patch.object(litellm, "completion") as mock_completion:
        with pytest.raises(AttachmentNotSupportedError):
            ollama.chat(messages)
    mock_completion.assert_not_called()


def test_image_attachment_kept(mock_response):
    """Image attachments still serialize as image_url on Ollama."""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
    message = UserMessage(content="View this image.", attachment=[IMAGE_DATA_URI])

    litellm_message = ollama._to_litellm_message(message)

    assert litellm_message["content"][1] == {
        "type": "image_url",
        "image_url": {"url": IMAGE_DATA_URI},
    }


def test_model_type():
    """Test the model_type class method"""
    assert OllamaLLM.model_gateway() == "Ollama"


def test_init_success(mock_response):
    """Test successful initialization of Ollama"""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
        assert ollama.model_name() == "ollama_chat/test-model"
        assert ollama.domain == "http://localhost:11434"


def test_init_with_custom_domain(mock_response):
    """Test initialization with custom domain"""
    custom_domain = "http://custom-domain:11434"
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model", domain="custom", custom_domain=custom_domain)
        assert ollama.domain == custom_domain


def test_temperature_passed_to_litellm_completion(mock_response):
    """Assert that when OllamaLLM is created with temperature, it is passed to litellm.completion."""
    with patch("requests.get", return_value=mock_response):
        with patch.object(litellm, "completion") as mock_completion:
            mock_completion.return_value = litellm.utils.ModelResponse(
                choices=[{"message": {"content": "ok"}}]
            )
            ollama = OllamaLLM("test-model", temperature=0.7)
            messages = MessageHistory([UserMessage(content="test message")])
            ollama.chat(messages)
            mock_completion.assert_called_once()
            assert mock_completion.call_args.kwargs.get("temperature") == 0.7


def test_init_model_not_available(mock_response):
    """Test initialization with unavailable model"""
    with patch("requests.get", return_value=mock_response):
        with pytest.raises(ProviderError) as exc_info:
            OllamaLLM("unavailable-model")
        assert "not available on server" in str(exc_info.value)


def test_init_connection_error(mock_failed_response):
    """Test initialization with connection error"""
    with patch("requests.get", return_value=mock_failed_response):
        with pytest.raises(requests.exceptions.RequestException):
            OllamaLLM("test-model")


def test_run_check_success(mock_response):
    """Test successful API check"""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
        # Should not raise any exception
        ollama._run_check("api/tags")


def test_run_check_connection_error(mock_failed_response):
    """Test API check with connection error"""
    with patch(
        "requests.get",
        side_effect=requests.exceptions.RequestException("Connection failed"),
    ):
        with pytest.raises(requests.exceptions.RequestException):
            OllamaLLM("test-model")


@pytest.mark.parametrize("call", ["sync", "async"])
def test_chat_with_tools_unsupported(mock_response, call):
    """A model the server doesn't list as tool-capable can't be called with tools."""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
    messages = MessageHistory([UserMessage(content="test message")])

    with patch("requests.post", return_value=_show_response(["completion"])):
        with patch.object(litellm, "completion") as mock_completion:
            with pytest.raises(ProviderError) as exc_info:
                if call == "sync":
                    ollama.chat_with_tools(messages, [])
                else:
                    asyncio.run(ollama.achat_with_tools(messages, []))
    assert "does not support function calling" in str(exc_info.value)
    mock_completion.assert_not_called()


def test_model_name_extraction(mock_response):
    """Test model name extraction from full path"""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("ollama/test-model")
        assert ollama.model_name() == "ollama_chat/test-model"
        ollama2 = OllamaLLM("test-model")
        assert ollama2.model_name() == "ollama_chat/test-model"
        ollama3 = OllamaLLM("ollama_chat/test-model")
        assert ollama3.model_name() == "ollama_chat/test-model"


def test_init_with_auto_domain_missing_env(mock_response):
    """Test initialization with auto domain but missing environment variable"""
    with patch("requests.get", return_value=mock_response):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ProviderError) as exc_info:
                OllamaLLM("test-model", domain="auto")
            assert "OLLAMA_HOST environment variable not set" in str(exc_info.value)


def test_init_with_custom_domain_missing_env(mock_response):
    """Test initialization with custom domain but missing environment variable"""
    with patch("requests.get", return_value=mock_response):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ProviderError) as exc_info:
                OllamaLLM("test-model", domain="auto")
            assert "OLLAMA_HOST environment variable not set" in str(exc_info.value)


def test_init_with_default_domain(mock_response):
    """Test initialization with default domain setting"""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model", domain="default")
        assert ollama.domain == "http://localhost:11434"


def test_init_with_auto_domain(mock_response):
    """Test initialization with auto domain"""
    custom_domain = "http://custom-domain:11434"
    with patch("requests.get", return_value=mock_response):
        with patch.dict(os.environ, {"OLLAMA_HOST": custom_domain}):
            ollama = OllamaLLM("test-model", domain="auto")
            assert ollama.domain == custom_domain


def test_init_with_custom_domain_missing_arg(mock_response):
    """Test initialization with custom domain but missing custom_domain argument"""
    with patch("requests.get", return_value=mock_response):
        with pytest.raises(ProviderError) as exc_info:
            OllamaLLM("test-model", domain="custom")
        assert "Custom domain must be provided" in str(exc_info.value)


def test_tools_survive_litellm_param_dropping(mock_response):
    """The routed model name must keep `tools` in the outgoing request (#1457)."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
    provider, model = ollama.model_name().split("/", 1)
    optional_params = litellm.utils.get_optional_params(
        model=model, custom_llm_provider=provider, tools=tools
    )
    assert "tools" in optional_params


def test_function_calling_support_checked_against_catalog_name(mock_response):
    """Without capabilities or a template, the check falls back to litellm's `ollama/` name."""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
    with patch("requests.post", return_value=_show_response()):
        with patch(
            "railtracks.llm.models.local.ollama.supports_function_calling",
            return_value=True,
        ) as mock_supports:
            with patch.object(litellm, "completion") as mock_completion:
                mock_completion.return_value = litellm.utils.ModelResponse(
                    choices=[{"message": {"content": "ok"}}]
                )
                ollama.chat_with_tools(MessageHistory([UserMessage(content="hi")]), [])
    assert mock_supports.call_args.kwargs["model"] == "ollama/test-model"


def test_custom_domain_trailing_slash_stripped(mock_response):
    """A trailing slash on `custom_domain` doesn't double up in request paths."""
    with patch("requests.get", return_value=mock_response) as mock_get:
        ollama = OllamaLLM(
            "test-model", domain="custom", custom_domain="http://gpu-box:11434/"
        )
    assert ollama.domain == "http://gpu-box:11434"
    mock_get.assert_called_once_with("http://gpu-box:11434/api/tags", timeout=10)
    with patch(
        "requests.post", return_value=_show_response(["completion", "tools"])
    ) as mock_post:
        with patch.object(litellm, "completion") as mock_completion:
            mock_completion.return_value = litellm.utils.ModelResponse(
                choices=[{"message": {"content": "ok"}}]
            )
            ollama.chat_with_tools(MessageHistory([UserMessage(content="hi")]), [])
    assert mock_post.call_args.args[0] == "http://gpu-box:11434/api/show"
    assert mock_completion.call_args.kwargs["api_base"] == "http://gpu-box:11434"


def test_tool_support_read_from_configured_server_once(mock_response):
    """The capability check asks the configured server, and only on the first tool call."""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM(
            "test-model", domain="custom", custom_domain="http://gpu-box:11434"
        )
    with patch(
        "requests.post", return_value=_show_response(["completion", "tools"])
    ) as mock_post:
        with patch.object(litellm, "completion") as mock_completion:
            mock_completion.return_value = litellm.utils.ModelResponse(
                choices=[{"message": {"content": "ok"}}]
            )
            for _ in range(2):
                ollama.with_options({"seed": 1}).chat_with_tools(
                    MessageHistory([UserMessage(content="hi")]), []
                )
                ollama.chat_with_tools(MessageHistory([UserMessage(content="hi")]), [])
    mock_post.assert_called_once_with(
        "http://gpu-box:11434/api/show", json={"model": "test-model"}, timeout=10
    )


@pytest.mark.parametrize(
    "template,supported",
    [
        (
            "{{ if .Tools }}<tools>{{ range .Tools }}{{ . }}{{ end }}</tools>{{ end }}",
            True,
        ),
        ("{{ .System }} You can't use tools here. {{ .Prompt }}", False),
    ],
    ids=["uses-tools", "mentions-tools-only"],
)
def test_tool_support_read_from_template_on_older_servers(
    mock_response, template, supported
):
    """Without capabilities, tool support comes from the template, never litellm's localhost probe."""
    with patch("requests.get", return_value=mock_response):
        ollama = OllamaLLM("test-model")
    with patch("requests.post", return_value=_show_response(template=template)):
        with patch(
            "railtracks.llm.models.local.ollama.supports_function_calling"
        ) as mock_supports:
            assert ollama._model_supports_tools() is supported
    mock_supports.assert_not_called()


@pytest.mark.parametrize(
    "domain_kwargs,env,expected",
    [
        ({}, {}, "http://localhost:11434"),
        (
            {"domain": "custom", "custom_domain": "http://gpu-box:11434"},
            {},
            "http://gpu-box:11434",
        ),
        (
            {"domain": "auto"},
            {"OLLAMA_HOST": "http://env-box:11434"},
            "http://env-box:11434",
        ),
    ],
    ids=["default", "custom", "auto"],
)
def test_completion_sent_to_configured_domain(
    mock_response, domain_kwargs, env, expected
):
    """Completions go to the same server the startup check used."""
    with patch.dict(os.environ, env):
        with patch("requests.get", return_value=mock_response):
            ollama = OllamaLLM("test-model", **domain_kwargs)
    with patch.object(litellm, "completion") as mock_completion:
        mock_completion.return_value = litellm.utils.ModelResponse(
            choices=[{"message": {"content": "ok"}}]
        )
        ollama.chat(MessageHistory([UserMessage(content="hi")]))
    assert mock_completion.call_args.kwargs["api_base"] == expected


@pytest.mark.parametrize(
    "model_name,listed_name",
    [
        ("llama3", "llama3:latest"),
        ("ollama/llama3", "llama3:latest"),
        ("llama3:8b", "llama3:8b"),
        (
            "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M",
            "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M",
        ),
        ("registry.local:5000/team/model", "registry.local:5000/team/model:latest"),
    ],
    ids=["untagged", "prefixed-untagged", "tagged", "namespaced", "registry-port"],
)
def test_model_found_under_server_listing_name(model_name, listed_name):
    """A model name matches its `/api/tags` entry, untagged and namespaced names included."""
    listing = MagicMock()
    listing.json.return_value = {"models": [{"name": listed_name}]}
    with patch("requests.get", return_value=listing):
        OllamaLLM(model_name)


def test_untagged_name_does_not_match_other_tags():
    """An untagged name means `:latest`, not any tag of that model."""
    listing = MagicMock()
    listing.json.return_value = {"models": [{"name": "llama3:8b"}]}
    with patch("requests.get", return_value=listing):
        with pytest.raises(ProviderError, match="not available on server"):
            OllamaLLM("llama3")


@pytest.mark.parametrize(
    "ollama_host,expected",
    [
        ("0.0.0.0:11434", "http://127.0.0.1:11434"),
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("[::]:11434", "http://[::1]:11434"),
        ("http://0.0.0.0:11434", "http://127.0.0.1:11434"),
        (":11435", "http://127.0.0.1:11435"),
        ("gpu-box:8080", "http://gpu-box:8080"),
        ("10.0.0.5:11434", "http://10.0.0.5:11434"),
        ("[::1]:11434", "http://[::1]:11434"),
        ("proxy-box:8080/ollama/", "http://proxy-box:8080/ollama"),
        ("http://gpu-box:11434", "http://gpu-box:11434"),
        ("https://ollama.example.com/", "https://ollama.example.com"),
    ],
)
def test_auto_domain_reads_ollama_host_like_ollama(
    mock_response, ollama_host, expected
):
    """`OLLAMA_HOST` may omit the scheme and port, as Ollama's own CLI allows, and a
    bind-all address connects through loopback."""
    with patch.dict(os.environ, {"OLLAMA_HOST": ollama_host}):
        with patch("requests.get", return_value=mock_response) as mock_get:
            ollama = OllamaLLM("test-model", domain="auto")
    assert ollama.domain == expected
    mock_get.assert_called_once_with(f"{expected}/api/tags", timeout=10)
