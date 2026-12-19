Traditionally, LLMs map text input to text output. Newer multimodal foundation models can accept additional modalities such as images and, in some cases, audio.

There are also many scenarios where you generate non‑text outputs from text prompts (images or speech) using diffusion models or Text-to-Speech (TTS) models. Below is an illustration of the input/output permutations across the three common modalities. This is by no means a comprehensive coverage on all of the different pathways possible but should serve to illustrate the overall pattern.

```mermaid
flowchart LR
    %% Inputs
    T_IN[Text]
    I_IN["Image"]
    A_IN["Audio"]
    ADD((+))

    %% Outputs
    T_OUT>"Text"]
    T_OUT2>"Text"]
    I_OUT>"Image"]
    I_OUT2>"Image"]
    A_OUT>"Audio"]
    A_OUT2>"Audio"]

    %% Paths / Models
    LLM{{"LLM"}}
    TTS{{"Text-to-Audio"}}
    TTS2{{"Text-to-Audio"}}
    MLLM{{"Multimodal LLM"}}
    DIFF{{"Diffusion Models"}}
    I2I{{"Diffusion Models/GANs/VAEs"}}

    %% Connections
    T_IN --> LLM --> T_OUT
    T_IN --> TTS --> A_OUT
    T_IN --> ADD
    I_IN --> ADD
    A_IN --> ADD
    A_IN --> T_OUT2
    ADD --> MLLM
    MLLM --> DIFF --> I_OUT
    MLLM --> TTS2 --> A_OUT2
    MLLM --> T_OUT2
    I_IN --> I2I --> I_OUT2

    %% === COLOR THEMING ===
    %% (Separate comments — not inline)

    classDef text fill:#60A5FA,fill-opacity:0.3
    classDef image fill:#34D399,fill-opacity:0.3
    classDef audio fill:#FBBF24,fill-opacity:0.3
    classDef model fill:#FECACA,fill-opacity:0.3
    classDef add fill:#BFDBFE,fill-opacity:0.3

    %% Apply consistent color classes
    class T_IN,T_OUT,T_OUT2 text;
    class I_IN,I_OUT,I_OUT2 image;
    class A_IN,A_OUT,A_OUT2 audio;
    class ADD add;
    class LLM,VLM,T2I,TTS,TTS2,A2T,MLLM_TI,MLLM_TA,MLLM,DIFF,I2I model;

```

As you can imagine, covering all of these different paths while maintaining a relatively flexbile and developer friendly public API for any framework would be challening. Therefore, currently for the agents built using our framework we support **text**, **images**, **PDF documents**, **audio** and **video** for input, and **text**, plus **audio** and **images** from models that produce them, as output (see [Audio and image output](#audio-and-image-output)). A model that cannot produce an output itself can still be wrapped in a **`Tool`**, such as an image generation model the agent calls.

If you would like to see other modalities supported on either input or output side of the equation, we'd welcome your contributions or discussions for such feature requests.

---
## Text
**Text** is the default modality supported in Railtracks. No special operations are needed and you can simply follow the rest of the docs.

---
## Image
Given the LLM powering your agent, you can pass image inputs to your multimodal agent. The only required step is to construct a `UserMessage` and pass in the parameter `attachment`

```python
--8<-- "docs/scripts/multimodal.py:public_url"
```
The `attachment` parameter takes a file path, URL, base64 string, data URI, raw bytes, an [`Attachment`](#the-attachment-object), or a list of them. Raw bytes are passed to `Attachment.from_bytes`. We currently support the following:

- Both file and web URLs of images, such as `jpeg`, `png`, `gif`, `webp` and `avif`. Most providers accept only the first four: OpenAI, Anthropic and Gemini reject `avif`, but some OpenAI-compatible servers accept it.
- A base64 string or data URI of the image

A local file's type is read from its first bytes, then from its extension, so a JPEG saved as `.png` is still sent as `image/jpeg`. A local image in any other format (such as BMP, HEIC, SVG or ICO) raises a `ValueError`, because most providers reject it; to send one anyway, use `Attachment.from_bytes` with an explicit `mime_type`. A web URL without a file extension (for example a CDN link) is passed to the provider as an image. A URL whose extension names a text or Office document file (such as `.txt` or `.docx`) raises a `ValueError`. With `trust_urls=True`, a URL without an image or PDF extension is HEAD-probed first, and an image, PDF, audio or video type the server reports wins, for example a thumbnail service that renders a frame from a `.mp4` path.

---
## PDF documents
PDF input works through the same `attachment` parameter. The provider must natively support PDF input (currently OpenAI's `gpt-5.x` family, Anthropic's Claude models and Gemini, via the `file` content block); other providers will reject the request.

```python
--8<-- "docs/scripts/multimodal.py:pdf_local"
```

Supported PDF sources:

- Local PDF files (the type is read from the file's first bytes, then its extension, so a PDF saved without a `.pdf` extension still works)
- Base64-encoded PDF payloads or full `data:application/pdf;base64,...` URIs
- URLs ending in `.pdf`, **only with `trust_urls=True`**

PDFs reach the provider inline as base64, so Railtracks downloads a PDF URL in your process before the call. That download is opt-in, and only for URLs you trust (see [Attachment URLs in production](#attachment-urls-in-production)):

```python
--8<-- "docs/scripts/multimodal.py:pdf_url"
```

### Tuning the fetch timeout and size limit

The HEAD probe and PDF download share a per-request timeout that defaults to 10 seconds. Raise it via `attachment_timeout` for large PDFs over slow links. The download stops once it passes `attachment_max_mb` (32 MB by default) and raises a `ValueError`, so a very large or never-ending response cannot exhaust memory:

```python
--8<-- "docs/scripts/multimodal.py:pdf_timeout"
```

Both settings only apply when `trust_urls=True`. With `trust_urls=False`, Railtracks itself makes no network requests. With `trust_urls=True`, it makes none for local files, data URIs and image URLs with a recognized extension.

---
## Detail level (image and video)
Images and videos accept an optional `detail=` hint that controls how closely the model inspects
them. Pass `"low"`, `"high"` or `"auto"` to any of the three `Attachment` constructors, or to
`attachment=` through an explicit `Attachment` object:

```python
from railtracks.llm import Attachment, UserMessage

# High detail for a diagram, low detail for a thumbnail in the same message
thumbnail = Attachment("thumb.png", detail="low")
diagram   = Attachment("diagram.png", detail="high")
message   = UserMessage("Compare these.", attachment=[thumbnail, diagram])
```

The hint is translated per provider before it reaches the wire:

| Provider | `"low"` | `"high"` | `"auto"` |
|---|---|---|---|
| OpenAI (`image_url`) | `"low"` | `"high"` | `"auto"` |
| Gemini (`image_url` / `file`) | `"low"` | `"high"` | omitted |
| Others | omitted | omitted | omitted |

`None` (the default) is always omitted, letting the provider choose. `"auto"` is forwarded to
providers that honour it (OpenAI), while on Gemini it is silently dropped, so it is omitted
rather than sent as an unknown value.

On Gemini 2.x the per-request resolution is set once for the whole request from the highest
`detail` value across all parts, not per attachment. Gemini 3+ supports per-attachment resolution.

`detail=` raises a `ValueError` at construction if the attachment's modality is not `"image"` or
`"video"` (audio, PDFs and other files do not support it).

---
## Audio and video
Audio and video files go through the same `attachment` parameter, from a local file, raw bytes, a base64 string, a data URI or a URL:

```python
--8<-- "docs/scripts/multimodal.py:audio_video"
```

Railtracks sends each attachment as the content part providers expect:

| Attachment | Sent as |
|---|---|
| Image | `image_url` |
| Audio | `input_audio`, with the base64 bytes and a format such as `mp3` or `wav`. An audio URL is sent as a `file` part, since `input_audio` needs the bytes. |
| Video, PDF or any other file | `file`, with the MIME type as its `format` |

Each provider class sends only the modalities checked against its litellm route. Anything else raises `AttachmentNotSupportedError` before the call, because some litellm transforms drop parts they don't know, and the model would then answer without the attachment:

| Provider class | Image | PDF | Audio | Video | Other files |
|---|---|---|---|---|---|
| `GeminiLLM` | Yes | Yes | Yes | Yes | Yes |
| `OpenAILLM` | Yes | Yes | Audio models only (such as `gpt-audio-mini`), `wav` and `mp3` | No | No |
| `OllamaLLM` | Yes | No | No | No | No |
| `XAILLM` | Yes | No | No | No | No |
| `AppleFMLLM` | No | No | No | No | No |
| Others (`AnthropicLLM`, `AzureAILLM`, OpenAI-compatible, ...) | Yes | Yes | No | No | No |

The model itself must still support what is sent: a PDF to a model without PDF input, or audio to an OpenAI model that isn't an audio model, is rejected by litellm's catalog check or by the provider.

---
## Audio and image output

Some models reply with audio or images, such as OpenAI's audio models or Gemini's image models. Ask for it with the provider's own options, which railtracks passes through to the model:

```python
--8<-- "docs/scripts/multimodal.py:audio_output"
```

The reply holds the media as [`Attachment`](#the-attachment-object) parts after its text, so read it with `.attachments`. An audio reply with no text of its own takes the audio's transcript as its text, so `.text` gives what the model said. When the conversation continues, railtracks sends an assistant turn back as its text only. OpenAI and Anthropic do not accept the model's audio or images there, and Gemini needs a signature on each image that railtracks does not keep yet. To receive the media as it is generated, see [Streaming audio and images](../../../integrations/llms/streaming.md#streaming-audio-and-images).

---

## Text and attachments in order
`attachment=` places every attachment after the text. When the position matters, for example "this chart, then that one", pass the content as a list of text and `Attachment`s instead. The model receives them in that order:

```python
--8<-- "docs/scripts/multimodal.py:interleaved"
```

A message's `content` is always such a list: `UserMessage("Hi").content` is `["Hi"]`, and `UserMessage("Describe this.", attachment="cat.png").content` is `["Describe this.", Attachment(...)]`. Read `.text` for the text parts joined with newlines and `.attachments` for the attachments in order. `attachment=` still works, and its attachments go after whatever `content` holds.

Every message follows the same rule. A `SystemMessage` holds text parts only, a `ToolMessage` holds the tool's text and attachments, and an assistant turn that calls tools holds the text the model spoke and its `ToolCall`s, in order, such as `["Let me check.", ToolCall(...)]`. Read the calls with `.tool_calls`.

An agent takes the same list as its input and wraps it in one `UserMessage`:

```python
--8<-- "docs/scripts/multimodal.py:interleaved_agent"
```

A text-only message is still sent to the provider as one string. A message with attachments is sent as one content part per item, in order; empty text parts are left out, since some providers reject them.

---
## Attachment URLs in production

Railtracks doesn't check where an attachment URL points. Who downloads it depends on the attachment:

| Attachment | Downloaded by |
|---|---|
| Local file, base64 or data URI | Nobody. Railtracks reads the file or uses the bytes as they are. |
| Image URL | The provider, in most cases. When the provider can't take the URL, litellm (which Railtracks uses to call providers) downloads it in your process first, whatever `trust_urls` is set to: every image URL for Gemini, and `http://` URLs for Anthropic. litellm refuses URLs that point at a non-public address. |
| Audio or video URL | The provider. Railtracks passes the URL as is. For Gemini, litellm downloads `http://` URLs in your process first, while `https://` URLs go to Gemini. |
| PDF URL, or the HEAD probe of a URL without an image or PDF extension | Railtracks, in your process, only with `trust_urls=True`. There is no address check, so internal and `localhost` URLs work. |

A typical path from development to production:

1. **While building**, pass local file paths or bytes.
2. **For URLs you trust**, such as your own storage, an internal server or test fixtures, set `trust_urls=True`.
3. **When URLs come from end users**, download them in your app, apply your own URL rules and content moderation, then pass the bytes. This is also how to attach an image from an internal host that litellm would refuse:

```python
--8<-- "docs/scripts/multimodal.py:production_fetch"
```

litellm's check can be changed with `litellm.user_url_allowed_hosts` (hosts it should allow) and `litellm.user_url_validation` (on by default). Both apply to the whole process.

When the PDF download fails, the error shows the URL without its credentials or query string, so signed URLs don't end up in logs. Errors raised by litellm or the provider can still include the full URL.

---
## The `Attachment` object
Every attachment becomes an `rt.llm.Attachment`. Build one yourself when you already have the bytes in memory, or when a URL has no extension to tell its type:

```python
--8<-- "docs/scripts/multimodal.py:attachment_object"
```

| Constructor | Use it for |
|---|---|
| `Attachment(source)` | A file path, URL, base64 string or data URI, exactly as `attachment=` takes them |
| `Attachment.from_bytes(data, mime_type=None, filename=None)` | Bytes already in memory, such as a screenshot or a generated chart |
| `Attachment.from_url(url, mime_type=None, filename=None, trust_urls=False, ...)` | A URL whose type you know; `mime_type` skips the extension check and the HEAD probe |

For files and bytes, the MIME type comes from, in order: the `mime_type` you pass, the content's first bytes, then the file extension. `from_bytes` raises a `ValueError` when none of them identify the type. For URLs it comes from the `mime_type` you pass, then an image or PDF extension, then the HEAD probe when `trust_urls=True`, then an audio or video extension.

Each attachment exposes:

| Attribute | Meaning |
|---|---|
| `modality` | `"image"`, `"audio"`, `"video"`, `"document"` (a PDF) or `"file"` (any other type) |
| `mime_type` | For example `"image/png"`; `None` for a URL of unknown type, which is sent as an image |
| `filename` | The file name, when one is known |
| `size` | Size in bytes; `None` for a URL that is passed to the provider as is |
| `sha256` | Hex SHA-256 of the bytes, the same whichever way they were loaded; `None` for such URLs |
| `data` | The raw bytes; `None` for such URLs |
| `base64` / `encoding` | The bytes as plain base64 / as a `data:` URI, built on each read; `None` for such URLs |
| `detail` | `"low"`, `"high"`, `"auto"` or `None`; see [Detail level](#detail-level-image-and-video) |

A local file, base64 string or data URI is read once when the attachment is created and kept as raw bytes, so changing the file afterwards does not change the attachment. The base64 that providers need is built from those bytes on each request. Two attachments are equal when they hold the same bytes (or the same URL), MIME type and `detail` level.

!!! note "Other files"
    Files other than images, PDFs, audio and video (text, Office documents and so on) need `from_bytes` or `from_url` with an explicit `mime_type`; a path, URL or base64 string of one raises a `ValueError`. They are sent as a `file` part, which only `GeminiLLM` sends.
