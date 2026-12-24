We currently support connecting to different available LLMs through the following providers:

- **OpenAI** - GPT models
- **Anthropic** - Claude models
- **Gemini** - Google's Gemini models
- **xAI** - Grok models

Take a look at the examples below to see how using different providers look for achieving the same task.

=== "OpenAI"
    
    ```python
    --8<-- "docs/scripts/providers.py:open_ai"
    ```

=== "Anthropic"

    ```python
    --8<-- "docs/scripts/providers.py:anthropic"
    ```

=== "Gemini"

    ```python
    --8<-- "docs/scripts/providers.py:gemini"
    ```

=== "xAI"

    ```python
    --8<-- "docs/scripts/providers.py:xai"
    ```
    
??? info "Environment Variables Configuration"
    Make sure you set the appropriate environment variable keys for your specific provider. By default, Railtracks uses the [`python-dotenv`](https://pypi.org/project/python-dotenv/) framework to load environment variables from a `.env` file.

## OpenAI: Responses and Chat Completions

`OpenAILLM` calls OpenAI's [Responses API](https://developers.openai.com/api/reference/resources/responses) by default. It uses the older Chat Completions API only when a call needs it:

| Chat Completions is used for | Why |
|---|---|
| A custom `api_base` or `client`, or `OPENAI_BASE_URL` pointing somewhere other than OpenAI | Many compatible servers only offer Chat Completions |
| Audio and search models, such as `gpt-audio-1.5` | They need Chat Completions |
| `frequency_penalty`, `presence_penalty`, `seed`, `stop`, `n`, `logprobs`, `logit_bias`, `prediction`, `audio` or `modalities` | The Responses API has no equivalent, so Railtracks logs a warning and keeps the setting working |

To choose the API yourself, pass `endpoint`:

```python
llm = rt.llm.OpenAILLM("gpt-6-luna", endpoint="chat_completions")
```

`endpoint="responses"` also works with a custom `api_base`, if your server supports it. Combining it with one of the settings above raises `UnsupportedHyperparameterError` when the model is called.

On the Responses API, `max_tokens` below 16 is raised to 16. Pass settings directly rather than inside `extra_body`, where they may not take effect.

!!! info "Stored requests"
    OpenAI stores Responses API requests unless told not to. Railtracks sends `store=False` on this route. Pass `store=True` to `OpenAILLM` to keep them.

!!! warning "Tools and reasoning"
    For `gpt-5.4` and newer, OpenAI doesn't allow function tools together with active reasoning on Chat Completions:

    - With `endpoint="chat_completions"` and no `reasoning_effort`, calls with tools run without reasoning.
    - If you set a `reasoning_effort` other than `"none"`, calls with tools go to the Responses API, and settings such as `seed` don't apply to them. OpenAI stores these calls unless you pass `store=False`.
    - Connect to a gateway with `api_base` and `api_key`, not only a `client`. Those moved calls ignore `client` and would go to OpenAI instead.

    On either API, setting `temperature` or `top_p` without a `reasoning_effort` turns reasoning off for calls with tools, because these models only accept sampling settings without reasoning.
