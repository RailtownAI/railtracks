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

## Blocking model calls

Railtracks runs buffered agent model calls, LiteLLM's async wrappers and its streaming bridge on a dedicated thread pool. Each process shares one pool across flows and event loops. A stream holds one worker until its blocking iterator finishes. When all workers are busy, additional model calls queue up. Synchronous tools can still use the event loop's default executor.

Set `RAILTRACKS_MODEL_CALL_WORKERS` to a positive integer before the first blocking model call. The default is 64 workers, created on demand. For example, to limit each process to eight concurrent blocking model calls, set `RAILTRACKS_MODEL_CALL_WORKERS=8` in your environment.

If you previously used `loop.set_default_executor()` to tune model concurrency, move that limit to `RAILTRACKS_MODEL_CALL_WORKERS`. Cancelling a wait does not stop a request already running on a worker.
