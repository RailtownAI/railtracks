# Token Estimation

After a call, `response.message_info` reports the tokens the provider actually billed. To know the size of a request **before** sending it, for example to check it against a context window or a budget, use `estimate_tokens`.

The provider wrappers (`OpenAILLM`, `AnthropicLLM`, `GeminiLLM` and the others that call a hosted or local model through LiteLLM) have an `estimate_tokens` method that takes the same `MessageHistory` you would send:

```python
--8<-- "docs/scripts/documentation/token_estimation.py:from_model"
```

Pass `tools=` with the same list of tools you would give the call to include their definitions in the count.

Without a model object, call `rt.llm.estimate_tokens` with a model name and either plain text or messages in the OpenAI chat format:

```python
--8<-- "docs/scripts/documentation/token_estimation.py:from_name"
```

Counting runs locally and needs no API key. It selects the tokenizer from the model name rather than assuming an OpenAI encoding.

!!! note "It is an estimate"
    The count covers input tokens only. Providers that do not publish a tokenizer are approximated, and attachments are counted with per-part defaults, so the number can differ from the usage the provider reports. Use `response.message_info` for exact figures after the call.

## Unknown models

A model name the tokenizer catalog does not know raises `ModelNotFoundError` instead of returning a count from a default tokenizer:

```python
--8<-- "docs/scripts/documentation/token_estimation.py:unknown_model"
```

This includes custom deployment names. For those, call `rt.llm.estimate_tokens` with the name of the underlying model.
