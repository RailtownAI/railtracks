# Token Estimates

`estimate_tokens` tells you roughly how many input tokens a request will use before you send it. Use it to decide whether to trim a long history, summarize older turns, or switch to a model with a larger context window. It needs no API key and makes no provider call.

```python
--8<-- "docs/scripts/documentation/token_estimation.py:estimate"
```

Pass the history exactly as the model would receive it. An agent adds its `system_message` to the front of the history, so include it when you estimate for an agent. Pass the agent's tool schemas as `tools` (`[t.tool_info() for t in Agent.tool_nodes()]`), since tool definitions often take up a large share of the prompt.

`estimate_tokens` is available on every `rt.llm` provider model except `AppleFMLLM` and the `EchoLLM` test model, which do not run through litellm.

## How accurate is it?

Treat the result as an approximation and leave headroom. The count comes from [`litellm.token_counter`](https://docs.litellm.ai/docs/completion/token_usage), which uses the exact tokenizer only for OpenAI models. For other providers, including Anthropic and Gemini, it substitutes a similar tokenizer, so the count can differ from what the provider counts and bills.

The exact count arrives with the response, as `response.message_info.input_tokens`.

## Things to know

- **Images** are counted at litellm's flat default per image, so no image is downloaded to measure it.
- **Attachments** the model does not accept raise the same error the call would (`AttachmentNotSupportedError`, or a `ValueError` for a PDF on a model without PDF input).
- **Model names containing `llama-3`** (for example `groq/llama-3.3-70b-versatile`) make litellm load its Llama 3 tokenizer from Hugging Face, which downloads it the first time. Set `litellm.disable_hf_tokenizer_download = True` to count those with tiktoken instead.
