# StripOldMedia

A model can receive the same attachment on every call in a long conversation. Use `StripOldMedia` in `model_middleware=` to replace older attachments with short text placeholders before each request. Enable it when the agent can work from earlier descriptions and no longer needs the original files.

This example uses the offline `EchoLLM` to show what reaches the model. The chart stays in the conversation even after it leaves the request.

```python
--8<-- "docs/scripts/prebuilt_middleware.py:strip_old_media"
```

Each user message starts a turn. Assistant replies, tool calls and tool results belong to the same turn until the next user message. A long tool loop therefore keeps the current turn's media. Set `keep_last_turns=0` to apply the filter even to the latest turn.

By default the filter applies to every attachment. Use `StripOldMedia(keep_last_turns=3, modalities=["audio", "video"])` to keep images, PDF documents and other files in every turn. The available modalities are `image`, `audio`, `video`, `document` and `file`. An empty list leaves every attachment in place.

Each placeholder stays in its original position. The model and per-call events see the filtered request, while the agent's message history retains the original attachments. Place this middleware before other model middleware that should see the shorter request.
