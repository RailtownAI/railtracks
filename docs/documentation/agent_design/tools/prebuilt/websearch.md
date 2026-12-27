# Web Search Tooling

A common need for an agent is to look things up on the live web. Railtracks provides a built-in web search tool you can drop into your agent right away.

There are two ways to get there, and they are good at different things. `WebSearchToolSet`, below, is a function tool: it runs in your process, against the search service you choose, and every search is another trip through the agent loop. [The provider's own search](#the-providers-own-search) runs on the provider's side during the model call: it needs no second API key, the model can search several times within one call, and the reply comes back with its sources. Reach for the toolset when the search service, its results or its page fetching have to be yours, and for the provider's search when you just want the model to look things up.

## Usage

The default web-search backends rely on optional dependencies in the `websearch` extra, so install it before constructing `WebSearchToolSet`:

```bash
pip install "railtracks[websearch]"
# or
uv pip install "railtracks[websearch]"
```

This installs the default search and fetch dependencies (`tavily-python`, `httpx`, and `trafilatura`). Even if you swap in another backend such as `BraveSearch`, the fetch side still relies on the same HTTP/text-extraction packages, so the extra is still required.

Adding the web search tool to your agent is super easy.

```python
--8<-- "docs/scripts/websearch.py:websearch"
```

You will usually want to tell the agent how to use the tools in your prompt. We provide a helper that returns a ready-made guidance string:

```python
--8<-- "docs/scripts/websearch.py:websearch_prompt"
```

## The Tools

The toolset exposes three tools to the agent:

| Tool | Purpose |
|---|---|
| `search(query, top_k=5)` | Search the web and return ranked title, url, and snippet results. |
| `fetch(url)` | Fetch a url, usually one from `search()`, and return its cleaned page text. |
| `search_and_fetch(query, top_k=3)` | Search and fetch full content for the top results in a single call. Convenient when you want full page content right away, at the cost of fetching more pages. |

If a search or fetch fails (a backend outage, a blocked or paywalled page, no extractable content), the tool returns a plain message describing the failure instead of raising, so the agent can see what happened and try something else.

## Swapping the search backend

By default the toolset uses `TavilySearch`, so it needs a `TAVILY_API_KEY`. You can swap in a different backend, for example `BraveSearch`, which needs a `BRAVE_API_KEY` instead:

```python
--8<-- "docs/scripts/websearch.py:websearch_search_backend"
```

Any object that implements the `SearchBackend` protocol, an async `search(query, top_k)` method returning a list of results, can be passed in, so you can bring your own backend too.

## Swapping the fetch backend

By default the toolset uses `HttpFetch`, a plain HTTP request paired with `trafilatura` to extract clean text from the page. You can tune it, or swap in your own implementation of the `FetchBackend` protocol, for example to use a headless browser for JavaScript-heavy pages:

```python
--8<-- "docs/scripts/websearch.py:websearch_fetch_backend"
```

## Internal addresses

The URL passed to `fetch` usually comes from the model, which may have picked it up from a page anyone can write. So `HttpFetch` refuses URLs that resolve to a non-public address, such as `localhost`, a private network or the cloud metadata service at `169.254.169.254`, and checks every redirect the same way. A refused URL comes back to the agent as a failed fetch.

The check is litellm's, the same one litellm applies to the image URLs it downloads. It resolves the host on your machine, so it needs local DNS even when you fetch through a proxy. To let the agent read an internal host, add the host to litellm's allowlist. The setting applies to the whole process:

```python
--8<-- "docs/scripts/websearch.py:websearch_allowed_hosts"
```

For rules of your own, such as an allow-list of sites, wrap `HttpFetch` in your own `FetchBackend`. This example checks only the first URL, and `HttpFetch` still follows redirects to any public host, so write your own fetch if redirects must stay on the allow-list too:

```python
--8<-- "docs/scripts/websearch.py:websearch_custom_fetch"
```

## The provider's own search

OpenAI, Anthropic and others can search the web themselves while they answer. Ask for it on the model, and it is offered to the model next to the agent's own tools:

```python
--8<-- "docs/scripts/websearch.py:builtin_websearch"
```

The options every provider shares are typed, and translated to each provider's own form:

```python
--8<-- "docs/scripts/websearch.py:builtin_websearch_options"
```

`WebSearch` is translated for OpenAI and Anthropic. Any other provider, or a model litellm's catalog says cannot search, raises `BuiltInToolNotSupportedError` when the model is created, rather than answering from memory as if it had searched. For the same reason, `web_search_options` raises `WebSearchOptionsNotSupportedError` on a model that does not accept it, where it would otherwise be dropped on its way out. Ask for a search both ways at once and it raises `WebSearchDeclaredTwiceError`: litellm appends its translation of `web_search_options` to the tools already in the request, so the provider would be sent the same search tool in two entries. Carry the settings on the tool instead, as `WebSearch(search_context_size="high")`.

### Citations

What the model cites comes back on the reply, buffered and streamed, and OpenAI asks that these be shown as links wherever search results are displayed:

```python
--8<-- "docs/scripts/websearch.py:builtin_websearch_citations"
```

Streamed citations arrive as the provider reports them per chunk, which Anthropic does and OpenAI's Responses API does not yet do through litellm; a buffered call returns them on every supported provider.

### Tools without a class

A built-in tool railtracks has no class for yet can be given as a dict, in the provider's own format, and is sent unchanged:

```python
--8<-- "docs/scripts/websearch.py:builtin_websearch_raw"
```
