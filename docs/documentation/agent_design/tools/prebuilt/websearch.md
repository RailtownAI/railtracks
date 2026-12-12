# Web Search Tooling

A common need for an agent is to look things up on the live web. Railtracks provides a built-in web search tool you can drop into your agent right away.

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

### Fetch JavaScript-rendered pages

Install the `websearch-browser` extra to use `BrowserFetch`. It includes the `websearch` dependencies and Playwright; Chromium's browser binary is installed separately:

```bash
uv pip install "railtracks[websearch-browser]"
playwright install chromium
```

`BrowserFetch` launches Chromium on the first fetch and reuses it for later fetches. Close it when the tool set is no longer needed, or use its async context manager to close the browser and Playwright even if the work raises:

```python
from railtracks.prebuilt.tools.websearch import WebSearchToolSet
from railtracks.prebuilt.tools.websearch.fetch import BrowserFetch

async with BrowserFetch(wait_until="networkidle") as fetch:
    web = WebSearchToolSet(fetch=fetch)
    page_text = await web.fetch("https://example.com")
```

The default navigation timeout is 30 seconds. By default, `BrowserFetch` returns up to 20,000 extracted characters and appends a marker with the returned and total lengths when the page is longer. Set `max_chars` to change the cap. A page fetch returns a clear error if Playwright or the Chromium browser binary is missing.

## Internal addresses

The URL passed to `fetch` usually comes from the model, which may have picked it up from a page anyone can write. `HttpFetch` refuses URLs that resolve to a non-public address, such as `localhost`, a private network or the cloud metadata service at `169.254.169.254`, and checks every redirect the same way. `BrowserFetch` checks navigation and routed HTTP(S) requests, intercepts redirect targets before Chromium follows them, and checks WebSocket endpoints. Service workers are disabled so they cannot bypass request routing. These are browser-level URL checks, not an operating-system network firewall; they do not guarantee that every possible Chromium network channel follows the same address policy. A refused top-level navigation returns a failed fetch; a refused subresource or WebSocket can be blocked while the page fetch still succeeds.

The check is litellm's, the same one litellm applies to the image URLs it downloads. It resolves the host on your machine, so it needs local DNS even when you fetch through a proxy. To let the agent read an internal host, add the host to litellm's allowlist. The setting applies to the whole process:

```python
--8<-- "docs/scripts/websearch.py:websearch_allowed_hosts"
```

For rules of your own, such as an allow-list of sites, wrap `HttpFetch` in your own `FetchBackend`. This example checks only the first URL, and `HttpFetch` still follows redirects to any public host, so write your own fetch if redirects must stay on the allow-list too:

```python
--8<-- "docs/scripts/websearch.py:websearch_custom_fetch"
```
