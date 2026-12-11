# Using Floo MCP Server with RT

[Floo](https://getfloo.com) lets your agent build and run production web apps: hosting, Postgres, auth, scheduled jobs and storage, managed through MCP. To use the Floo MCP server with RT, use the `connect_mcp` utility to load tools directly from the MCP server. A valid Floo API key is required, which in this example is provided via the `FLOO_KEY` environment variable. See the [Floo MCP docs](https://getfloo.com/docs/guides/mcp) for how to get a key.

```python
--8<-- "docs/scripts/tools_mcp_guides.py:floo_mcp"
```

At this point, the tools can be used the same as any other RT tool. See the following code as a simple example.

```python
--8<-- "docs/scripts/tools_mcp_guides.py:floo_call"
```
