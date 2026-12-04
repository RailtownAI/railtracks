# File Tooling

`FileToolSet` gives an agent a bounded view of a local workspace: it can read text files, list directories, find filenames, and search file contents. Write and edit tools are opt-in. Every path handled by the default `LocalFileBackend` is resolved before use, including symbolic links, and must stay inside the configured root.

## Usage

```python
from railtracks.prebuilt.tools.files import FileToolSet

files = FileToolSet(root="./workspace", writable=True, max_chars=20_000)

# Pass these values to rt.agent_node when building an agent:
tool_nodes = files.tool_set()
system_message = FileToolSet.prompt()
```

The default is `writable=False`, which exposes only `read`, `list_dir`, `find`, and `grep`. Set `writable=True` only when the agent should be able to create, overwrite, or edit files. The root defaults to the current directory; choose a narrower workspace whenever possible.

## The Tools

| Tool | Purpose |
|---|---|
| `read(path, offset=None, limit=None)` | Read UTF-8 text with one-based line numbers. `offset` selects the first line and `limit` caps the number of lines. |
| `write(path, content)` | Create or overwrite a UTF-8 text file. Exposed only in writable mode. |
| `edit(path, old, new)` | Replace an exact string only when it occurs exactly once. Exposed only in writable mode. |
| `list_dir(path=".")` | List entries with their type and size. External symlink targets are marked instead of inspected. |
| `find(pattern)` | Return sorted, root-relative paths for files matching a glob such as `**/*.py`. |
| `grep(pattern, glob=None)` | Search UTF-8 files with a Python regular expression and return `path:line: text` matches. |

Expected failures—missing files, invalid patterns, paths outside the root, non-unique edit matches, and binary or non-UTF-8 content—are returned as readable strings so the agent can correct its next call.

## Bounded reads

`read` keeps at most `max_chars` characters of line-numbered file content, then appends a marker that reports both the kept and total character counts. The default is 20,000 characters. Use `offset` and `limit` to inspect another window instead of repeatedly fetching an entire large file.

```python
files = FileToolSet(root="./workspace", max_chars=8_000)
first_window = files.read("long.log", offset=1, limit=200)
next_window = files.read("long.log", offset=201, limit=200)
```

The character cap applies to file content, not to the additional truncation marker. `find`, `grep`, and `list_dir` results are not capped; use specific patterns and directories when working with a large tree.

## Root confinement

Relative paths are resolved from `root`. Absolute paths are accepted only when their resolved location is inside `root`. Parent traversal (`..`) and symlinks cannot be used to read or modify a target outside `root`. Writes do not create missing parent directories.

This is path confinement for tool calls, not an operating-system sandbox: it does not restrict code that already runs in the process, and it cannot eliminate races caused by another process changing the filesystem at the same time.

## Custom backends

Pass `backend=` to supply an object implementing the `FileBackend` protocol. The toolset keeps the same six tool signatures and forwards its `max_chars` setting to `read`, so another storage or container implementation can be added without changing agent-facing calls. When a custom backend is supplied, `root` is not used.

```python
from railtracks.prebuilt.tools.files import FileBackend, FileToolSet

# backend = MyContainerFileBackend(...)
# files = FileToolSet(backend=backend, writable=False)
```
