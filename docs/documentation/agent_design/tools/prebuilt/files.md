# File Access Tooling

Railtracks ships `FileToolSet` as a zero-dependency prebuilt toolset for reading, listing, searching, writing, and editing UTF-8 text files with bounded output.

!!! warning "Convenience tool, not a security sandbox"
    The default `LocalFileBackend` runs with the permissions of your Python process and does not hide any files (including dotfiles such as `.env`). `confine=True` (default) rejects resolved paths outside `root` as a lightweight guardrail against accidental path mistakes, not as an OS security boundary. For untrusted inputs or workspaces, gate calls with [verifiers](../../middleware/verifiers/overview.md) or custom middleware, or inject an isolated container backend.

## Usage

Create a `FileToolSet` pointed at a workspace directory and pass its tools into an agent. Writes are enabled by default (`writable=True`).

```python
--8<-- "docs/scripts/files.py:files_basic"
```

For read-only agents, set `writable=False` to omit `write_file` and `edit_file`:

```python
--8<-- "docs/scripts/files.py:files_read_only"
```

## The Tools

| Tool | Included when | Purpose |
|---|---|---|
| `read_file(path, offset=None, limit=None)` | Always | Read UTF-8 text with 1-based line numbers and optional windowing. Refuses binary files. |
| `list_dir(path=".")` | Always | List subdirectories (trailing `/`) and files (with byte sizes). |
| `find_files(pattern, path=".")` | Always | Glob-match files under `path` (e.g. `"*.py"`, `"src/**/*.py"`). |
| `grep(pattern, path=".", glob=None)` | Always | Regex search across UTF-8 files (or a single file), skipping binary files automatically. |
| `write_file(path, content)` | `writable=True` | Create or overwrite a UTF-8 file, creating missing parent directories. |
| `edit_file(path, old, new, replace_all=False)` | `writable=True` | Exact-string replacement; errors if `old` is absent or ambiguous unless `replace_all=True`. |

All read, list, find, and grep outputs are capped at `max_chars` (default `20_000`) with truncation or pagination hints. Failed calls raise standard `ValueError` or `OSError` exceptions, which Railtracks feeds back to the model while recording the tool failure accurately in `railtracks viz`.

## Guarding mutations with middleware

`FileToolSet` leaves approval and access control to Railtracks middleware. To leave reads uninterrupted while requiring operator approval on `write_file` and `edit_file`, wrap the mutating tools with `rt.couple` and [`pre_verifier`](../../middleware/verifiers/overview.md):

```python
--8<-- "docs/scripts/files.py:files_middleware"
```

## Swapping the backend

All I/O goes through the 5-method async `FileBackend` protocol (`read_text`, `write_text`, `list_dir`, `glob`, `grep` in `railtracks.prebuilt.tools.files`). `FileToolSet` handles editing, formatting, windowing, and truncation above the backend so local and container backends behave identically. Pass either `root` (for `LocalFileBackend`) or `backend`, not both.

## Runnable example

See [`examples/harness/kaomoji_files.py`](https://github.com/RailtownAI/railtracks/blob/main/examples/harness/kaomoji_files.py) for a playful example where an agent reads every file in a directory and adds a matching kaomoji based on its content.
