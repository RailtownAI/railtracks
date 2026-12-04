# System Tooling

**`SystemToolSet` gives an LLM the ability to execute programs with the permissions of the Railtracks process.** It is not a sandbox. An allowed program can still read or modify files, launch other processes, and access the network.

Use the narrowest practical executable allow-list. For untrusted commands, combine that allow-list with an isolated container backend; the container backend is tracked in [#1853](https://github.com/RailtownAI/railtracks/issues/1853). Until an isolated backend is available, do not use the local backend for untrusted commands.

## Usage

```python
from railtracks.prebuilt.tools.system import SystemToolSet

system = SystemToolSet(
    cwd="./workspace",
    allow=["git", "pytest", "ruff"],
    timeout=60.0,
    max_chars=10_000,
)
```

Pass `system.tool_set()` to an agent like any other tool collection. The optional `system.prompt()` helper explains the tool's execution and output conventions.

The initial toolset exposes one tool:

| Tool | Purpose |
|---|---|
| `run(command, timeout=None)` | Resolve and execute one command, wait for it to finish, and return its exit code with captured stdout and stderr. |

```python
result = await system.run("pytest -q")
```

Commands use shell-style quoting for arguments, but **do not run through a shell**. Pipes, redirection, variable expansion, and `;` are not interpreted. This prevents a command string from silently becoming an additional shell invocation. Explicitly allowing a shell executable would remove that protection and should be avoided.

## Execution policy

### Allow-list

The first argument is resolved to an executable by the configured backend. Railtracks compares the resolved **program name**, not its full path, with `allow` before execution. Absolute and relative executable paths are still subject to this name check.

Because the comparison is name-based, it does not establish that an executable is a trusted binary: a different binary with the same name can satisfy the check. Keep executable search paths under your control and do not treat the allow-list as a substitute for isolation.

Setting `allow=[]` rejects every executable. Setting `allow=None` requests unrestricted execution and raises `ValueError` unless the developer also explicitly passes `unrestricted=True`. Unrestricted local execution is dangerous with model-generated commands and is not a recommended configuration.

### Timeouts and process cleanup

Every call has a finite, positive timeout. The constructor default is 60 seconds; `run()` accepts a per-call override but cannot disable the timeout.

On timeout or cancellation, the local backend terminates the command's process group rather than only its direct child, then drains the captured output. On Windows it uses `taskkill /T` to terminate the process tree. Process-group cleanup reduces leaked descendants, but it is not a security boundary: a process can intentionally create a new session or otherwise escape its original group.

### Output limits

`max_chars` applies independently to stdout and stderr. The reader drains both streams concurrently while retaining only the head and tail, so a verbose command neither fills the agent's context nor requires the full output to be held in memory.

When output exceeds the limit, the result includes the number of omitted characters and keeps half of the budget at each end (the head receives the extra character for an odd budget). The truncation notice itself is additional to `max_chars`. Output is decoded as UTF-8 with replacement for invalid byte sequences.

## Result format

The tool returns one readable block rather than a dictionary:

```text
Exit code: 0

Stdout:
3 passed in 0.42s

Stderr:
<empty>
```

A launch failure has an unavailable exit code and an error message. A timeout is explicitly marked with `Timed out: true` and reports that the process group was terminated. Always inspect the exit code, timeout marker, and stderr instead of assuming that any returned output means success.

## Custom backends

`SystemToolSet` depends on the `SystemBackend` protocol. A backend resolves executable names in its own environment and executes argument sequences with a working directory, mandatory timeout, and output budget. `LocalSystemBackend` is the default.

This separation allows a future container backend to apply the same tool-level allow-list without resolving container executables against the host's `PATH`. Backend implementations must preserve the no-shell, timeout, process cleanup, and bounded-output guarantees.
