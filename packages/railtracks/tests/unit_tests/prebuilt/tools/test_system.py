import asyncio
import os
import shlex
import sys
from pathlib import Path

import pytest
from railtracks.prebuilt.tools.system import (
    LocalSystemBackend,
    SystemBackend,
    SystemResult,
    SystemToolSet,
)


def _command(*arguments: str) -> str:
    return shlex.join(arguments)


def _local_toolset(tmp_path: Path, **kwargs) -> SystemToolSet:
    return SystemToolSet(
        cwd=tmp_path,
        allow=[Path(sys.executable).name],
        **kwargs,
    )


class _FakeBackend:
    def __init__(
        self,
        result=None,
        resolved="/usr/bin/pytest",
        resolve_error=None,
        run_error=None,
    ):
        self.result = result or SystemResult(exit_code=0, stdout="ok")
        self.resolved = resolved
        self.resolve_error = resolve_error
        self.run_error = run_error
        self.resolve_calls = []
        self.run_calls = []

    async def resolve(self, program, *, cwd):
        self.resolve_calls.append((program, cwd))
        if self.resolve_error:
            raise self.resolve_error
        return self.resolved

    async def run(self, command, *, cwd, timeout, max_chars):
        self.run_calls.append((command, cwd, timeout, max_chars))
        if self.run_error:
            raise self.run_error
        return self.result


def test_local_backend_satisfies_protocol():
    assert isinstance(LocalSystemBackend(), SystemBackend)


def test_allow_none_requires_explicit_unrestricted():
    with pytest.raises(ValueError, match="unrestricted=True"):
        SystemToolSet(allow=None)

    toolset = SystemToolSet(allow=None, unrestricted=True)
    assert toolset.allow is None


def test_allow_rejects_a_single_string():
    with pytest.raises(TypeError, match="not a string"):
        SystemToolSet(allow="pytest")


@pytest.mark.parametrize("allow", [[""], ["pytest", ""], [None]])
def test_allow_rejects_invalid_entries(allow):
    with pytest.raises(ValueError, match="non-empty string"):
        SystemToolSet(allow=allow)


def test_allow_generator_is_retained():
    toolset = SystemToolSet(allow=(name for name in ["pytest", "ruff"]))
    assert toolset.allow == ("pytest", "ruff")


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_constructor_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        SystemToolSet(allow=[], timeout=timeout)


@pytest.mark.parametrize("max_chars", [0, -1, 1.5, True])
def test_constructor_rejects_invalid_max_chars(max_chars):
    with pytest.raises((TypeError, ValueError), match="max_chars"):
        SystemToolSet(allow=[], max_chars=max_chars)


async def test_run_parses_quotes_and_delegates_execution(tmp_path):
    backend = _FakeBackend(
        SystemResult(exit_code=2, stdout="standard out", stderr="standard error")
    )
    toolset = SystemToolSet(
        cwd=tmp_path,
        allow=["pytest"],
        timeout=12,
        max_chars=1234,
        backend=backend,
    )

    output = await toolset.run("pytest -k 'two words'", timeout=3)

    assert "Exit code: 2" in output
    assert "standard out" in output
    assert "standard error" in output
    assert backend.resolve_calls == [("pytest", str(tmp_path.resolve()))]
    assert backend.run_calls == [
        (["/usr/bin/pytest", "-k", "two words"], str(tmp_path.resolve()), 3.0, 1234)
    ]


async def test_run_checks_the_resolved_program_against_allow_list():
    backend = _FakeBackend(resolved="/usr/bin/not-pytest")
    toolset = SystemToolSet(allow=["pytest"], backend=backend)

    output = await toolset.run("pytest")

    assert "not in the allow-list" in output
    assert backend.run_calls == []


async def test_empty_allow_list_rejects_every_command():
    backend = _FakeBackend()
    toolset = SystemToolSet(allow=[], backend=backend)

    output = await toolset.run("pytest")

    assert "not in the allow-list" in output
    assert backend.run_calls == []


async def test_unrestricted_toolset_allows_any_resolved_program():
    backend = _FakeBackend(resolved="/usr/bin/anything")
    toolset = SystemToolSet(allow=None, unrestricted=True, backend=backend)

    output = await toolset.run("anything")

    assert "Exit code: 0" in output
    assert len(backend.run_calls) == 1


async def test_missing_executable_is_reported():
    backend = _FakeBackend(resolved=None)
    toolset = SystemToolSet(allow=["missing"], backend=backend)

    output = await toolset.run("missing")

    assert "Executable not found" in output
    assert backend.run_calls == []


async def test_empty_and_malformed_commands_are_reported():
    toolset = SystemToolSet(allow=["pytest"], backend=_FakeBackend())

    empty = await toolset.run("")
    malformed = await toolset.run("pytest 'unterminated")

    assert "Command cannot be empty" in empty
    assert "Invalid command" in malformed


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
async def test_invalid_per_call_timeout_does_not_execute(timeout):
    backend = _FakeBackend()
    toolset = SystemToolSet(allow=["pytest"], backend=backend)

    output = await toolset.run("pytest", timeout=timeout)

    assert "timeout must be" in output
    assert backend.resolve_calls == []
    assert backend.run_calls == []


async def test_backend_exceptions_become_readable_results():
    resolution_backend = _FakeBackend(resolve_error=RuntimeError("resolve boom"))
    resolution_toolset = SystemToolSet(allow=["pytest"], backend=resolution_backend)
    resolution_output = await resolution_toolset.run("pytest")
    assert "Could not resolve executable" in resolution_output

    execution_backend = _FakeBackend(run_error=RuntimeError("run boom"))
    execution_toolset = SystemToolSet(allow=["pytest"], backend=execution_backend)
    execution_output = await execution_toolset.run("pytest")
    assert "Command execution failed" in execution_output


async def test_local_run_returns_exit_code_output_and_cwd(tmp_path):
    toolset = _local_toolset(tmp_path)
    code = (
        "import os, sys; "
        "print(os.getcwd()); "
        "print('problem', file=sys.stderr); "
        "sys.exit(7)"
    )

    output = await toolset.run(_command(sys.executable, "-c", code))

    assert "Exit code: 7" in output
    assert str(tmp_path.resolve()) in output
    assert "problem" in output


async def test_shell_operators_are_not_interpreted(tmp_path):
    marker = tmp_path / "should-not-exist"
    toolset = _local_toolset(tmp_path)
    command = _command(sys.executable, "-c", "print('ok')") + f"; touch {marker}"

    output = await toolset.run(command)

    assert "Exit code: 0" in output
    assert not marker.exists()


async def test_stdout_and_stderr_are_truncated_independently(tmp_path):
    toolset = _local_toolset(tmp_path, max_chars=6)
    code = "import sys; sys.stdout.write('abcdefghij'); sys.stderr.write('1234567890')"

    output = await toolset.run(_command(sys.executable, "-c", code))

    assert output.count("4 characters omitted") == 2
    assert "abc" in output and "hij" in output
    assert "123" in output and "890" in output
    assert "defghij" not in output
    assert "456789" not in output


async def test_short_output_is_not_truncated(tmp_path):
    toolset = _local_toolset(tmp_path, max_chars=20)

    output = await toolset.run(_command(sys.executable, "-c", "print('complete')"))

    assert "complete" in output
    assert "characters omitted" not in output


@pytest.mark.skipif(os.name == "nt", reason="POSIX process liveness check")
async def test_timeout_kills_the_process_group(tmp_path):
    child_pid_file = tmp_path / "child.pid"
    child_code = "import time; time.sleep(60)"
    parent_code = (
        "import pathlib, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', "
        f"{child_code!r}]); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "print('ready', flush=True); "
        "time.sleep(60)"
    )
    toolset = _local_toolset(tmp_path, timeout=0.3)

    output = await toolset.run(
        _command(sys.executable, "-c", parent_code, str(child_pid_file))
    )

    assert "Timed out: true" in output
    assert "process group was terminated" in output
    child_pid = int(child_pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.1)
    else:
        pytest.fail(f"Child process {child_pid} survived the timeout")


def test_tool_set_exposes_only_the_first_pr_slice():
    toolset = SystemToolSet(allow=["pytest"], backend=_FakeBackend())
    tools = toolset.tool_set()

    assert len(tools) == 1
    assert hasattr(tools[0], "node_type")


async def test_tool_set_function_is_bound_to_instance():
    backend = _FakeBackend(SystemResult(exit_code=0, stdout="bound output"))
    toolset = SystemToolSet(allow=["pytest"], backend=backend)

    output = await toolset.tool_set()[0]("pytest")

    assert "bound output" in output


def test_prompt_describes_security_relevant_conventions():
    prompt = SystemToolSet.prompt()

    assert "without a shell" in prompt
    assert "exit code" in prompt
    assert "timeout" in prompt
