from pathlib import Path

import pytest
from railtracks.prebuilt.tools.files import FileToolSet, LocalFileBackend


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "main.py").write_text(
        "def main():\n    return 'alpha'\n", encoding="utf-8"
    )
    return root


def tool_names(tools: FileToolSet) -> set[str]:
    return {tool.node_type.tool_info().name for tool in tools.tool_set()}


def test_read_is_line_numbered(workspace: Path):
    files = FileToolSet(workspace)

    assert files.read("notes.txt") == "     1\talpha\n     2\tbeta\n     3\tgamma\n"


def test_read_windows_lines(workspace: Path):
    files = FileToolSet(workspace)

    assert files.read("notes.txt", offset=2, limit=1) == "     2\tbeta\n"


def test_read_rejects_invalid_window(workspace: Path):
    files = FileToolSet(workspace)

    assert "offset must be at least 1" in files.read("notes.txt", offset=0)
    assert "limit must be at least 1" in files.read("notes.txt", limit=0)


def test_read_truncates_with_kept_and_total_lengths(workspace: Path):
    files = FileToolSet(workspace, max_chars=12)

    result = files.read("notes.txt")

    assert result.startswith("     1\talpha")
    assert "[truncated: showing first 12 of 38 characters]" in result


def test_short_read_has_no_truncation_marker(workspace: Path):
    files = FileToolSet(workspace, max_chars=100)

    assert "truncated" not in files.read("notes.txt")


def test_read_reports_empty_range(workspace: Path):
    files = FileToolSet(workspace)

    assert files.read("notes.txt", offset=20) == "No lines in the requested range."


def test_write_and_read_round_trip(workspace: Path):
    files = FileToolSet(workspace, writable=True)

    assert "Wrote 8 characters" in files.write("new.txt", "new text")
    assert files.read("new.txt") == "     1\tnew text"


def test_edit_requires_one_unique_match(workspace: Path):
    files = FileToolSet(workspace, writable=True)

    assert "one replacement" in files.edit("notes.txt", "beta", "BETA")
    assert "2\tBETA" in files.read("notes.txt")
    assert "not found" in files.edit("notes.txt", "missing", "value")

    (workspace / "duplicate.txt").write_text("same\nsame\n", encoding="utf-8")
    assert "found 2 occurrences" in files.edit("duplicate.txt", "same", "other")


def test_edit_does_not_change_file_on_failure(workspace: Path):
    files = FileToolSet(workspace, writable=True)

    files.edit("notes.txt", "missing", "value")

    assert (workspace / "notes.txt").read_text(
        encoding="utf-8"
    ) == "alpha\nbeta\ngamma\n"


def test_list_dir_includes_types_and_sizes(workspace: Path):
    files = FileToolSet(workspace)

    result = files.list_dir(".")

    assert "file\t17\tnotes.txt" in result
    assert "directory\t-\tsrc/" in result


def test_find_matches_files_recursively(workspace: Path):
    files = FileToolSet(workspace)

    assert files.find("**/*.py") == "src/main.py"
    assert files.find("*.missing") == "No matches."


def test_grep_returns_path_line_and_text(workspace: Path):
    files = FileToolSet(workspace)

    assert files.grep("alpha", "**/*.py") == "src/main.py:2:     return 'alpha'"
    assert files.grep("[").startswith("Error:")


def test_read_only_excludes_mutation_tools(workspace: Path):
    files = FileToolSet(workspace)

    assert tool_names(files) == {"read", "list_dir", "find", "grep"}


def test_writable_exposes_all_tools(workspace: Path):
    files = FileToolSet(workspace, writable=True)

    assert tool_names(files) == {
        "read",
        "write",
        "edit",
        "list_dir",
        "find",
        "grep",
    }


def test_prompt_mentions_root_and_unique_edit(workspace: Path):
    prompt = FileToolSet.prompt()

    assert "configured root" in prompt
    assert "exactly once" in prompt


@pytest.mark.parametrize("escape", ["../outside.txt", "nested/../../outside.txt"])
def test_read_rejects_parent_escapes(workspace: Path, tmp_path: Path, escape: str):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    files = FileToolSet(workspace)

    result = files.read(escape)

    assert "escapes the configured root" in result
    assert "secret" not in result


def test_absolute_path_outside_root_is_rejected(workspace: Path, tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    files = FileToolSet(workspace)

    assert "escapes the configured root" in files.read(str(outside))


def test_absolute_path_inside_root_is_allowed(workspace: Path):
    files = FileToolSet(workspace)

    assert "alpha" in files.read(str(workspace / "notes.txt"))


def test_symlink_escape_is_rejected(workspace: Path, tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (workspace / "link.txt").symlink_to(outside)
    files = FileToolSet(workspace, writable=True)

    assert "escapes the configured root" in files.read("link.txt")
    assert "escapes the configured root" in files.write("link.txt", "changed")
    assert outside.read_text(encoding="utf-8") == "secret"


def test_symlinked_directory_escape_is_rejected(workspace: Path, tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (workspace / "linked").symlink_to(outside, target_is_directory=True)
    files = FileToolSet(workspace)

    assert "escapes the configured root" in files.read("linked/secret.txt")


def test_find_does_not_return_symlink_targets_outside_root(
    workspace: Path, tmp_path: Path
):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (workspace / "outside-link.txt").symlink_to(outside)
    files = FileToolSet(workspace)

    assert files.find("*.txt") == "notes.txt"


def test_list_dir_marks_external_symlink_without_reading_target(
    workspace: Path, tmp_path: Path
):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (workspace / "outside-link.txt").symlink_to(outside)
    files = FileToolSet(workspace)

    result = files.list_dir(".")

    assert "outside-link.txt -> outside root" in result
    assert "secret" not in result


def test_binary_files_are_refused(workspace: Path):
    (workspace / "binary.bin").write_bytes(b"abc\x00def")
    files = FileToolSet(workspace, writable=True)

    assert "Binary file is not supported" in files.read("binary.bin")
    assert "Binary file is not supported" in files.edit("binary.bin", "abc", "x")


def test_non_utf8_files_are_refused_without_mojibake(workspace: Path):
    (workspace / "latin1.txt").write_bytes(b"caf\xe9")
    files = FileToolSet(workspace)

    result = files.read("latin1.txt")

    assert result.startswith("Error:")
    assert "caf" not in result


def test_grep_skips_binary_file_with_inline_error(workspace: Path):
    (workspace / "binary.bin").write_bytes(b"alpha\x00beta")
    files = FileToolSet(workspace)

    result = files.grep("alpha")

    assert "notes.txt:1: alpha" in result
    assert "src/main.py:2:" in result
    assert "binary.bin: Error:" in result


def test_invalid_root_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="not a directory"):
        LocalFileBackend(tmp_path / "missing")


def test_invalid_max_chars_is_rejected(workspace: Path):
    with pytest.raises(ValueError, match="max_chars"):
        FileToolSet(workspace, max_chars=0)
