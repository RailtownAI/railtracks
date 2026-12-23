#!/usr/bin/env python3

"""
Basic unit tests for railtracks CLI functionality
"""

import errno
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from railtracks.cli import (
    SKILLS,
    SUPPORTED_TOOLS,
    _serves_shared_ui,
    _visual_dependencies_available,
    add_skill,
    check_for_ui_update,
    create_railtracks_dir,
    get_remote_ui_version,
    get_script_directory,
    get_stored_ui_version,
    is_port_in_use,
    list_skills,
    main,
    save_ui_version,
)
from railtracks.cli.constants import UI_LINK_TAG, legacy_ui_url, ui_url
from railtracks.cli.io import (
    _print_update_available,
    print_error,
    print_status,
    print_success,
    print_warning,
)
from railtracks.cli.viz_server import RailtracksServer, app


@pytest.mark.parametrize(
    "print_message", [print_status, print_success, print_warning, print_error]
)
def test_prints_when_the_output_cannot_encode_emoji(monkeypatch, print_message):
    """Windows encodes output sent to a file or a pipe as cp1252"""
    output = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(output, encoding="cp1252"))

    print_message("🚀 running — ready")
    sys.stdout.flush()

    assert output.getvalue().decode("cp1252").strip() == (
        "[railtracks] ? running — ready"
    )


class TestUtilityFunctions(unittest.TestCase):
    """Test basic utility functions"""

    def test_get_script_directory(self):
        """Test get_script_directory returns a valid Path"""
        result = get_script_directory()
        self.assertIsInstance(result, Path)
        self.assertTrue(result.exists())
        self.assertTrue(result.is_dir())

    @patch("builtins.print")
    def test_print_functions(self, mock_print):
        """Test all print functions format messages correctly"""
        test_message = "test message"

        print_status(test_message)
        mock_print.assert_called_with("[railtracks] test message")

        print_success(test_message)
        mock_print.assert_called_with("[railtracks] test message")

        print_warning(test_message)
        mock_print.assert_called_with("[railtracks] test message")

        print_error(test_message)
        mock_print.assert_called_with("[railtracks] test message")


class TestCreateRailtracksDir(unittest.TestCase):
    """Test create_railtracks_dir function"""

    def setUp(self):
        """Set up temporary directory for testing"""
        self.test_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        self._original_railtracks_home = os.environ.pop("RAILTRACKS_HOME", None)
        os.chdir(self.test_dir)

    def tearDown(self):
        """Clean up temporary directory"""
        os.chdir(self.original_cwd)
        shutil.rmtree(self.test_dir)
        if self._original_railtracks_home is not None:
            os.environ["RAILTRACKS_HOME"] = self._original_railtracks_home

    @patch("railtracks.cli.print_status")
    @patch("railtracks.cli.print_success")
    def test_create_railtracks_dir_new(self, mock_success, mock_status):
        """Test creating .railtracks directory when it doesn't exist"""
        # Ensure .railtracks doesn't exist
        railtracks_path = Path(".railtracks")
        self.assertFalse(railtracks_path.exists())

        create_railtracks_dir()

        # Should exist now
        self.assertTrue(railtracks_path.exists())
        self.assertTrue(railtracks_path.is_dir())

        # Should have called print functions
        mock_status.assert_called()
        mock_success.assert_called()

    @patch("railtracks.cli.print_status")
    @patch("railtracks.cli.print_success")
    def test_create_railtracks_dir_existing(self, mock_success, mock_status):
        """Test when .railtracks directory already exists"""
        # Create .railtracks directory first
        railtracks_path = Path(".railtracks")
        railtracks_path.mkdir()

        create_railtracks_dir()

        # Should still exist
        self.assertTrue(railtracks_path.exists())
        self.assertTrue(railtracks_path.is_dir())

    @patch("railtracks.cli.print_status")
    @patch("railtracks.cli.print_success")
    def test_create_railtracks_dir_writes_inner_gitignore(
        self, mock_success, mock_status
    ):
        """Test that .railtracks gets its own .gitignore that ignores everything"""
        create_railtracks_dir()

        lines = Path(".railtracks/.gitignore").read_text().splitlines()
        self.assertIn("*", lines)

    @patch("railtracks.cli.print_status")
    @patch("railtracks.cli.print_success")
    def test_create_railtracks_dir_existing_gets_gitignore(
        self, mock_success, mock_status
    ):
        """Test that an existing .railtracks without a .gitignore gets one"""
        Path(".railtracks").mkdir()

        create_railtracks_dir()

        self.assertTrue(Path(".railtracks/.gitignore").exists())

    @patch("railtracks.cli.print_status")
    @patch("railtracks.cli.print_success")
    def test_create_railtracks_dir_leaves_project_gitignore_alone(
        self, mock_success, mock_status
    ):
        """Test that the project's own .gitignore is not created or edited"""
        create_railtracks_dir()
        self.assertFalse(Path(".gitignore").exists())

        project_gitignore = Path(".gitignore")
        project_gitignore.write_text("*.pyc\n")
        shutil.rmtree(".railtracks")

        create_railtracks_dir()

        self.assertEqual(project_gitignore.read_text(), "*.pyc\n")


class TestFastAPIEndpoints(unittest.TestCase):
    """Test FastAPI endpoints"""

    def setUp(self):
        """Set up test environment"""
        self.test_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        self._original_railtracks_home = os.environ.pop("RAILTRACKS_HOME", None)
        os.chdir(self.test_dir)

        # Create .railtracks directory
        from railtracks.paths import resolve_railtracks_home

        railtracks_dir = resolve_railtracks_home()
        railtracks_dir.mkdir(parents=True, exist_ok=True)

        # Create test JSON files in root
        self.test_files = {
            "simple.json": {"test": "data"},
            "my agent session.json": {"agent": "session", "data": "test"},
            "file with spaces.json": {"spaces": "test"},
            "special-chars!@#.json": {"special": "chars"},
        }

        for filename, content in self.test_files.items():
            file_path = railtracks_dir / filename
            with open(file_path, "w") as f:
                json.dump(content, f)

        # Create test client
        self.client = TestClient(app)

    def tearDown(self):
        """Clean up test environment"""
        os.chdir(self.original_cwd)
        shutil.rmtree(self.test_dir)
        if self._original_railtracks_home is not None:
            os.environ["RAILTRACKS_HOME"] = self._original_railtracks_home

    def test_get_evaluations_empty(self):
        """Test /api/evaluations endpoint with no data directory"""
        response = self.client.get("/api/evaluations")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

    def test_get_evaluations_with_data(self):
        """Test /api/evaluations endpoint with data"""
        # Create evaluations directory and files
        evaluations_dir = Path(".railtracks/data/evaluations")
        evaluations_dir.mkdir(parents=True)

        eval1 = {"id": "eval1", "score": 0.95}
        eval2 = {"id": "eval2", "score": 0.87}

        with open(evaluations_dir / "eval1.json", "w") as f:
            json.dump(eval1, f)
        with open(evaluations_dir / "eval2.json", "w") as f:
            json.dump(eval2, f)

        response = self.client.get("/api/evaluations")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data), 2)
        self.assertIn(eval1, data)
        self.assertIn(eval2, data)

    def test_get_sessions_empty(self):
        """Test /api/sessions endpoint with no data directory"""
        response = self.client.get("/api/sessions")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

    def test_get_sessions_with_data(self):
        """Test /api/sessions endpoint with data"""
        # Create sessions directory and files
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)

        session1 = {"id": "session1", "status": "completed"}
        session2 = {"id": "session2", "status": "failed"}

        with open(sessions_dir / "session1.json", "w") as f:
            json.dump(session1, f)
        with open(sessions_dir / "session2.json", "w") as f:
            json.dump(session2, f)

        response = self.client.get("/api/sessions")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data), 2)
        self.assertIn(session1, data)
        self.assertIn(session2, data)

    def test_get_session_by_guid(self):
        """Test /api/sessions/{guid} endpoint with existing session"""
        # Create sessions directory and file
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)

        session_data = {"id": "test-guid-123", "status": "completed", "data": "test"}
        guid = "test-guid-123"

        with open(sessions_dir / f"{guid}.json", "w") as f:
            json.dump(session_data, f)

        response = self.client.get(f"/api/sessions/{guid}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), session_data)

    def test_get_session_by_guid_with_flow_name_prefix(self):
        """Test /api/sessions/{guid} finds session saved as {flow_name}_{guid}.json"""
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)

        session_data = {"session_id": "abc-123-guid", "flow_name": "Stock Analysis"}
        guid = "abc-123-guid"
        with open(sessions_dir / f"Stock Analysis_{guid}.json", "w") as f:
            json.dump(session_data, f)

        response = self.client.get(f"/api/sessions/{guid}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), session_data)

    def test_get_session_by_guid_not_found(self):
        """Test /api/sessions/{guid} endpoint with non-existent session"""
        # Create sessions directory but no file
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)

        response = self.client.get("/api/sessions/nonexistent-guid")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"error": "Session not found"})

    @patch("railtracks.cli.viz_server.print_error")
    def test_get_session_by_guid_invalid_json(self, mock_print_error):
        """Test /api/sessions/{guid} endpoint with invalid JSON file"""
        # Create sessions directory and invalid JSON file
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)

        guid = "invalid-json-guid"
        invalid_file = sessions_dir / f"{guid}.json"
        with open(invalid_file, "w") as f:
            f.write("{ invalid json }")

        response = self.client.get(f"/api/sessions/{guid}")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "Invalid JSON"})
        logged_error = mock_print_error.call_args.args[0]
        self.assertIn(invalid_file.name, logged_error)
        self.assertIn("line 1 column", logged_error)

    def test_get_sessions_serves_utf8_session_files(self):
        """Test /api/sessions endpoints return non-ASCII text stored as UTF-8"""
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)

        session_data = {"session_id": "utf8-guid", "flow_name": "你好 😀 café"}
        (sessions_dir / "utf8-guid.json").write_bytes(
            json.dumps(session_data, ensure_ascii=False).encode("utf-8")
        )

        self.assertEqual(self.client.get("/api/sessions").json(), [session_data])
        self.assertEqual(
            self.client.get("/api/sessions/utf8-guid").json(), session_data
        )

    @patch("railtracks.cli.viz_server.print_error")
    def test_get_sessions_skips_file_cut_mid_character(self, mock_print_error):
        """Test /api/sessions skips a file read while its UTF-8 is half written"""
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)

        complete = {"session_id": "complete", "flow_name": "done"}
        with open(sessions_dir / "complete.json", "w") as f:
            json.dump(complete, f)
        raw = json.dumps({"flow_name": "你好"}, ensure_ascii=False).encode("utf-8")
        partial = sessions_dir / "partial-guid.json"
        partial.write_bytes(raw[: raw.index("你".encode("utf-8")) + 1])

        listing = self.client.get("/api/sessions")
        single = self.client.get("/api/sessions/partial-guid")

        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json(), [complete])
        self.assertEqual(single.status_code, 400)
        self.assertEqual(single.json(), {"error": "Invalid JSON"})
        self.assertIn(partial.name, mock_print_error.call_args.args[0])

    @patch("railtracks.cli.viz_server.print_error")
    def test_get_session_does_not_report_valid_json_as_invalid(self, mock_print_error):
        """Test /api/sessions/{guid} keeps 400 for read errors, not response errors"""
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)
        (sessions_dir / "surrogate-guid.json").write_text('{"text": "cut \\ud83d"}')
        (sessions_dir / "nan-guid.json").write_text('{"score": NaN}')

        for guid in ("surrogate-guid", "nan-guid"):
            response = self.client.get(f"/api/sessions/{guid}")
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response.json(), {"error": "Internal Server Error"})

    def test_get_session_rejects_glob_metacharacters(self):
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)
        (sessions_dir / "private-guid.json").write_text('{"private": true}')

        response = self.client.get("/api/sessions/%2A")

        self.assertEqual(response.status_code, 422)
        self.assertNotIn("private", response.text)

    def test_get_session_rejects_parent_path_segments(self):
        Path(".railtracks/data/sessions").mkdir(parents=True)
        Path(".railtracks/secret.json").write_text('{"private": true}')

        response = self.client.get("/api/sessions/..%2F..%2Fsecret")

        self.assertEqual(response.status_code, 404)
        self.assertNotIn("private", response.text)

    def test_get_session_rejects_symlinks_outside_sessions_directory(self):
        sessions_dir = Path(".railtracks/data/sessions")
        sessions_dir.mkdir(parents=True)
        secret = Path("secret.json").resolve()
        secret.write_text('{"private": true}')
        (sessions_dir / "escaped-guid.json").symlink_to(secret)

        response = self.client.get("/api/sessions/escaped-guid")

        self.assertEqual(response.status_code, 404)
        self.assertNotIn("private", response.text)

    def test_ui_serves_files_inside_selected_bundle(self):
        ui_dir = Path(".railtracks/beta-ui")
        ui_dir.mkdir(parents=True)
        (ui_dir / "asset.txt").write_text("public asset")

        response = self.client.get("/asset.txt")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "public asset")

    def test_ui_serves_index_at_root(self):
        ui_dir = Path(".railtracks/beta-ui")
        ui_dir.mkdir(parents=True)
        (ui_dir / "index.html").write_text("<html>spa shell</html>")

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "<html>spa shell</html>")

    def test_ui_rejects_percent_encoded_parent_traversal(self):
        Path(".railtracks/beta-ui").mkdir(parents=True)
        Path("secret.txt").write_text("must stay private")

        response = self.client.get("/..%2F..%2Fsecret.txt")

        self.assertEqual(response.status_code, 404)
        self.assertNotIn("must stay private", response.text)

    def test_ui_rejects_symlinks_outside_selected_bundle(self):
        ui_dir = Path(".railtracks/beta-ui")
        ui_dir.mkdir(parents=True)
        secret = Path("secret.txt").resolve()
        secret.write_text("must stay private")
        (ui_dir / "escaped.txt").symlink_to(secret)

        response = self.client.get("/escaped.txt")

        self.assertEqual(response.status_code, 404)
        self.assertNotIn("must stay private", response.text)


class TestSkillInstallers(unittest.TestCase):
    """Test installation of bundled AI coding assistant skills."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        os.chdir(self.test_dir)

    def tearDown(self):
        os.chdir(self.original_cwd)
        shutil.rmtree(self.test_dir)

    def test_codex_installs_repository_skill(self):
        """Codex skills are written with valid metadata under .agents/skills."""
        add_skill("codex:agent-builder")

        target = Path(".agents/skills/agent-builder/SKILL.md")
        self.assertTrue(target.is_file())
        content = target.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("---\nname: agent-builder\n"))
        self.assertIn("description:", content)
        self.assertIn("# Build a Railtracks Agent", content)

    def test_codex_does_not_use_claude_directory(self):
        """Codex installation must use its repository skill discovery path."""
        add_skill("codex:agent-builder")

        self.assertFalse(Path(".claude").exists())
        self.assertFalse(Path(".cursor").exists())

    def test_codex_resolves_argument_placeholder(self):
        """Codex documents no argument substitution, so $ARGUMENTS never survives."""
        add_skill("codex:agent-builder")

        content = Path(".agents/skills/agent-builder/SKILL.md").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("$ARGUMENTS", content)

    def test_cursor_installs_skill_directory(self):
        """Cursor skills ship as `.cursor/skills/<name>/SKILL.md`."""
        add_skill("cursor:agent-builder")

        target = Path(".cursor/skills/agent-builder/SKILL.md")
        self.assertTrue(target.is_file())
        content = target.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("---\nname: agent-builder\n"))
        self.assertIn("description:", content)
        self.assertIn("# Build a Railtracks Agent", content)

    def test_cursor_does_not_use_other_tool_directories(self):
        """Cursor installation must use its own skills discovery path."""
        add_skill("cursor:agent-builder")

        self.assertFalse(Path(".claude").exists())
        self.assertFalse(Path(".agents").exists())
        self.assertFalse(Path(".github").exists())

    def test_cursor_resolves_argument_placeholder(self):
        """Cursor has no argument-hint field and no substitution, so $ARGUMENTS goes."""
        add_skill("cursor:agent-builder")

        content = Path(".cursor/skills/agent-builder/SKILL.md").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("$ARGUMENTS", content)

    def test_copilot_installs_skill_directory(self):
        """Copilot skills ship as `.github/skills/<name>/SKILL.md`."""
        add_skill("copilot:agent-builder")

        target = Path(".github/skills/agent-builder/SKILL.md")
        self.assertTrue(target.is_file())
        content = target.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("---\nname: agent-builder\n"))
        self.assertIn("description:", content)
        self.assertIn("# Build a Railtracks Agent", content)

    def test_copilot_resolves_argument_placeholder(self):
        """Copilot's directory install ships no argument-hint field, so $ARGUMENTS goes."""
        add_skill("copilot:agent-builder")

        content = Path(".github/skills/agent-builder/SKILL.md").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("$ARGUMENTS", content)

    def test_claude_keeps_argument_placeholder(self):
        """Claude Code substitutes $ARGUMENTS at invocation, so it must be preserved."""
        add_skill("claude:agent-builder")

        content = Path(".claude/skills/agent-builder/SKILL.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("$ARGUMENTS", content)


@pytest.mark.parametrize("tool", SUPPORTED_TOOLS)
@pytest.mark.parametrize("force", [False, True])
def test_add_all_matches_individual_installs(tool, force, tmp_path, monkeypatch):
    individual = tmp_path / "individual"
    individual.mkdir()
    bulk = tmp_path / "bulk"
    bulk.mkdir()
    if force:
        for directory in (individual, bulk):
            monkeypatch.chdir(directory)
            for skill_name in SKILLS:
                add_skill(f"{tool}:{skill_name}")

    monkeypatch.chdir(individual)
    for skill_name in SKILLS:
        add_skill(f"{tool}:{skill_name}", force=force)
    expected = {
        path.relative_to(individual): path.read_bytes()
        for path in individual.rglob("*")
        if path.is_file()
    }

    monkeypatch.chdir(bulk)
    args = ["railtracks", "add", f"{tool}:all"]
    if force:
        args.append("--force")
    monkeypatch.setattr(sys, "argv", args)
    with patch("builtins.input", side_effect=AssertionError("Unexpected prompt")):
        main()
    actual = {
        path.relative_to(bulk): path.read_bytes()
        for path in bulk.rglob("*")
        if path.is_file()
    }
    assert actual == expected


@pytest.mark.parametrize("tool", SUPPORTED_TOOLS)
@pytest.mark.parametrize("preinstalled", [[next(iter(SKILLS))], ["rag"], list(SKILLS)])
def test_add_all_continues_after_skips(
    tool, preinstalled, tmp_path, monkeypatch, capsys
):
    bulk = tmp_path / "bulk"
    bulk.mkdir()
    monkeypatch.chdir(bulk)
    for name in preinstalled:
        add_skill(f"{tool}:{name}")
    for path in bulk.rglob("*"):
        if path.is_file():
            path.write_text(
                path.read_text(encoding="utf-8") + "\n# Keep my edits\n",
                encoding="utf-8",
            )

    individual = tmp_path / "individual"
    shutil.copytree(bulk, individual)
    monkeypatch.chdir(individual)
    for name in SKILLS:
        if name not in preinstalled:
            add_skill(f"{tool}:{name}")
    expected = {
        path.relative_to(individual): path.read_bytes()
        for path in individual.rglob("*")
        if path.is_file()
    }

    monkeypatch.chdir(bulk)
    capsys.readouterr()
    with patch("builtins.input", return_value="n") as prompt:
        add_skill(f"{tool}:all")
    # Every target (Copilot included, now that it is a directory install) prompts once
    # per edited pre-install, since the manifest can't prove those files are untouched.
    assert prompt.call_count == len(preinstalled)
    actual = {
        path.relative_to(bulk): path.read_bytes()
        for path in bulk.rglob("*")
        if path.is_file()
    }
    assert actual == expected
    installed = len(SKILLS) - len(preinstalled)
    assert (
        f"{installed} installed, {len(preinstalled)} skipped" in capsys.readouterr().out
    )


@pytest.mark.parametrize("tool", SUPPORTED_TOOLS)
def test_single_skill_preserves_skip_exit(tool, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    add_skill(f"{tool}:agent-builder")
    # Edit the install so the re-run can't prove it's untouched and must prompt; a
    # re-install over unedited output is silent by design (manifest checksums).
    for path in tmp_path.rglob("*"):
        if path.is_file():
            path.write_text(
                path.read_text(encoding="utf-8") + "\n# edited\n",
                encoding="utf-8",
            )
    with patch("builtins.input", return_value="n"), pytest.raises(SystemExit) as exc:
        add_skill(f"{tool}:agent-builder")
    assert exc.value.code == 0


@pytest.mark.parametrize("code", [1, 2, "installation failed"])
def test_add_all_propagates_installation_errors(code, monkeypatch, capsys):
    handler = MagicMock(side_effect=SystemExit(code))
    monkeypatch.setattr("railtracks.cli.install_skill_directory", handler)
    with pytest.raises(SystemExit) as exc:
        add_skill("claude:all")
    assert exc.value.code == code
    handler.assert_called_once()
    assert "installed," not in capsys.readouterr().out


def test_add_all_propagates_missing_skill(monkeypatch):
    monkeypatch.setitem(SKILLS, "missing-bundle", {})
    handler = MagicMock()
    monkeypatch.setattr("railtracks.cli.install_skill_directory", handler)
    with pytest.raises(SystemExit) as exc:
        add_skill("claude:all")
    assert exc.value.code == 1
    assert handler.call_count == len(SKILLS) - 1


def test_help_mentions_bulk_install(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["railtracks"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "railtracks add claude:all" in capsys.readouterr().out


@pytest.mark.parametrize("spec", ["unknown:all", "claude:unknown"])
def test_add_all_preserves_invalid_spec_errors(spec, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        add_skill(spec)
    assert exc.value.code == 1
    assert list(tmp_path.iterdir()) == []


class TestListSkills(unittest.TestCase):
    """Test `railtracks add --list`"""

    @patch("builtins.print")
    def test_list_skills_prints_every_registered_skill(self, mock_print):
        """Every skill in the registry shows up with its description"""
        list_skills()

        output = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        for skill_name, meta in SKILLS.items():
            self.assertIn(skill_name, output)
            self.assertIn(meta["description"], output)

    @patch("builtins.print")
    def test_list_skills_prints_supported_tools(self, mock_print):
        """The skill list is only actionable alongside the tools it installs for"""
        list_skills()

        output = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        for tool in SUPPORTED_TOOLS:
            self.assertIn(tool, output)

    @patch("railtracks.cli.list_skills")
    def test_add_list_flag_lists_instead_of_installing(self, mock_list):
        """`add --list` short-circuits before the <tool>:<skill> requirement"""
        with patch.object(sys, "argv", ["railtracks", "add", "--list"]):
            main()

        mock_list.assert_called_once()

    @patch("railtracks.cli.list_skills")
    def test_add_short_list_flag(self, mock_list):
        """`-l` is accepted as the short form"""
        with patch.object(sys, "argv", ["railtracks", "add", "-l"]):
            main()

        mock_list.assert_called_once()

    @patch("railtracks.cli.print_error")
    def test_add_without_spec_still_errors(self, mock_error):
        """A bare `add`, or a lone unrelated flag, remains a usage error"""
        with patch.object(sys, "argv", ["railtracks", "add", "--force"]):
            with self.assertRaises(SystemExit):
                main()

        mock_error.assert_called_once()

    @patch("railtracks.cli.add_skill")
    def test_add_force_before_spec(self, mock_add):
        """`--force` is accepted before the spec, as the usage text shows"""
        with patch.object(
            sys, "argv", ["railtracks", "add", "--force", "claude:agent-builder"]
        ):
            main()

        mock_add.assert_called_once_with("claude:agent-builder", force=True)

    @patch("railtracks.cli.add_skill")
    def test_add_force_after_spec(self, mock_add):
        """`--force` is also accepted after the spec"""
        with patch.object(
            sys, "argv", ["railtracks", "add", "claude:agent-builder", "--force"]
        ):
            main()

        mock_add.assert_called_once_with("claude:agent-builder", force=True)


class TestPortChecking(unittest.TestCase):
    """Test port checking functionality"""

    def test_is_port_in_use_available_port(self):
        """Test is_port_in_use returns False for available port"""
        # Use a high port number that's unlikely to be in use
        test_port = 65535
        result = is_port_in_use(test_port)
        self.assertFalse(result)

    def test_is_port_in_use_occupied_port(self):
        """Test is_port_in_use returns True for occupied port"""
        # Create a socket to occupy a port
        test_port = 65534
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as test_socket:
            test_socket.bind(("localhost", test_port))
            test_socket.listen(1)

            # Now check if the port is in use
            result = is_port_in_use(test_port)
            self.assertTrue(result)

    def test_is_port_in_use_by_an_app_on_every_address(self):
        """An app listening on every address has the port on localhost too"""
        with socket.create_server(("", 0)) as server:
            self.assertTrue(is_port_in_use(server.getsockname()[1]))

    @patch("railtracks.cli.print_error")
    @patch("railtracks.cli.is_port_in_use", return_value=True)
    @patch("railtracks.cli._visual_dependencies_available", return_value=True)
    @patch("railtracks.cli.sys.argv", ["railtracks", "viz"])
    def test_viz_command_port_in_use(self, _mock_deps, _mock_port, mock_print_error):
        """Test viz command exits with error when port is in use"""
        with self.assertRaises(SystemExit) as ctx:
            main()

        self.assertEqual(ctx.exception.code, 1)
        mock_print_error.assert_called_once_with(
            "Port 3031 is in use. Stop the other server, or pass `--port` "
            "to use another one."
        )

    def test_viz_command_port_available(self):
        """Test viz command behavior when port is available"""
        # Test that the port checking function works correctly
        # This is more of an integration test of the port checking logic

        # Test with a port that should be available
        test_port = 65533
        result = is_port_in_use(test_port)

        # The result should be a boolean
        self.assertIsInstance(result, bool)

        # If the port is available, we should be able to bind to it
        if not result:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as test_socket:
                try:
                    test_socket.bind(("localhost", test_port))
                    # If we get here, the port was indeed available
                    self.assertFalse(result)
                except OSError:
                    # Port became unavailable between checks
                    pass

    def test_port_checking_with_different_ports(self):
        """Test port checking with various port numbers"""
        # Test with a range of ports
        test_ports = [8080, 3000, 5000, 9000]

        for port in test_ports:
            result = is_port_in_use(port)
            # Result should be boolean
            self.assertIsInstance(result, bool)

            # If port is available, we should be able to bind to it
            if not result:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as test_socket:
                    try:
                        test_socket.bind(("localhost", port))
                        # If we get here, the port was indeed available
                        self.assertFalse(result)
                    except OSError:
                        # Port became unavailable between checks
                        pass

    def test_port_checking_edge_cases(self):
        """Test port checking with edge cases"""
        # Test with invalid port numbers
        with self.assertRaises(OverflowError):
            is_port_in_use(-1)

        # Port 0 is actually valid (lets OS assign port)
        result = is_port_in_use(0)
        self.assertIsInstance(result, bool)

        with self.assertRaises(OverflowError):
            is_port_in_use(65536)  # Port number too high

    @patch("railtracks.cli.socket.socket")
    def test_port_checking_socket_error(self, mock_socket_class):
        """Test port checking when socket operations fail"""
        # Mock socket to raise OSError
        mock_socket = MagicMock()
        mock_socket_class.return_value.__enter__.return_value = mock_socket

        for code, in_use in [
            (errno.EADDRINUSE, True),
            (errno.EACCES, False),
            (errno.EADDRNOTAVAIL, False),
        ]:
            with self.subTest(code=errno.errorcode[code]):
                mock_socket.bind.side_effect = OSError(code, "Socket error")
                self.assertIs(is_port_in_use(3030), in_use)

    @patch("railtracks.cli.socket.socket")
    def test_port_checking_without_ipv6(self, mock_socket_class):
        """An address family the machine doesn't support doesn't count as in use"""
        mock_socket_class.side_effect = OSError(errno.EAFNOSUPPORT, "Unsupported")
        self.assertFalse(is_port_in_use(3030))


def test_port_is_in_use_when_only_ipv6_localhost_is_taken(monkeypatch):
    addresses = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0)),
    ]
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as listener:
        try:
            listener.bind(("::1", 0))
        except OSError:
            pytest.skip("IPv6 loopback is not available")
        listener.listen()
        monkeypatch.setattr(
            "railtracks.cli.socket.getaddrinfo", lambda *_, **__: addresses
        )
        assert is_port_in_use(listener.getsockname()[1])


def test_port_is_free_right_after_its_server_stops():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port)) as client:
            connection, _ = listener.accept()
            connection.close()
            client.recv(1)
    assert not is_port_in_use(port)


class TestUIVersionTracking(unittest.TestCase):
    """Test UI version persistence and update-check logic"""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        self._original_railtracks_home = os.environ.pop("RAILTRACKS_HOME", None)
        os.chdir(self.test_dir)
        # Create .railtracks dir so the version file path is valid
        Path(".railtracks").mkdir()

    def tearDown(self):
        os.chdir(self.original_cwd)
        shutil.rmtree(self.test_dir)
        if self._original_railtracks_home is not None:
            os.environ["RAILTRACKS_HOME"] = self._original_railtracks_home

    # --- get_stored_ui_version ---

    def test_get_stored_ui_version_no_file(self):
        """Returns None when the version file does not exist"""
        result = get_stored_ui_version()
        self.assertIsNone(result)

    def test_get_stored_ui_version_with_file(self):
        """Returns the stored version string when the file exists"""
        Path(".railtracks/.beta_ui_version").write_text('"abc-etag-123"')
        result = get_stored_ui_version()
        self.assertEqual(result, '"abc-etag-123"')

    def test_get_stored_ui_version_strips_whitespace(self):
        """Strips leading/trailing whitespace from the stored value"""
        Path(".railtracks/.beta_ui_version").write_text("  etag-value  \n")
        result = get_stored_ui_version()
        self.assertEqual(result, "etag-value")

    # --- save_ui_version ---

    def test_save_ui_version_writes_file(self):
        """Writes the version string to the version file"""
        save_ui_version('"new-etag"')
        content = Path(".railtracks/.beta_ui_version").read_text()
        self.assertEqual(content, '"new-etag"')

    def test_save_ui_version_overwrites_existing(self):
        """Overwrites an existing version file"""
        Path(".railtracks/.beta_ui_version").write_text("old-etag")
        save_ui_version("new-etag")
        self.assertEqual(Path(".railtracks/.beta_ui_version").read_text(), "new-etag")

    # --- get_remote_ui_version ---

    @patch("railtracks.cli.urllib.request.urlopen")
    def test_get_remote_ui_version_returns_etag(self, mock_urlopen):
        """Returns the ETag header from the remote HEAD response"""
        mock_response = MagicMock()
        mock_response.headers.get.side_effect = lambda k: (
            '"remote-etag"' if k == "ETag" else None
        )
        mock_urlopen.return_value.__enter__.return_value = mock_response

        result = get_remote_ui_version()
        self.assertEqual(result, '"remote-etag"')

    @patch("railtracks.cli.urllib.request.urlopen")
    def test_get_remote_ui_version_falls_back_to_last_modified(self, mock_urlopen):
        """Falls back to Last-Modified when ETag is absent"""
        mock_response = MagicMock()
        mock_response.headers.get.side_effect = lambda k: (
            "Mon, 16 Mar 2026 00:00:00 GMT" if k == "Last-Modified" else None
        )
        mock_urlopen.return_value.__enter__.return_value = mock_response

        result = get_remote_ui_version()
        self.assertEqual(result, "Mon, 16 Mar 2026 00:00:00 GMT")

    @patch(
        "railtracks.cli.urllib.request.urlopen", side_effect=Exception("network error")
    )
    def test_get_remote_ui_version_returns_none_on_error(self, _mock_urlopen):
        """Returns None when the network request fails"""
        result = get_remote_ui_version()
        self.assertIsNone(result)

    # --- check_for_ui_update ---

    @patch("railtracks.cli._print_update_available")
    def test_check_no_stored_version_skips_check(self, mock_print):
        """Does nothing when no version is stored (first-time install)"""
        check_for_ui_update()
        mock_print.assert_not_called()

    @patch("railtracks.cli.get_remote_ui_version", return_value=None)
    @patch("railtracks.cli._print_update_available")
    def test_check_remote_unavailable_skips_warning(self, mock_print, _mock_remote):
        """Does not warn when the remote version cannot be fetched"""
        Path(".railtracks/.beta_ui_version").write_text("stored-etag")
        check_for_ui_update()
        mock_print.assert_not_called()

    @patch("railtracks.cli.get_remote_ui_version", return_value="stored-etag")
    @patch("railtracks.cli._print_update_available")
    def test_check_versions_match_no_warning(self, mock_print, _mock_remote):
        """Does not warn when stored and remote versions are the same"""
        Path(".railtracks/.beta_ui_version").write_text("stored-etag")
        check_for_ui_update()
        mock_print.assert_not_called()

    @patch("railtracks.cli.get_remote_ui_version", return_value="new-etag")
    @patch("railtracks.cli._print_update_available")
    def test_check_versions_differ_shows_warning(self, mock_print, _mock_remote):
        """Calls _print_update_available when remote version differs from stored"""
        Path(".railtracks/.beta_ui_version").write_text("old-etag")
        check_for_ui_update()
        mock_print.assert_called_once()

    # --- _print_update_available ---

    @patch("builtins.print")
    def test_print_update_available_contains_update_command(self, mock_print):
        """Printed message includes the 'railtracks update' command"""
        _print_update_available()
        mock_print.assert_called_once()
        printed_text = mock_print.call_args[0][0]
        self.assertIn("'railtracks update'", printed_text)

    @patch("builtins.print")
    def test_print_update_available_names_legacy_flag(self, mock_print):
        """A legacy UI notice points at the command that updates the legacy UI"""
        _print_update_available(legacy=True)
        self.assertIn("'railtracks update --legacy'", mock_print.call_args[0][0])

    # --- version file location ---

    def test_ui_version_file_inside_railtracks_home(self):
        """Version file is stored inside the resolved railtracks home directory"""
        from railtracks.paths import resolve_railtracks_home

        version_file = resolve_railtracks_home() / ".beta_ui_version"
        save_ui_version("test-etag")
        self.assertTrue(
            version_file.exists(),
            f"Version file not found at expected location: {version_file}",
        )

    @patch.dict(os.environ, {"RAILTRACKS_BETA_UI_URL": "https://example.test/beta.zip"})
    def test_beta_ui_url_can_be_configured_at_runtime(self):
        """Beta builds do not require patching an installed package."""
        import railtracks.cli as cli_module

        self.assertEqual(
            cli_module._ui_url(legacy=False), "https://example.test/beta.zip"
        )

    # --- temp file cleanup on failure ---

    @patch("railtracks.cli.sys.exit")
    @patch("railtracks.cli.urllib.request.urlopen")
    def test_temp_file_deleted_on_extraction_failure(self, mock_urlopen, mock_exit):
        """Temp zip file is cleaned up even when zip extraction fails"""
        # Provide a response that returns invalid zip bytes
        mock_response = MagicMock()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.headers.get.return_value = None
        mock_response.read.return_value = b"not a zip file"
        mock_urlopen.return_value = mock_response

        captured_paths = []
        real_named_temporary_file = tempfile.NamedTemporaryFile

        def capturing_ntf(**kwargs):
            f = real_named_temporary_file(**kwargs)
            captured_paths.append(f.name)
            return f

        with patch(
            "railtracks.cli.tempfile.NamedTemporaryFile", side_effect=capturing_ntf
        ):
            import railtracks.cli as cli_module

            cli_module.download_and_extract_ui()

        # sys.exit should have been called due to BadZipFile
        mock_exit.assert_called()
        # The temp file should have been deleted by the finally block
        for path in captured_paths:
            self.assertFalse(
                os.path.exists(path), f"Temp file {path} was not cleaned up"
            )

    # --- background thread for update check ---

    @patch("railtracks.cli.download_and_extract_ui")
    @patch("railtracks.cli.check_for_ui_update")
    @patch("railtracks.cli.viz_server.RailtracksServer")
    @patch("railtracks.cli.create_railtracks_dir")
    @patch("railtracks.cli.is_port_in_use", return_value=False)
    @patch("railtracks.cli._visual_dependencies_available", return_value=True)
    @patch("railtracks.cli.sys.argv", ["railtracks", "viz"])
    def test_viz_runs_update_check_in_background_thread(
        self, _mock_deps, _mock_port, _mock_dir, mock_server, mock_check, mock_download
    ):
        """viz command runs check_for_ui_update in a daemon thread, not blocking main"""
        Path(".railtracks/beta-ui").mkdir(parents=True, exist_ok=True)
        Path(".railtracks/beta-ui/index.html").write_text("ok")
        thread_kwargs = {}

        real_thread = threading.Thread

        def capturing_thread(**kwargs):
            if kwargs.get("target") is mock_check:
                thread_kwargs.update(kwargs)
            return real_thread(**kwargs)

        mock_server_instance = MagicMock()
        mock_server.return_value = mock_server_instance

        import railtracks.cli as cli_module

        with patch("railtracks.cli.threading.Thread", side_effect=capturing_thread):
            cli_module.main()

        self.assertIs(
            thread_kwargs.get("target"),
            mock_check,
            "check_for_ui_update should be the thread target",
        )
        self.assertTrue(
            thread_kwargs.get("daemon"), "Update-check thread should be a daemon thread"
        )
        mock_download.assert_not_called()

    @patch("railtracks.cli.download_and_extract_ui")
    @patch("railtracks.cli.viz_server.RailtracksServer")
    @patch("railtracks.cli.create_railtracks_dir")
    @patch("railtracks.cli.is_port_in_use", return_value=False)
    @patch("railtracks.cli._visual_dependencies_available", return_value=True)
    @patch("railtracks.cli.sys.argv", ["railtracks", "viz"])
    def test_viz_downloads_ui_when_bundle_missing(
        self, _mock_deps, _mock_port, _mock_dir, mock_server, mock_download
    ):
        """viz command downloads UI bundle when local index.html is missing"""
        mock_server_instance = MagicMock()
        mock_server.return_value = mock_server_instance

        import railtracks.cli as cli_module

        cli_module.main()

        mock_download.assert_called_once()


@pytest.fixture
def run_viz(monkeypatch, tmp_path):
    """Run `railtracks viz <flags>` with the server, download and port check mocked.

    The project has only the legacy UI installed, as after a pre-v2 `railtracks init`.
    """
    legacy_ui = tmp_path / ".railtracks" / "ui"
    legacy_ui.mkdir(parents=True)
    (legacy_ui / "index.html").write_text("legacy")
    monkeypatch.setenv("RAILTRACKS_HOME", str(tmp_path))
    monkeypatch.setattr("railtracks.cli.is_port_in_use", lambda port: False)
    monkeypatch.setattr("railtracks.cli.check_for_ui_update", MagicMock())
    mocks = MagicMock()
    monkeypatch.setattr("railtracks.cli.download_and_extract_ui", mocks.download)
    monkeypatch.setattr("railtracks.cli.viz_server.RailtracksServer", mocks.server)

    def run(*flags):
        monkeypatch.setattr(sys, "argv", ["railtracks", "viz", *flags])
        main()
        return mocks

    return run


@pytest.mark.parametrize(
    "flags, port, ui_subdir, legacy, ui_port",
    [
        ([], 3031, "beta-ui", False, 3031),
        (["--beta"], 3031, "beta-ui", False, 3031),
        (["--legacy"], 3030, "ui", True, 3030),
        (["--port", "3031"], 3031, "beta-ui", False, 3031),
        (["--port", "4000"], 4000, "beta-ui", False, 3031),
        (["--port=4000"], 4000, "beta-ui", False, 3031),
        (["--legacy", "--port", "4001"], 4001, "ui", True, 4001),
        (["--port=4001", "--legacy"], 4001, "ui", True, 4001),
    ],
)
def test_viz_flags_pick_ui_and_port(run_viz, flags, port, ui_subdir, legacy, ui_port):
    mocks = run_viz(*flags)
    mocks.server.assert_called_once_with(
        port=port,
        ui_subdir=ui_subdir,
        legacy=legacy,
        ui_port=ui_port,
        ui_running=False,
    )


@pytest.mark.parametrize("shared", [True, False])
def test_viz_port_joins_a_running_ui_or_brings_its_own(
    run_viz, monkeypatch, capsys, shared
):
    monkeypatch.setattr("railtracks.cli.is_port_in_use", lambda port: port == 3031)
    monkeypatch.setattr("railtracks.cli._serves_shared_ui", lambda port: shared)

    mocks = run_viz("--port", "4000")

    mocks.server.assert_called_once_with(
        port=4000,
        ui_subdir="beta-ui",
        legacy=False,
        ui_port=3031 if shared else 4000,
        ui_running=shared,
    )
    assert mocks.download.called is not shared
    note = "Port 3031 is taken by another app or an older railtracks UI"
    assert (note in capsys.readouterr().out) is not shared


@pytest.mark.parametrize(
    "status, page, shared",
    [
        (200, f"<head>{UI_LINK_TAG} /></head>", True),
        (200, "<title>Conductr Local</title>", False),
        (404, UI_LINK_TAG, False),
    ],
)
def test_serves_shared_ui_reads_the_running_page(monkeypatch, status, page, shared):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(page.encode())

        def log_message(self, *args):
            pass

    # A proxy setting must not send the check for a local port somewhere else.
    monkeypatch.setenv("http_proxy", "http://localhost:1")
    with HTTPServer(("localhost", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        assert _serves_shared_ui(server.server_port) is shared
        server.shutdown()


def test_serves_shared_ui_is_false_for_a_port_that_does_not_speak_http():
    with socket.create_server(("localhost", 0)) as server:

        def answer():
            connection, _ = server.accept()
            with connection:
                connection.recv(1024)
                connection.sendall(b"not http\r\n")

        threading.Thread(target=answer, daemon=True).start()
        assert _serves_shared_ui(server.getsockname()[1]) is False


def test_viz_downloads_v2_when_only_legacy_ui_is_installed(run_viz):
    run_viz().download.assert_called_once_with(legacy=False)


def test_viz_legacy_uses_the_installed_legacy_ui(run_viz):
    run_viz("--legacy").download.assert_not_called()


@pytest.mark.parametrize("flags, noted", [(["--beta"], True), ([], False)])
def test_viz_beta_prints_note(run_viz, capsys, flags, noted):
    run_viz(*flags)
    assert ("`--beta` is no longer needed" in capsys.readouterr().out) is noted


def test_viz_rejects_beta_with_legacy(run_viz, capsys):
    with pytest.raises(SystemExit) as exc:
        run_viz("--beta", "--legacy")
    assert exc.value.code == 1
    assert "can't be used together" in capsys.readouterr().out


@pytest.mark.parametrize(
    "flags, got",
    [
        (["--port"], ""),
        (["--port="], ""),
        (["--port", "--legacy"], ", got '--legacy'"),
        (["--port", "abc"], ", got 'abc'"),
        (["--port=40.5"], ", got '40.5'"),
        (["--port", "0"], ", got '0'"),
        (["--port", "-1"], ", got '-1'"),
        (["--port", "65536"], ", got '65536'"),
    ],
)
def test_viz_rejects_invalid_port(run_viz, capsys, flags, got):
    with pytest.raises(SystemExit) as exc:
        run_viz(*flags)
    assert exc.value.code == 1
    expected = f"`--port` needs an integer from 1 to 65535{got}."
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv, legacy",
    [
        (["init"], False),
        (["update"], False),
        (["update", "--beta"], False),
        (["update", "--legacy"], True),
    ],
)
def test_init_and_update_pick_the_ui_to_download(monkeypatch, tmp_path, argv, legacy):
    monkeypatch.setenv("RAILTRACKS_HOME", str(tmp_path))
    urlopen = MagicMock(side_effect=urllib.error.URLError("offline"))
    monkeypatch.setattr("railtracks.cli.urllib.request.urlopen", urlopen)
    monkeypatch.setattr(sys, "argv", ["railtracks", *argv])
    with pytest.raises(SystemExit):
        main()
    urlopen.assert_called_once_with(legacy_ui_url if legacy else ui_url)


@pytest.fixture
def start_server(monkeypatch, tmp_path):
    """Start a `RailtracksServer` in the project `my agent`, with uvicorn mocked.

    Returns the uvicorn server and the address the browser was sent to.
    """
    monkeypatch.setenv("RAILTRACKS_HOME", str(tmp_path / "my agent"))
    monkeypatch.setattr("railtracks.cli.viz_server._UI_SUBDIR", "beta-ui")
    monkeypatch.setattr("railtracks.cli.viz_server._UI_PORT", None)
    uvicorn_server = MagicMock()
    monkeypatch.setattr("railtracks.cli.viz_server.uvicorn.Server", uvicorn_server)
    monkeypatch.setattr("railtracks.cli.viz_server.time.sleep", lambda _: None)
    opened = threading.Event()
    browser = MagicMock(side_effect=lambda _: opened.set())
    monkeypatch.setattr("railtracks.cli.viz_server.webbrowser.open", browser)

    def start(**kwargs):
        RailtracksServer(**kwargs).start()
        assert opened.wait(timeout=5)
        browser.assert_called_once()
        return uvicorn_server, browser.call_args.args[0]

    return start


@pytest.mark.parametrize(
    "legacy, url",
    [
        (False, "http://localhost:4000/?source=self"),
        (True, "http://localhost:4000"),
    ],
)
def test_server_uses_its_port_and_warns_only_for_v2(start_server, capsys, legacy, url):
    uvicorn_server, opened = start_server(port=4000, legacy=legacy)

    assert opened == url
    assert uvicorn_server.call_args.args[0].port == 4000
    uvicorn_server.return_value.run.assert_called_once_with(sockets=None)
    out = capsys.readouterr().out
    assert "running at http://localhost:4000" in out
    assert "Serving files from" in out
    assert ("Use `railtracks viz --legacy`" in out) is not legacy


def test_server_joins_a_running_ui(start_server, capsys):
    uvicorn_server, opened = start_server(port=4000, ui_port=3031, ui_running=True)

    assert opened == (
        "http://localhost:3031/?source=http://localhost:4000&name=my+agent"
    )
    uvicorn_server.return_value.run.assert_called_once_with(sockets=None)
    out = capsys.readouterr().out
    assert "UI: http://localhost:3031 (already running)" in out
    assert "Serving files from" not in out


@pytest.fixture
def free_ports():
    """Two different ports that nothing is using."""
    with (
        socket.create_server(("localhost", 0)) as first,
        socket.create_server(("localhost", 0)) as second,
    ):
        return first.getsockname()[1], second.getsockname()[1]


def test_server_listens_on_both_ports_when_no_ui_is_running(start_server, free_ports):
    port, ui_port = free_ports
    uvicorn_server, _ = start_server(port=port, ui_port=ui_port)

    sockets = uvicorn_server.return_value.run.call_args.kwargs["sockets"]
    try:
        assert {sock.getsockname()[1] for sock in sockets} == {port, ui_port}
    finally:
        for sock in sockets:
            sock.close()


def test_server_listens_once_on_a_repeated_address(monkeypatch, free_ports):
    """`localhost` on two lines of /etc/hosts resolves to the same address twice"""
    resolve = socket.getaddrinfo
    monkeypatch.setattr(
        "railtracks.cli.viz_server.socket.getaddrinfo",
        lambda *args, **kwargs: resolve(*args, **kwargs) * 2,
    )
    port, ui_port = free_ports

    sockets = RailtracksServer(port=port, ui_port=ui_port)._open_sockets()
    try:
        addresses = [sock.getsockname() for sock in sockets]
        assert {address[1] for address in addresses} == {port, ui_port}
        assert len(addresses) == len(set(addresses))
    finally:
        for sock in sockets:
            sock.close()


def test_server_exits_when_a_port_is_taken_before_it_listens(free_ports, capsys):
    port, ui_port = free_ports
    with socket.create_server(("localhost", port)):
        with pytest.raises(SystemExit) as exc:
            RailtracksServer(port=port, ui_port=ui_port)._open_sockets()
    assert exc.value.code == 1
    assert "Could not listen on ports" in capsys.readouterr().out


def test_data_port_redirects_to_the_ui(monkeypatch, tmp_path):
    ui = tmp_path / ".railtracks" / "beta-ui"
    ui.mkdir(parents=True)
    (ui / "index.html").write_text("the UI")
    monkeypatch.setenv("RAILTRACKS_HOME", str(tmp_path))
    monkeypatch.setattr("railtracks.cli.viz_server._UI_PORT", 3031)

    assert TestClient(app, base_url="http://localhost:3031").get("/").text == "the UI"

    data = TestClient(app, base_url="http://localhost:4000", follow_redirects=False)
    # The port comes from the connection, so a `Host` header can't change it.
    response = data.get("/", headers={"Host": "localhost:3031"})
    assert response.status_code == 307
    assert response.headers["location"] == (
        f"http://localhost:3031/?source=http://localhost:4000&name={tmp_path.name}"
    )
    assert data.get("/index.html").status_code == 404
    assert data.get("/openapi.json").status_code == 200


class TestMainDispatch(unittest.TestCase):
    """Test the main() CLI entrypoint dispatching"""

    @patch("railtracks.cli._print_help")
    @patch("railtracks.cli.sys.argv", ["railtracks"])
    def test_no_args_shows_help_and_exits(self, mock_help):
        """main() with no command shows help and exits"""
        with self.assertRaises(SystemExit) as ctx:
            main()
        self.assertEqual(ctx.exception.code, 1)
        mock_help.assert_called_once()

    @patch("builtins.print")
    @patch("railtracks.cli.sys.argv", ["railtracks", "bogus"])
    def test_unknown_command_exits(self, mock_print):
        """main() with an unknown command prints error and exits"""
        with self.assertRaises(SystemExit) as ctx:
            main()
        self.assertEqual(ctx.exception.code, 1)
        printed = [call[0][0] for call in mock_print.call_args_list]
        self.assertTrue(any("bogus" in s for s in printed))

    @patch("railtracks.cli.print_error")
    @patch("railtracks.cli.print_status")
    @patch("railtracks.cli._visual_dependencies_available", return_value=False)
    @patch("railtracks.cli.sys.argv", ["railtracks", "viz"])
    def test_viz_exits_when_visual_deps_missing(
        self, _mock_deps, mock_status, mock_error
    ):
        """main() viz exits gracefully when visual extras are not installed"""
        with self.assertRaises(SystemExit) as ctx:
            main()
        self.assertEqual(ctx.exception.code, 1)
        error_messages = " ".join(c[0][0] for c in mock_error.call_args_list)
        self.assertIn("optional dependencies", error_messages)

    @patch("railtracks.cli.init_railtracks")
    @patch("railtracks.cli.sys.argv", ["railtracks", "init"])
    def test_init_command(self, mock_init):
        """main() dispatches 'init' to init_railtracks()"""
        main()
        mock_init.assert_called_once()

    @patch("railtracks.cli.update_railtracks")
    @patch("railtracks.cli.sys.argv", ["railtracks", "update"])
    def test_update_command(self, mock_update):
        """main() dispatches 'update' to update_railtracks()"""
        main()
        mock_update.assert_called_once()

    @patch("railtracks.cli.print_error")
    @patch("railtracks.cli.sys.argv", ["railtracks", "add"])
    def test_add_no_spec_exits(self, mock_error):
        """main() add with no spec shows usage and exits"""
        with self.assertRaises(SystemExit) as ctx:
            main()
        self.assertEqual(ctx.exception.code, 1)


class TestVisualDepsCheck(unittest.TestCase):
    """Test _visual_dependencies_available()"""

    @patch("railtracks.cli.importlib.util.find_spec")
    def test_returns_true_when_both_present(self, mock_find_spec):
        mock_find_spec.return_value = MagicMock()
        self.assertTrue(_visual_dependencies_available())

    @patch("railtracks.cli.importlib.util.find_spec")
    def test_returns_false_when_fastapi_missing(self, mock_find_spec):
        mock_find_spec.side_effect = lambda name: (
            None if name == "fastapi" else MagicMock()
        )
        self.assertFalse(_visual_dependencies_available())

    @patch("railtracks.cli.importlib.util.find_spec")
    def test_returns_false_when_uvicorn_missing(self, mock_find_spec):
        mock_find_spec.side_effect = lambda name: (
            None if name == "uvicorn" else MagicMock()
        )
        self.assertFalse(_visual_dependencies_available())


class TestLazyGetattr(unittest.TestCase):
    """Test __getattr__ lazy exports on railtracks.cli"""

    def test_app_resolves(self):
        """railtracks.cli.app lazily loads the FastAPI app from viz_server"""
        import railtracks.cli as cli_module

        self.assertIsNotNone(cli_module.app)
        from railtracks.cli.viz_server import app as direct_app

        self.assertIs(cli_module.app, direct_app)

    def test_railtracks_server_resolves(self):
        """railtracks.cli.RailtracksServer lazily loads the class from viz_server"""
        import railtracks.cli as cli_module

        self.assertIs(cli_module.RailtracksServer, RailtracksServer)

    def test_unknown_attr_raises(self):
        """Accessing an undefined name raises AttributeError"""
        import railtracks.cli as cli_module

        with self.assertRaises(AttributeError):
            _ = cli_module.nonexistent_thing


if __name__ == "__main__":
    unittest.main()
