import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, PropertyMock, patch

import pytest
import railtracks as rt
from railtracks import Session, session
from railtracks.context.central import delete_globals


# ================= START Mock Fixture ============
@pytest.fixture
def mock_dependencies(monkeypatch):
    m_get_global_config = MagicMock()
    m_rt_publisher = MagicMock()
    m_execution_info = MagicMock(create_new=MagicMock())
    m_coordinator = MagicMock()
    m_rt_state = MagicMock()
    m_register_globals = MagicMock()
    m_delete_globals = MagicMock()

    m_get_global_config.return_value.precedence_overwritten.return_value.save_state = (
        False
    )
    m_get_global_config.return_value.precedence_overwritten.return_value.payload_callback = None

    monkeypatch.setattr("railtracks._session.get_global_config", m_get_global_config)
    monkeypatch.setattr("railtracks._session.Publisher", m_rt_publisher)
    monkeypatch.setattr("railtracks._session.ExecutionInfo", m_execution_info)
    monkeypatch.setattr("railtracks._session.Coordinator", m_coordinator)
    monkeypatch.setattr("railtracks._session.RTState", m_rt_state)
    monkeypatch.setattr("railtracks._session.register_globals", m_register_globals)
    monkeypatch.setattr("railtracks._session.delete_globals", m_delete_globals)

    return {
        "get_global_config": m_get_global_config,
        "Publisher": m_rt_publisher,
        "ExecutionInfo": m_execution_info,
        "Coordinator": m_coordinator,
        "RTState": m_rt_state,
        "register_globals": m_register_globals,
        "delete_globals": m_delete_globals,
    }


@pytest.fixture(autouse=True)
def _clear_leaked_context():
    """Reset the run context left set by tests that never close their `Session()`.

    The `save_state` deprecation-lane tests construct `Session()` without closing it; a
    later `with Session():` hides that in a full-file run, but `-k` selection does not.
    """
    yield
    delete_globals()


# ================ END Mock Fixture ===============


# ================= START Session: Construction & Context Manager ============
def test_runner_construction_with_explicit_config_and_context(mock_dependencies):
    context = {"foo": "bar"}
    # Setup mocks with needed API
    state_mock = mock_dependencies["RTState"].return_value
    info_mock = MagicMock()
    state_mock.info = info_mock

    # Should not raise
    r = Session(context=context)
    assert hasattr(r, "publisher")
    assert hasattr(r, "rt_state")
    assert hasattr(r, "coordinator")
    assert r.rt_state.info == info_mock


def test_runner_construction_with_defaults(mock_dependencies):
    # Should call get_global_config()
    Session()
    assert mock_dependencies["get_global_config"].called


def test_runner_context_manager_closes_on_exit(
    mock_dependencies, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    context = {}
    runner = Session(context=context)
    with patch.object(runner, "_close") as mock_close:
        with runner:
            pass
        mock_close.assert_called_once()


# ================ END Session: Construction & Context Manager ===============


# ================= START Session: Singleton/Instance Id Behavior ============


def test_session_name_is_taken_from_executor_config():
    name = "abc123"

    r = Session(name=name)
    assert r.name == name


# ================ END Session: Singleton/Instance Id Behavior ===============


# ================= START Session: setup_subscriber ===============


def test_setup_subscriber_adds_subscriber_if_present():
    sub_subscriber = Mock()
    runner = Session(broadcast_callback=sub_subscriber)
    runner.publisher = MagicMock()
    with patch(
        "railtracks._session.event_subscriber", return_value="fake_event_sub"
    ) as m_event:
        runner._setup_subscriber()
        runner.publisher.subscribe.assert_called_once_with(
            "fake_event_sub", name="Broadcast Callback Subscriber"
        )
        m_event.assert_called_once_with(sub_subscriber)


def test_setup_subscriber_noop_if_no_subscriber(mock_dependencies):
    runner = Session()
    runner.executor_config.subscriber = None
    runner.publisher = MagicMock()
    with patch("railtracks._session.event_subscriber") as m_event:
        runner._setup_subscriber()
        runner.publisher.subscribe.assert_not_called()
        m_event.assert_not_called()


# ================ END Session: setup_subscriber ===============


# ================= START Session: _close & __exit__ ===============


def test_close_calls_shutdown_and_delete(mock_dependencies):
    """Test that _close calls shutdown and delete_globals."""
    runner = Session()
    runner.rt_state = MagicMock()
    runner._close()
    assert runner.rt_state.shutdown.called
    assert mock_dependencies["delete_globals"].called


# ================ END Session: _close & __exit__ ===============


# ================= START Session: info property ===============


def test_info_property_returns_rt_state_info(mock_dependencies):
    runner = Session()
    rt_info = MagicMock()
    runner.rt_state.info = rt_info
    assert runner.info is rt_info


# ================ END Session: info property ===============


# ================= START Session: Check saved data ===============
# tmp_path is a pytest fixture that provides a temporary directory, built in to pytest
def test_session_saves_data(tmp_path, monkeypatch):
    """Test that session saves execution data to JSON file in temp directory."""
    name = "abs53562j12h267"
    monkeypatch.setenv("RAILTRACKS_ALLOW_PERSISTENCE", "1")
    monkeypatch.delenv("RAILTRACKS_DISABLE_EVENTS", raising=False)
    monkeypatch.delenv("RAILTRACKS_HOME", raising=False)
    monkeypatch.chdir(tmp_path)

    serialization_mock = {"Key": "Value"}

    with patch.object(Session, "info", new_callable=PropertyMock) as mock_info:
        mock_info.return_value.graph_serialization.return_value = serialization_mock

        r = Session(name=name, save_state=True)
        r.__exit__(None, None, None)

        # Verify file was created in temp directory
        sessions_dir = tmp_path / ".railtracks" / "data" / "sessions"
        assert sessions_dir.exists(), (
            f"Sessions directory not created at {sessions_dir}"
        )

        files = list(sessions_dir.glob("*.json"))
        assert len(files) == 1, f"Expected 1 file, found {len(files)}"

        file_path = files[0]
        assert file_path.name.startswith(f"{name}_"), (
            f"Unexpected filename: {file_path.name}"
        )
        assert r._identifier in file_path.name, (
            f"Session ID not in filename: {file_path.name}"
        )

        # Verify file has content
        content = json.loads(file_path.read_text())
        assert "runs" in content, "'runs' key missing from saved data"
        assert content["runs"] == serialization_mock, "Serialization data mismatch"
        assert content["session_name"] == name, "Session name mismatch"
        assert "session_id" in content, "'session_id' key missing from saved data"


def test_session_save_writes_railtracks_gitignore(
    allow_persistence, tmp_path, monkeypatch
):
    monkeypatch.setenv("RAILTRACKS_HOME", str(tmp_path))

    with patch.object(Session, "info", new_callable=PropertyMock) as mock_info:
        mock_info.return_value.graph_serialization.return_value = {}

        Session(name="gitignore", save_state=True).__exit__(None, None, None)

    assert (tmp_path / ".railtracks" / ".gitignore").exists()


def test_session_not_saves_data(tmp_path, monkeypatch):
    """Test that session does not save data when save_state=False."""
    monkeypatch.chdir(tmp_path)

    serialization_mock = '{"Key": "Value"}'
    run_id = "Run 2"

    with patch.object(Session, "info", new_callable=PropertyMock) as mock_info:
        mock_info.return_value.graph_serialization.return_value = serialization_mock

        r = Session(name=run_id, save_state=False)
        r.__exit__(None, None, None)

    # Verify no files were created
    sessions_dir = tmp_path / ".railtracks" / "data" / "sessions"
    if sessions_dir.exists():
        files = list(sessions_dir.glob("*.json"))
        assert len(files) == 0, (
            f"Expected no files to be created, but found {len(files)}"
        )
    # If directory doesn't exist, that's also fine - nothing was saved


# ================= Deprecation lane for save_state default (#1049) =================


def test_session_implicit_default_save_state_is_true_and_no_warning(
    monkeypatch, recwarn
):
    """Implicit save_state resolves to True (save) silently."""
    monkeypatch.setenv("RAILTRACKS_ALLOW_PERSISTENCE", "1")
    monkeypatch.delenv("RAILTRACKS_DISABLE_EVENTS", raising=False)
    r = Session()
    assert r.executor_config.save_state is True
    save_state_warnings = [
        w
        for w in recwarn.list
        if issubclass(w.category, DeprecationWarning)
        and "save_state parameter is being deprecated" in str(w.message)
    ]
    assert save_state_warnings == []


def test_session_explicit_save_state_true(monkeypatch, recwarn):
    monkeypatch.setenv("RAILTRACKS_ALLOW_PERSISTENCE", "1")
    monkeypatch.delenv("RAILTRACKS_DISABLE_EVENTS", raising=False)
    r = Session(save_state=True)
    assert r.executor_config.save_state is True
    assert not [
        w
        for w in recwarn.list
        if issubclass(w.category, DeprecationWarning) and "save_state" in str(w.message)
    ]


def test_session_explicit_save_state_false(monkeypatch, recwarn):
    monkeypatch.setenv("RAILTRACKS_ALLOW_PERSISTENCE", "1")
    monkeypatch.delenv("RAILTRACKS_DISABLE_EVENTS", raising=False)
    r = Session(save_state=False)
    assert r.executor_config.save_state is False
    assert not [
        w
        for w in recwarn.list
        if issubclass(w.category, DeprecationWarning) and "save_state" in str(w.message)
    ]


def test_env_var_wins_over_explicit_save_state_true(monkeypatch):
    """RAILTRACKS_DISABLE_EVENTS=True beats an explicit save_state=True — the
    env var is the ops-level kill switch and takes precedence."""
    monkeypatch.setenv("RAILTRACKS_ALLOW_PERSISTENCE", "1")
    monkeypatch.setenv("RAILTRACKS_DISABLE_EVENTS", "True")
    r = Session(save_state=True)
    assert r.executor_config.save_state is False


def test_session_exit_skips_save_when_disable_events_env_set(tmp_path, monkeypatch):
    """RAILTRACKS_DISABLE_EVENTS=True wins over save_state=True at __exit__ time
    too. Nothing is written, no log noise."""
    monkeypatch.setenv("RAILTRACKS_ALLOW_PERSISTENCE", "1")
    monkeypatch.setenv("RAILTRACKS_DISABLE_EVENTS", "True")
    monkeypatch.delenv("RAILTRACKS_HOME", raising=False)
    monkeypatch.chdir(tmp_path)

    with patch.object(Session, "info", new_callable=PropertyMock) as mock_info:
        mock_info.return_value.graph_serialization.return_value = {"Key": "Value"}

        r = Session(name="disabled", save_state=True)
        r.__exit__(None, None, None)

    sessions_dir = tmp_path / ".railtracks" / "data" / "sessions"
    assert not sessions_dir.exists() or not list(sessions_dir.glob("*.json"))


def test_session_exit_swallows_oserror_on_readonly_disk(tmp_path, monkeypatch, caplog):
    """When save_state=True and the filesystem is read-only, __exit__ returns
    cleanly with a WARN and no ERROR / traceback."""
    import logging

    monkeypatch.setenv("RAILTRACKS_ALLOW_PERSISTENCE", "1")
    monkeypatch.delenv("RAILTRACKS_DISABLE_EVENTS", raising=False)
    monkeypatch.delenv("RAILTRACKS_HOME", raising=False)
    monkeypatch.chdir(tmp_path)

    original_mkdir = Path.mkdir

    def _refuse(self, *args, **kwargs):
        if "sessions" in self.parts:
            raise OSError(30, "Read-only file system")
        return original_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _refuse)

    with patch.object(Session, "info", new_callable=PropertyMock) as mock_info:
        mock_info.return_value.graph_serialization.return_value = {"Key": "Value"}

        r = Session(name="ro", save_state=True)
        with caplog.at_level(logging.WARNING, logger="railtracks"):
            r.__exit__(None, None, None)

    warns = [
        rec
        for rec in caplog.records
        if "Could not persist session state to disk" in rec.getMessage()
    ]
    assert warns, "expected a warning about the failed session save"
    assert "RAILTRACKS_DISABLE_EVENTS=True" in warns[0].getMessage()
    assert [rec for rec in caplog.records if rec.levelname == "ERROR"] == []


def test_session_fallback_on_invalid_name(tmp_path, monkeypatch):
    """Test that session falls back to identifier-only filename when name causes issues."""
    monkeypatch.setenv("RAILTRACKS_ALLOW_PERSISTENCE", "1")
    monkeypatch.delenv("RAILTRACKS_DISABLE_EVENTS", raising=False)
    monkeypatch.delenv("RAILTRACKS_HOME", raising=False)
    monkeypatch.chdir(tmp_path)

    # Use a name that would cause issues in file path creation
    invalid_name = "test/invalid:name*with|bad<chars>"

    serialization_mock = {"Key": "Value"}

    with patch.object(Session, "info", new_callable=PropertyMock) as mock_info:
        mock_info.return_value.graph_serialization.return_value = serialization_mock

        # Mock Path.touch to raise an exception when the path contains the invalid name in the filename
        original_touch = Path.touch

        def mock_touch(self, *args, **kwargs):
            # Only raise exception if the invalid name is in the filename part (not just any path)
            if invalid_name in self.name:
                raise OSError("Invalid characters in filename")
            return original_touch(self, *args, **kwargs)

        with (
            patch.object(Path, "touch", mock_touch),
            patch("railtracks._session.logger") as mock_logger,
        ):
            r = Session(name=invalid_name, save_state=True)
            r.__exit__(None, None, None)

            # Verify that a warning was logged about the invalid name
            mock_logger.warning.assert_called()
            warning_calls = [call[0][0] for call in mock_logger.warning.call_args_list]
            fallback_warning = None
            for warning_call in warning_calls:
                if "falling back to using the unique identifier only" in warning_call:
                    fallback_warning = warning_call
                    break

            assert fallback_warning is not None, "Expected fallback warning not found"
            assert invalid_name in fallback_warning

            # Verify that the fallback file was created (identifier only) in temp directory
            sessions_dir = tmp_path / ".railtracks" / "data" / "sessions"
            assert sessions_dir.exists(), (
                f"Sessions directory not created at {sessions_dir}"
            )

            fallback_path = sessions_dir / f"{r._identifier}.json"
            assert fallback_path.exists(), (
                f"Fallback file not created at {fallback_path}"
            )

            # Verify file has content
            content = json.loads(fallback_path.read_text())
            assert "runs" in content, "'runs' key missing from saved data"


# ================= START Session: Decorator Tests ===============


def test_session_decorator_creates_function():
    """Test that the session decorator returns a decorator function."""
    decorator = session()
    assert callable(decorator)


def test_session_decorator_with_parameters():
    """Test session decorator with various parameters."""
    decorator = session(
        timeout=30,
        context={"test": "value"},
        end_on_error=True,
    )
    assert callable(decorator)


@pytest.mark.asyncio
async def test_session_decorator_wraps_async_function(
    mock_dependencies, tmp_path, monkeypatch
):
    """Test that the decorator properly wraps an async function and returns tuple."""
    monkeypatch.chdir(tmp_path)

    @session(timeout=10)
    async def test_function():
        return "test_result"

    result, session_obj = await test_function()
    assert result == "test_result"
    assert isinstance(session_obj, Session)


@pytest.mark.asyncio
async def test_session_decorator_with_function_args(
    mock_dependencies, tmp_path, monkeypatch
):
    """Test that the decorator preserves function arguments and returns tuple."""
    monkeypatch.chdir(tmp_path)

    @session()
    async def test_function(arg1, arg2, kwarg1=None):
        return f"{arg1}-{arg2}-{kwarg1}"

    result, session_obj = await test_function("a", "b", kwarg1="c")
    assert result == "a-b-c"
    assert isinstance(session_obj, Session)


@pytest.mark.asyncio
async def test_session_decorator_context_manager_behavior(
    mock_dependencies, tmp_path, monkeypatch
):
    """Test that the decorator properly manages session lifecycle."""
    monkeypatch.chdir(tmp_path)

    session_created = False
    session_closed = False

    original_init = Session.__init__
    original_exit = Session.__exit__

    def mock_init(self, *args, **kwargs):
        nonlocal session_created
        session_created = True
        return original_init(self, *args, **kwargs)

    def mock_exit(self, *args, **kwargs):
        nonlocal session_closed
        session_closed = True
        return original_exit(self, *args, **kwargs)

    with (
        patch.object(Session, "__init__", mock_init),
        patch.object(Session, "__exit__", mock_exit),
    ):

        @session()
        async def test_function():
            return "done"

        result, session_obj = await test_function()
        assert result == "done"
        assert isinstance(session_obj, Session)

    assert session_created
    assert session_closed


def test_session_decorator_raises_error_on_sync_function():
    """Test that the session decorator raises TypeError when applied to sync function."""
    with pytest.raises(
        TypeError, match="@session decorator can only be applied to async functions"
    ):

        @session()
        def sync_function():
            return "this should fail"


def test_session_decorator_error_message_contains_function_name():
    """Test that the error message includes the function name."""
    with pytest.raises(TypeError, match="Function 'my_sync_func' is not async"):

        @session()
        def my_sync_func():
            return "this should fail"


def test_rt_session_decorator_raises_error_on_sync_function():
    """Test that rt.session also raises TypeError when applied to sync function."""
    with pytest.raises(
        TypeError, match="@session decorator can only be applied to async functions"
    ):

        @session()
        def sync_function():
            return "this should fail"


@pytest.mark.asyncio
async def test_session_decorator_returns_session_object(
    mock_dependencies, tmp_path, monkeypatch
):
    """Test that decorator returns both result and session object with access to session info."""
    monkeypatch.chdir(tmp_path)

    @session(name="test-session-123")
    async def test_function():
        return "test_result"

    result, session_obj = await test_function()

    # Verify we get both the result and session
    assert result == "test_result"
    assert isinstance(session_obj, Session)
    assert session_obj.name == "test-session-123"

    # Verify we can access session properties
    assert hasattr(session_obj, "info")
    assert hasattr(session_obj, "payload")


@pytest.mark.asyncio
async def test_session_decorator_handles_tuple_returns(
    mock_dependencies, tmp_path, monkeypatch
):
    """Test that decorator properly handles functions that return tuples."""
    monkeypatch.chdir(tmp_path)

    @session()
    async def function_returning_tuple():
        return "hello", 42, True

    result, session_obj = await function_returning_tuple()

    # The result should be the tuple returned by the function
    assert result == ("hello", 42, True)
    assert isinstance(session_obj, Session)

    # The tuple structure is preserved
    val1, val2, val3 = result
    assert val1 == "hello"
    assert val2 == 42
    assert val3 is True


# ================ END Session: Decorator Tests ===============


# ================= START Session: Public Surface ============
@pytest.mark.parametrize("name", ["Session", "session"])
def test_session_names_are_not_advertised_but_stay_reachable(name):
    """Out of __all__ so pdoc does not advertise them; still importable so existing code works."""
    assert name not in rt.__all__
    assert hasattr(rt, name)
    assert name in dir(rt)


# ================ END Session: Public Surface ===============


# ================ START Session: Deprecation Warnings ===============
def _flow_name_warnings(recwarn):
    """Check if flow name deprecation warning is present in recwarn."""
    return [
        w
        for w in recwarn.list
        if issubclass(w.category, DeprecationWarning)
        and "tied to a flow" in str(w.message)
    ]


@rt.function_node
def _echo(user_input: str) -> str:
    """Echo the input back.

    Args:
        user_input (str): The text to echo.
    """
    return f"echo: {user_input}"


def _streamer(mock_llm):
    return rt.agent_node(name="Streamer", system_message="stream", llm=mock_llm())


@pytest.mark.asyncio
async def test_top_level_call_doesnt_raise_deprecation_warning(recwarn):
    """Using `rt.call()` at top level does not raise DeprecationWarning."""

    await rt.call(_echo, "hi")

    assert not _flow_name_warnings(recwarn)


@pytest.mark.asyncio
async def test_astream_call_doesnt_raise_deprecation_warning(recwarn, mock_llm):
    """Using `rt.astream()` at top level does not raise DeprecationWarning."""

    await rt.astream(_streamer(mock_llm), "hi")

    assert not _flow_name_warnings(recwarn)


@pytest.mark.asyncio
async def test_call_within_session_raises_deprecation_warning(recwarn):
    """A user-written `Session()` without a flow raises the flow-name warning."""

    with Session():
        await rt.call(_echo, "hi")

    assert _flow_name_warnings(recwarn)


@pytest.mark.asyncio
async def test_call_within_session_decorator_raises_deprecation_warning(recwarn):
    """A `@session`-decorated function raises the flow-name warning."""

    @session()
    async def inner_function():
        await rt.call(_echo, "hi")

    await inner_function()
    assert _flow_name_warnings(recwarn)


def test_session_flow_name_warning_points_at_caller(recwarn):
    """A direct `Session()` attributes the flow-name warning to the caller's line."""
    with Session():
        pass

    (warning,) = _flow_name_warnings(recwarn)
    assert Path(warning.filename).resolve() == Path(__file__).resolve()


@pytest.mark.asyncio
async def test_session_decorator_flow_name_warning_points_at_caller(recwarn):
    """A `@session`-decorated call attributes the flow-name warning to the caller's line."""

    @session
    async def decorated():
        return None

    await decorated()

    (warning,) = _flow_name_warnings(recwarn)
    assert Path(warning.filename).resolve() == Path(__file__).resolve()


# ================ END Session: Deprecation Warnings ===============
