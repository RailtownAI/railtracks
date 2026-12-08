"""Unit tests for `couple` -- post-hoc middleware attachment."""

import sqlite3
import threading

import pytest
import railtracks as rt
from railtracks.exceptions import NodeCreationError
from railtracks.interaction import couple
from railtracks.llm import ToolCall
from railtracks.middleware import wrap_node
from railtracks.prebuilt.middleware.lock import Lock
from railtracks.prebuilt.middleware.max_calls import MaxCalls


def _make_node():
    @rt.function_node
    def add(a: int, b: int) -> int:
        return a + b

    return add


def _make_agent(mock_llm, response="hi"):
    return rt.agent_node(
        "TestAgent",
        llm=mock_llm(custom_response=response),
        system_message="you are a helpful assistant",
    )


def _tracer(label, log):
    @wrap_node
    async def m(call, *args, **kwargs):
        log.append(f"{label}-in")
        result = await call(*args, **kwargs)
        log.append(f"{label}-out")
        return result

    return m


def _model_tracer(label, log):
    @rt.wrap_llm
    async def m(call, *args, **kwargs):
        log.append(f"{label}-in")
        result = await call(*args, **kwargs)
        log.append(f"{label}-out")
        return result

    return m


async def _run(node, *args):
    flow = rt.Flow("Test Flow", node)
    return await flow.ainvoke(*args)


async def _run_agent(node_cls, user_input="hello"):
    return await rt.Flow("test_couple_agent", node_cls).ainvoke(user_input=user_input)


# =============================== middleware ===============================


def test_couple_on_node_type_returns_new_subclass():
    fn = _make_node()
    original_cls = fn.node_type
    mw = _tracer("m", [])

    new_cls = couple(original_cls, middleware=[mw])

    assert new_cls is not original_cls
    assert issubclass(new_cls, original_cls)
    assert original_cls._user_middleware == []
    assert new_cls._user_middleware == [mw]


def test_couple_on_rt_function_does_not_mutate_node_type_in_place():
    fn = _make_node()
    original_node_type = fn.node_type
    mw = _tracer("m", [])

    result = couple(fn, middleware=[mw])

    assert result is not fn
    assert result.node_type is not original_node_type
    assert result.node_type._user_middleware == [mw]

    # the original is untouched: same node_type object, no middleware attached
    assert fn.node_type is original_node_type
    assert fn.node_type._user_middleware == []


def test_couple_on_rt_function_shares_underlying_callable():
    """`couple()` never deep-copies the underlying function -- a real function
    object can't be independently copied (CPython treats it as atomic), so the new
    wrapper shares the exact same `.func` as the original instead."""
    fn = _make_node()
    result = couple(fn, middleware=[_tracer("m", [])])

    assert result.func is fn.func


def test_couple_on_rt_function_preserves_name():
    fn = _make_node()
    result = couple(fn, middleware=[_tracer("m", [])])

    assert result.__name__ == fn.__name__


async def test_couple_runs_middleware_around_the_call():
    log = []
    fn = _make_node()
    result = couple(fn, middleware=[_tracer("outer", log)])

    value = await _run(result, 2, 3)

    assert value == 5
    assert log == ["outer-in", "outer-out"]

    # the original was never touched, so running it directly must not see the
    # newly attached middleware
    log.clear()
    await _run(fn, 2, 3)
    assert log == []


async def test_couple_twice_from_same_original_produces_independent_siblings():
    """Two `couple()` calls against the same original RTFunction each branch from
    that original's pristine state -- the second call does not see the first
    call's middleware, and the original itself never accumulates anything."""
    log = []
    fn = _make_node()
    first = couple(fn, middleware=[_tracer("first", log)])
    second = couple(fn, middleware=[_tracer("second", log)])

    await _run(first, 1, 1)
    assert log == ["first-in", "first-out"]

    log.clear()
    await _run(second, 1, 1)
    assert log == ["second-in", "second-out"]

    log.clear()
    await _run(fn, 1, 1)
    assert log == []


async def test_couple_chained_composes_second_outer_first_inner():
    """To compose middleware across multiple `couple()` calls, chain off the
    previous result rather than calling `couple()` repeatedly against the same
    original -- each call wraps a fresh layer around whatever it's given."""
    log = []
    fn = _make_node()
    once = couple(fn, middleware=[_tracer("first", log)])
    twice = couple(once, middleware=[_tracer("second", log)])

    await _run(twice, 1, 1)

    # second-coupled is outer (it wraps the result of the first couple() call),
    # first-coupled is inner
    assert log == ["second-in", "first-in", "first-out", "second-out"]


async def test_couple_with_multiple_middleware_in_one_call_preserves_list_order():
    log = []
    fn = _make_node()
    result = couple(fn, middleware=[_tracer("first", log), _tracer("second", log)])

    await _run(result, 1, 1)

    assert log == ["first-in", "second-in", "second-out", "first-out"]


def test_couple_on_class_with_no_prior_middleware():
    fn = _make_node()
    base_cls = fn.node_type
    mw = _tracer("only", [])

    new_cls = couple(base_cls, middleware=[mw])

    assert new_cls._user_middleware == [mw]


async def test_couple_branching_from_same_base_does_not_cross_contaminate():
    """Two independent `couple()` calls against the same base class must not leak
    each other's middleware -- extend_middleware deep-copies the existing
    `_user_middleware` list on every call rather than mutating it in place."""
    fn = _make_node()
    prefix_log = []
    base_with_prefix = couple(fn.node_type, middleware=[_tracer("prefix", prefix_log)])

    log_x, log_y = [], []
    branch_x = base_with_prefix.extend_middleware(_tracer("x", log_x))
    branch_y = base_with_prefix.extend_middleware(_tracer("y", log_y))

    await _run(branch_x, 1, 2)
    assert prefix_log == ["prefix-in", "prefix-out"]
    assert log_x == ["x-in", "x-out"]
    assert log_y == []  # branch_y's middleware never ran

    await _run(branch_y, 3, 4)
    assert log_y == ["y-in", "y-out"]
    assert log_x == ["x-in", "x-out"]  # unchanged by branch_y's run


def test_couple_does_not_affect_a_sibling_built_separately():
    fn_a = _make_node()
    fn_b = _make_node()

    couple(fn_a, middleware=[_tracer("a", [])])

    assert fn_b.node_type._user_middleware == []


# ============================= model_middleware =============================


def test_couple_model_middleware_creates_new_subclass_without_mutating_original(
    mock_llm,
):
    agent_cls = _make_agent(mock_llm)
    mw = _model_tracer("m", [])

    new_cls = couple(agent_cls, model_middleware=[mw])

    assert new_cls is not agent_cls
    assert issubclass(new_cls, agent_cls)
    assert agent_cls._user_model_middleware == []
    assert new_cls._user_model_middleware == [mw]


async def test_couple_model_middleware_wraps_the_raw_model_call(mock_llm):
    log = []
    agent_cls = _make_agent(mock_llm)

    new_cls = couple(agent_cls, model_middleware=[_model_tracer("m", log)])

    result = await _run_agent(new_cls)

    assert result.content == "hi"
    assert log == ["m-in", "m-out"]

    # original class is untouched, so calling it directly must not see the
    # newly attached model_middleware
    log.clear()
    await _run_agent(agent_cls)
    assert log == []


async def test_couple_model_middleware_branching_does_not_cross_contaminate(mock_llm):
    prefix_log = []
    agent_cls = _make_agent(mock_llm)
    base_with_prefix = couple(
        agent_cls, model_middleware=[_model_tracer("prefix", prefix_log)]
    )

    log_x, log_y = [], []
    branch_x = base_with_prefix.extend_model_middleware(_model_tracer("x", log_x))
    branch_y = base_with_prefix.extend_model_middleware(_model_tracer("y", log_y))

    # no leaky pointers: the two branches' lists are distinct objects, and
    # neither is the same list object as their shared base's
    assert branch_x._user_model_middleware is not branch_y._user_model_middleware
    assert (
        branch_x._user_model_middleware is not base_with_prefix._user_model_middleware
    )

    await _run_agent(branch_x)
    assert prefix_log == ["prefix-in", "prefix-out"]
    assert log_x == ["x-in", "x-out"]
    assert log_y == []  # branch_y's middleware never ran

    prefix_log.clear()
    await _run_agent(branch_y)
    assert prefix_log == ["prefix-in", "prefix-out"]
    assert log_y == ["y-in", "y-out"]
    assert log_x == ["x-in", "x-out"]  # unchanged by branch_y's run

    # mutating a branch's own list in place must not leak into its sibling or
    # the base it was extended from
    assert len(branch_x._user_model_middleware) == 2  # prefix + x
    branch_x._user_model_middleware.append(_model_tracer("leaky", []))
    assert len(branch_x._user_model_middleware) == 3
    assert len(branch_y._user_model_middleware) == 2  # prefix + y, untouched
    assert len(base_with_prefix._user_model_middleware) == 1  # prefix only, untouched


def test_couple_model_middleware_does_not_affect_a_sibling_built_separately(mock_llm):
    agent_a = _make_agent(mock_llm)
    agent_b = _make_agent(mock_llm)

    couple(agent_a, model_middleware=[_model_tracer("a", [])])

    assert agent_b._user_model_middleware == []


async def test_couple_middleware_and_model_middleware_together(mock_llm):
    """You can attach node-level middleware and model-level middleware in the
    same couple() call; each wraps its own boundary and both fire."""
    node_log, model_log = [], []
    agent_cls = _make_agent(mock_llm)

    new_cls = couple(
        agent_cls,
        middleware=[_tracer("node", node_log)],
        model_middleware=[_model_tracer("model", model_log)],
    )

    result = await _run_agent(new_cls)

    assert result.content == "hi"
    assert node_log == ["node-in", "node-out"]
    assert model_log == ["model-in", "model-out"]


def test_couple_model_middleware_alone_leaves_node_middleware_untouched(mock_llm):
    agent_cls = _make_agent(mock_llm)

    new_cls = couple(agent_cls, model_middleware=[_model_tracer("m", [])])

    assert new_cls._user_middleware == agent_cls._user_middleware == []


def test_couple_middleware_alone_leaves_model_middleware_untouched(mock_llm):
    agent_cls = _make_agent(mock_llm)

    new_cls = couple(agent_cls, middleware=[_tracer("m", [])])

    assert new_cls._user_model_middleware == agent_cls._user_model_middleware == []


async def test_couple_model_middleware_chained_composes_second_outer_first_inner(
    mock_llm,
):
    log = []
    agent_cls = _make_agent(mock_llm)

    once = couple(agent_cls, model_middleware=[_model_tracer("first", log)])
    twice = couple(once, model_middleware=[_model_tracer("second", log)])

    await _run_agent(twice)

    # second-coupled is outer (it wraps the result of the first couple() call),
    # first-coupled is inner
    assert log == ["second-in", "first-in", "first-out", "second-out"]


def test_couple_model_middleware_on_rt_function_is_a_documented_no_op():
    fn = _make_node()
    with pytest.raises(ValueError):
        couple(fn, model_middleware=[_model_tracer("m", [])])


# ============================ shared instances ============================


def test_couple_keeps_existing_middleware_instances(mock_llm):
    node_mw = _tracer("node", [])
    model_mw = _model_tracer("model", [])
    agent_cls = rt.agent_node(
        "TestAgent",
        llm=mock_llm(),
        middleware=[node_mw],
        model_middleware=[model_mw],
    )

    new_cls = couple(
        agent_cls,
        middleware=[_tracer("outer", [])],
        model_middleware=[_model_tracer("outer", [])],
    )

    assert new_cls._user_middleware[1] is node_mw
    assert new_cls._user_model_middleware[1] is model_mw
    # the lists are new, so the original never sees the coupled additions
    assert agent_cls._user_middleware == [node_mw]
    assert agent_cls._user_model_middleware == [model_mw]


def test_couple_on_rt_function_keeps_existing_middleware_instances():
    lock = Lock()

    @rt.function_node(middleware=[lock])
    def add(a: int, b: int) -> int:
        return a + b

    result = couple(add, middleware=[_tracer("outer", [])])

    assert result.node_type._user_middleware[1] is lock


@pytest.mark.parametrize(
    "make_resource",
    [threading.Lock, lambda: sqlite3.connect(":memory:")],
    ids=["threading.Lock", "sqlite3.Connection"],
)
def test_couple_accepts_middleware_holding_a_non_copyable_resource(
    mock_llm, make_resource
):
    resource = make_resource()
    node_mw = _tracer("node", [])
    model_mw = _model_tracer("model", [])
    node_mw.resource = resource
    model_mw.resource = resource
    agent_cls = rt.agent_node(
        "TestAgent",
        llm=mock_llm(),
        middleware=[node_mw],
        model_middleware=[model_mw],
    )

    new_cls = couple(
        agent_cls,
        middleware=[_tracer("outer", [])],
        model_middleware=[_model_tracer("outer", [])],
    )

    assert new_cls._user_middleware[1].resource is resource
    assert new_cls._user_model_middleware[1].resource is resource

    if isinstance(resource, sqlite3.Connection):
        resource.close()


def test_coupled_agent_spends_the_original_max_calls_budget(mock_llm):
    budget = MaxCalls(2, custom_message="shared cap hit")
    agent = rt.agent_node(
        "Agent", llm=mock_llm(custom_response="hello"), middleware=[budget]
    )
    coupled = couple(agent, middleware=[_tracer("outer", [])])

    @rt.function_node
    async def driver() -> list[str]:
        out = []
        for node in (agent, coupled, agent):
            try:
                out.append((await rt.call(node, user_input="hi")).content)
            except Exception as e:
                out.append(type(e).__name__)
        return out

    flow = rt.Flow("coupled-budget", entry_point=driver)
    assert flow.invoke() == ["hello", "hello", "MaxCallsExceededError"]
    assert budget.call_count == 2


# ================================== name ==================================


def _make_lawyer(mock_llm, **kwargs):
    return rt.agent_node(
        "Lawyer",
        llm=mock_llm(custom_response="the terms are fine"),
        system_message="You read terms of service.",
        **kwargs,
    )


def test_couple_without_name_keeps_the_original_name(mock_llm):
    agent_cls = _make_lawyer(mock_llm)

    new_cls = couple(agent_cls, model_middleware=[_model_tracer("m", [])])

    assert new_cls.name() == "Lawyer"
    assert new_cls.tool_info().name == "Lawyer"


def test_couple_name_renames_the_returned_node_only(mock_llm):
    agent_cls = _make_lawyer(mock_llm)
    mw = _model_tracer("m", [])

    new_cls = couple(agent_cls, model_middleware=[mw], name="TLDR Lawyer")

    assert issubclass(new_cls, agent_cls)
    assert new_cls.name() == "TLDR Lawyer"
    assert new_cls._user_model_middleware == [mw]
    assert agent_cls.name() == "Lawyer"


def test_couple_name_alone_returns_a_renamed_copy(mock_llm):
    agent_cls = _make_lawyer(mock_llm)

    new_cls = couple(agent_cls, name="Other Lawyer")

    assert new_cls is not agent_cls
    assert new_cls.name() == "Other Lawyer"
    assert new_cls._user_middleware == agent_cls._user_middleware
    assert new_cls._user_model_middleware == agent_cls._user_model_middleware


def test_couple_name_flows_into_the_agent_tool(mock_llm):
    agent_cls = _make_lawyer(mock_llm)

    tool = couple(agent_cls, name="TLDR Lawyer").tool_info()

    assert tool.name == "TLDR_Lawyer"
    assert '"TLDR Lawyer"' in tool.detail
    assert tool.detail.endswith("You read terms of service.")
    assert agent_cls.tool_info().name == "Lawyer"
    assert '"Lawyer"' in agent_cls.tool_info().detail


def test_couple_name_keeps_a_manifest_description(mock_llm):
    manifest = rt.ToolManifest(description="Reads terms of service.")
    agent_cls = _make_lawyer(mock_llm, manifest=manifest)

    tool = couple(agent_cls, name="TLDR Lawyer").tool_info()

    assert tool.name == "TLDR_Lawyer"
    assert tool.detail == "Reads terms of service."
    assert [p.name for p in tool.parameters or []] == ["request"]


def test_couple_name_on_an_agent_without_a_description_fails_under_the_new_name(
    mock_llm,
):
    agent_cls = rt.agent_node("Loner", llm=mock_llm())

    with pytest.raises(NodeCreationError, match="Renamed Loner"):
        couple(agent_cls, name="Renamed Loner").tool_info()


def test_couple_name_survives_further_coupling(mock_llm):
    renamed = couple(_make_lawyer(mock_llm), name="TLDR Lawyer")

    coupled = couple(renamed, middleware=[_tracer("m", [])])

    assert coupled.name() == "TLDR Lawyer"
    assert coupled.tool_info().name == "TLDR_Lawyer"


def test_couple_name_on_a_renamed_node_uses_the_latest_name(mock_llm):
    renamed = couple(_make_lawyer(mock_llm), name="TLDR Lawyer")

    again = couple(renamed, name="Short Lawyer")

    assert again.name() == "Short Lawyer"
    assert again.tool_info().name == "Short_Lawyer"
    assert '"Short Lawyer"' in again.tool_info().detail
    assert renamed.name() == "TLDR Lawyer"


def test_couple_name_on_rt_function_renames_its_node_type():
    fn = _make_node()
    original_tool = fn.node_type.tool_info()

    result = couple(fn, middleware=[_tracer("m", [])], name="Adder")

    assert result.node_type.name() == "Adder"
    tool = result.node_type.tool_info()
    assert tool.name == "Adder"
    assert tool.detail == original_tool.detail
    assert tool.parameters == original_tool.parameters
    # the python-level function keeps its own name, and the original is untouched
    assert result.__name__ == fn.__name__
    assert fn.node_type.name() == "add"
    assert fn.node_type.tool_info().name == "add"


async def test_couple_name_alone_on_rt_function_still_runs():
    fn = _make_node()

    result = couple(fn, name="Adder")

    assert result is not fn
    assert result.node_type.name() == "Adder"
    assert await _run(result, 2, 3) == 5


@pytest.mark.parametrize("name", ["", "   "])
def test_couple_rejects_a_blank_name(mock_llm, name):
    with pytest.raises(ValueError, match="non-blank name"):
        couple(_make_lawyer(mock_llm), name=name)
    with pytest.raises(ValueError, match="non-blank name"):
        couple(_make_node(), name=name)


async def test_both_variants_can_be_tools_of_one_parent(mock_llm):
    """With distinct names, an agent and its coupled variant pass the duplicate
    tool-name check, the parent's tool call reaches the variant it names, and the
    run records each under its own name."""
    log = []
    lawyer = _make_lawyer(mock_llm)
    tldr_lawyer = couple(
        lawyer, model_middleware=[_model_tracer("tldr", log)], name="TLDR Lawyer"
    )
    parent = rt.agent_node(
        "Parent",
        llm=mock_llm(
            requested_tool_calls=[
                ToolCall(
                    name="TLDR_Lawyer",
                    identifier="call_1",
                    arguments={"request": "summarise the terms"},
                )
            ]
        ),
        tool_nodes=[lawyer, tldr_lawyer],
    )

    conn = rt.Flow("two-lawyers", parent).connect()
    await conn.ainvoke(user_input="are the terms ok?")

    assert log == ["tldr-in", "tldr-out"]
    assert [h.node_name for h in conn.message_histories()] == [
        "Parent",
        "TLDR Lawyer",
    ]


def test_unnamed_variant_as_a_sibling_tool_gets_a_helpful_error(mock_llm):
    """Without name=, an agent and its coupled variant collide on their tool name. The
    error tells them apart by middleware and points to couple(name=)."""
    lawyer = _make_lawyer(mock_llm)
    tldr_lawyer = couple(
        lawyer, model_middleware=[rt.wrap_llm(_passthrough, name="tldr")]
    )

    with pytest.raises(NodeCreationError) as exc_info:
        rt.agent_node("Parent", llm=mock_llm(), tool_nodes=[lawyer, tldr_lawyer])

    assert exc_info.value.notes is not None
    message = str(exc_info.value)
    assert "LawyerNode (model_middleware=[tldr])" in message
    assert any("rt.couple" in note for note in exc_info.value.notes)


async def _passthrough(call, *args, **kwargs):
    return await call(*args, **kwargs)
