import pytest
from pydantic import ValidationError
from railtracks.evaluations.evaluators.metrics import (
    Categorical,
    Category,
    LLMMetric,
    Metric,
    Numerical,
    ToolMetric,
)

# ── Metric ─────────────────────────────────────────────────────────────────────


def test_metric_identifier_is_deterministic():
    m1 = Metric(name="foo")
    m2 = Metric(name="foo")
    assert m1.identifier == m2.identifier


def test_metric_identifier_differs_by_name():
    m1 = Metric(name="foo")
    m2 = Metric(name="bar")
    assert m1.identifier != m2.identifier


def test_metric_hash_and_eq():
    m1 = Metric(name="foo")
    m2 = Metric(name="foo")
    assert m1 == m2
    assert hash(m1) == hash(m2)
    assert m1 != Metric(name="bar")


def test_metric_eq_non_metric_returns_false():
    m = Metric(name="foo")
    assert m != 42
    assert m != "foo"
    assert m != None  # noqa: E711


def test_metric_str_excludes_identifier():
    m = Metric(name="foo", description="desc")
    s = str(m)
    assert "identifier" not in s
    assert "foo" in s


def test_metric_explicit_identifier_preserved():
    m = Metric(name="foo", identifier="custom-id")
    assert m.identifier == "custom-id"


def test_metric_fields_have_descriptions():
    fields = Metric.model_fields
    assert fields["name"].description == "Name of the metric."
    assert fields["metric_type"].description == "Type of the metric."
    assert (
        fields["identifier"].description
        == "Unique identifier generated from metric configuration."
    )
    assert fields["description"].description == (
        "Optional human-readable description of the metric."
    )


# ── Numerical ─────────────────────────────────────────────────────────────────


def test_numerical_valid_min_max():
    n = Numerical(name="score", min_value=0, max_value=100)
    assert n.min_value == 0
    assert n.max_value == 100


def test_numerical_min_greater_than_max_raises():
    with pytest.raises(Exception):
        Numerical(name="score", min_value=10, max_value=5)


def test_numerical_equal_min_max_raises():
    with pytest.raises(Exception):
        Numerical(name="score", min_value=5, max_value=5)


def test_numerical_no_bounds():
    n = Numerical(name="score")
    assert n.min_value is None
    assert n.max_value is None


def test_numerical_shots():
    n = Numerical(
        name="score",
        min_value=0,
        max_value=10,
        shots=[(0, "bad"), (5, "ok"), (10, "great")],
    )
    assert n.shots == [(0, "bad"), (5, "ok"), (10, "great")]


def test_numerical_identifier_includes_shots():
    n1 = Numerical(name="score", min_value=0, max_value=10, shots=[(0, "bad")])
    n2 = Numerical(name="score", min_value=0, max_value=10, shots=[(0, "terrible")])
    assert n1.identifier != n2.identifier


def test_numerical_shot_below_min_raises():
    with pytest.raises(Exception):
        Numerical(name="score", min_value=0, max_value=10, shots=[(-1, "bad")])


def test_numerical_shot_above_max_raises():
    with pytest.raises(Exception):
        Numerical(name="score", min_value=0, max_value=10, shots=[(11, "great")])


# ── Categorical ───────────────────────────────────────────────────────────────


def test_categorical_stores_categories():
    c = Categorical(name="quality", categories=["good", "bad", "ugly"])
    assert c.categories == ["good", "bad", "ugly"]


def test_categorical_shots_round_trip():
    shots = [("good", "Confirms the booking"), ("good", "Provides a receipt")]
    metric = Categorical(
        name="quality",
        categories=[Category(name="good", status="pass"), "bad"],
        shots=shots,
    )
    assert metric.shots == shots
    assert metric.pass_categories == ["good"]
    restored = Categorical.model_validate_json(metric.model_dump_json())
    assert restored.shots == shots
    assert restored.identifier == metric.identifier


def test_categorical_shot_unknown_label_raises():
    with pytest.raises(ValidationError, match="unknown"):
        Categorical(
            name="quality", categories=["good", "bad"], shots=[("unknown", "No answer")]
        )


def test_categorical_identifier_includes_shots():
    first = Categorical(name="quality", categories=["good"], shots=[("good", "Clear")])
    second = Categorical(
        name="quality", categories=["good"], shots=[("good", "Accurate")]
    )
    assert first.identifier != second.identifier


def test_categorical_identifier_includes_categories():
    c1 = Categorical(name="q", categories=["a", "b"])
    c2 = Categorical(name="q", categories=["a", "c"])
    assert c1.identifier != c2.identifier


def test_categorical_accepts_category_objects():
    c = Categorical(
        name="quality",
        categories=[
            Category(name="good", status="pass"),
            Category(name="bad", status="fail"),
        ],
    )
    assert c.categories == [
        Category(name="good", status="pass"),
        Category(name="bad", status="fail"),
    ]
    assert c.categories[0].status == "pass"
    assert c.categories[1].status == "fail"


def test_categorical_accepts_mixed_strings_and_categories():
    c = Categorical(
        name="quality",
        categories=["good", Category(name="bad", status="fail")],
    )
    assert c.categories == ["good", "bad"]
    assert c.categories[0].status is None
    assert c.categories[1].status == "fail"


def test_categorical_string_and_category_inputs_produce_equivalent_categories():
    from_strings = Categorical(name="quality", categories=["good", "bad"])
    from_categories = Categorical(
        name="quality",
        categories=[Category(name="good"), Category(name="bad")],
    )
    assert from_strings.categories == from_categories.categories


def test_categorical_identifier_generation_does_not_crash_with_category_objects():
    """Regression test: constructing with raw Category objects used to fail during
    identifier hashing because Category isn't JSON-serializable by default."""
    c = Categorical(name="quality", categories=[Category(name="good", status="pass")])
    assert isinstance(c.identifier, str)
    assert len(c.identifier) == 64


def test_categorical_category_names_with_string_input():
    c = Categorical(name="quality", categories=["good", "bad", "ugly"])
    assert c.category_names == ["good", "bad", "ugly"]


def test_categorical_category_names_with_category_object_input():
    c = Categorical(
        name="quality",
        categories=[
            Category(name="good", status="pass"),
            Category(name="bad", status="fail"),
        ],
    )
    assert c.category_names == ["good", "bad"]


def test_categorical_serializes_categories_as_strings():
    c = Categorical(
        name="quality",
        categories=[
            Category(name="good", status="pass"),
            Category(name="bad", status="fail"),
        ],
    )
    dumped = c.model_dump(mode="json")
    assert dumped["categories"] == ["good", "bad"]


def test_categorical_status_category_lists():
    c = Categorical(
        name="quality",
        categories=[
            Category(name="great", status="pass"),
            Category(name="acceptable", status="pass"),
            Category(name="meh", status="partial"),
            Category(name="bad", status="fail"),
            Category(name="unrated"),
        ],
    )
    assert c.pass_categories == ["great", "acceptable"]
    assert c.fail_categories == ["bad"]
    assert c.partial_categories == ["meh"]


def test_categorical_status_lists_empty_when_no_statuses():
    c = Categorical(name="quality", categories=["good", "bad"])
    assert c.pass_categories == []
    assert c.fail_categories == []
    assert c.partial_categories == []


def test_categorical_status_lists_appear_in_serialization():
    c = Categorical(
        name="quality",
        categories=[
            Category(name="good", status="pass"),
            Category(name="bad", status="fail"),
        ],
    )
    dumped = c.model_dump(mode="json")
    assert dumped["pass_categories"] == ["good"]
    assert dumped["fail_categories"] == ["bad"]
    assert dumped["partial_categories"] == []


# ── Category ──────────────────────────────────────────────────────────────────


def test_category_equals_matching_string():
    assert Category(name="good") == "good"
    assert "good" == Category(name="good")


def test_category_not_equal_mismatched_string():
    assert Category(name="good") != "bad"


def test_category_equality_ignores_label():
    assert Category(name="good", status="pass") == Category(name="good", status="fail")


def test_category_hash_matches_name_hash():
    assert hash(Category(name="good")) == hash("good")


def test_category_usable_as_dict_key_via_string():
    counts = {Category(name="good"): 0}
    counts["good"] += 1
    assert counts[Category(name="good")] == 1


def test_category_str_returns_name():
    assert str(Category(name="good", status="pass")) == "good"


@pytest.mark.parametrize("status", ["pass", "fail", "partial", None])
def test_category_accepts_valid_status(status):
    Category(name="c", status=status)


@pytest.mark.parametrize("status", ["passed", "PASS", "success", "", "warn"])
def test_category_rejects_invalid_status(status):
    with pytest.raises(Exception):
        Category(name="c", status=status)


# ── LLMMetric / ToolMetric ────────────────────────────────────────────────────


def test_llm_metric_type():
    m = LLMMetric(name="Latency", min_value=0.0)
    assert m.metric_type == "LLMMetric"


def test_tool_metric_type():
    m = ToolMetric(name="Runtime", min_value=0.0)
    assert m.metric_type == "ToolMetric"


def test_llm_and_tool_same_config_differ_by_type():
    llm = LLMMetric(name="x", min_value=0.0)
    tool = ToolMetric(name="x", min_value=0.0)
    assert llm.identifier != tool.identifier
