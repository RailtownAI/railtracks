from typing import List, Tuple

import pytest
from pydantic import BaseModel
from railtracks.llm.tools.tool import Tool


def _schema(annotation) -> dict:
    def fn(value) -> None:
        """Do a thing.

        Args:
            value: The value.
        """

    fn.__annotations__ = {"value": annotation, "return": None}
    tool = Tool.from_function(fn)
    (param,) = tool.parameters
    # the parameter must keep the name the function accepts
    assert param.name == "value"
    return param.to_json_schema()


STR_OR_INT = {"anyOf": [{"type": "string"}, {"type": "integer"}]}


def test_mixed_tuple_constrains_each_position():
    assert _schema(Tuple[str, int]) == {
        "type": "array",
        "description": "The value.",
        "prefixItems": [{"type": "string"}, {"type": "integer"}],
        "items": STR_OR_INT,
        "minItems": 2,
        "maxItems": 2,
    }


def test_mixed_tuple_with_repeated_type_dedupes_items():
    schema = _schema(Tuple[str, int, str])
    assert schema["prefixItems"] == [
        {"type": "string"},
        {"type": "integer"},
        {"type": "string"},
    ]
    assert schema["items"] == STR_OR_INT
    assert schema["minItems"] == schema["maxItems"] == 3


@pytest.mark.parametrize("annotation", [Tuple[float, float], tuple[float, float]])
def test_fixed_homogeneous_tuple_pins_length_without_prefix_items(annotation):
    assert _schema(annotation) == {
        "type": "array",
        "description": "The value.",
        "items": {"type": "number"},
        "minItems": 2,
        "maxItems": 2,
    }


def test_nested_tuple_recurses():
    schema = _schema(Tuple[Tuple[str, int], bool])
    inner = {
        "type": "array",
        "prefixItems": [{"type": "string"}, {"type": "integer"}],
        "items": STR_OR_INT,
        "minItems": 2,
        "maxItems": 2,
    }
    assert schema["prefixItems"] == [inner, {"type": "boolean"}]
    assert schema["items"] == {"anyOf": [inner, {"type": "boolean"}]}
    assert schema["minItems"] == schema["maxItems"] == 2


def test_tuple_containing_list():
    schema = _schema(Tuple[List[int], str])
    assert schema["prefixItems"][0] == {
        "type": "array",
        "items": {"type": "integer"},
    }


@pytest.mark.parametrize("annotation", [Tuple[int, ...], tuple[int, ...]])
def test_variadic_tuple_matches_list(annotation):
    schema = _schema(annotation)
    assert schema == _schema(List[int])
    assert schema["items"] == {"type": "integer", "description": "The value."}
    assert not {"prefixItems", "minItems", "maxItems"} & schema.keys()


class Point(BaseModel):
    x: int


def test_tuple_containing_pydantic_model_keeps_its_properties():
    schema = _schema(Tuple[Point, str])
    assert schema["prefixItems"][0]["type"] == "object"
    assert "x" in schema["prefixItems"][0]["properties"]
    assert schema["prefixItems"][1] == {"type": "string"}


@pytest.mark.parametrize("annotation", [tuple, Tuple, Tuple[()]])
def test_bare_tuple_matches_bare_list(annotation):
    assert _schema(annotation) == _schema(list)


def test_mixed_tuple_schema_rejects_wrong_positions():
    jsonschema = pytest.importorskip("jsonschema")
    schema = _schema(Tuple[str, int])
    validator = jsonschema.Draft202012Validator(schema)
    jsonschema.Draft202012Validator.check_schema(schema)

    assert validator.is_valid(["a", 1])
    assert not validator.is_valid(["a", "b"])
    assert not validator.is_valid([1, "a"])
    assert not validator.is_valid(["a"])
    assert not validator.is_valid(["a", 1, 2])


@pytest.mark.parametrize(
    "annotation",
    [
        Tuple[Tuple[str, int], ...],
        tuple[tuple[str, int], ...],
        List[Tuple[str, int]],
    ],
)
def test_variable_length_sequence_of_pairs_keeps_pair_schema(annotation):
    jsonschema = pytest.importorskip("jsonschema")
    schema = _schema(annotation)
    assert schema["items"]["prefixItems"] == [{"type": "string"}, {"type": "integer"}]
    assert not {"prefixItems", "minItems", "maxItems"} & schema.keys()

    validator = jsonschema.Draft202012Validator(schema)
    assert validator.is_valid([])
    assert validator.is_valid([["A", 1], ["B", 2]])
    assert not validator.is_valid([["A", 1], [2, "B"]])
    assert not validator.is_valid([["A", 1, 2]])


@pytest.mark.parametrize("annotation", [List[list], Tuple[list, ...], List[tuple]])
def test_untyped_inner_sequence_stays_a_plain_array(annotation):
    assert _schema(annotation)["items"] == {
        "type": "array",
        "description": "The value.",
    }


def test_fixed_tuple_with_untyped_list_member():
    assert _schema(Tuple[list, int])["prefixItems"] == [
        {"type": "array"},
        {"type": "integer"},
    ]
