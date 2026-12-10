from railtracks.llm.tools.parameters._base import Parameter, ParameterType
from railtracks.llm.tools.parameters.array_parameter import ArrayParameter


class DummyParameter(Parameter):
    param_type = ParameterType.STRING

    def to_json_schema(self):
        return {"type": "string"}


def test_array_parameter_basic():
    arr = ArrayParameter(
        "arr",
        items=DummyParameter("item"),
        description="desc",
        required=False,
        default=["a"],
        max_items=3,
    )
    schema = arr.to_json_schema()
    assert schema["type"] == "array"
    assert schema["items"]["type"] == "string"
    assert schema["description"] == "desc"
    assert schema["default"] == ["a"]
    assert schema["maxItems"] == 3


def test_array_parameter_repr():
    arr = ArrayParameter("arr", items=DummyParameter("item"))
    s = repr(arr)
    assert "ArrayParameter" in s
    assert "arr" in s


def test_array_parameter_prefix_items_and_min_items():
    arr = ArrayParameter(
        "pair",
        items=DummyParameter("item"),
        min_items=2,
        max_items=2,
        prefix_items=[DummyParameter("first"), DummyParameter("second")],
    )
    schema = arr.to_json_schema()
    assert schema["prefixItems"] == [{"type": "string"}, {"type": "string"}]
    assert schema["items"] == {"type": "string"}
    assert schema["minItems"] == 2
    assert schema["maxItems"] == 2


def test_array_parameter_omits_tuple_keywords_by_default():
    schema = ArrayParameter("arr", items=DummyParameter("item")).to_json_schema()
    assert "prefixItems" not in schema
    assert "minItems" not in schema
