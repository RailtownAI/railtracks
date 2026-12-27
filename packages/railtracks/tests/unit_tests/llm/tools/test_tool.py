"""
Tests for the Tool class.

This module contains tests for railtracks.llm.tools.tool.Tool.
"""

import json
import warnings
from decimal import Decimal
from enum import Enum
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from pydantic import BaseModel, create_model
from railtracks.llm.tools import Parameter, Tool
from railtracks.llm.tools.tool import ToolCreationError, to_tool_name


class UnsupportedParameterType:
    pass


def _takes_bytes(value: bytes):
    return value


def _takes_decimal(value: Decimal):
    return value


def _takes_custom_type(value: UnsupportedParameterType):
    return value


def _takes_list_of_bytes(values: list[bytes]):
    return values


def _takes_bytes_or_text(value: bytes | str):
    return value


class TestToolFromSchemaDict:
    def test_keeps_the_given_name(self):
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "city": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["city"],
        }

        tool = Tool(
            name="Weather_1_GetWeather", detail="Get the weather.", parameters=schema
        )

        assert tool.name == "Weather_1_GetWeather"
        assert {p.name for p in tool.parameters} == {"city", "date"}
        assert {p.name for p in tool.parameters if p.required} == {"city"}

    def test_schema_without_properties(self):
        tool = Tool(
            name="no_args",
            detail="Takes nothing.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {},
            },
        )

        assert tool.name == "no_args"
        assert tool.parameters == []

    def test_required_without_properties_raises(self):
        with pytest.raises(ToolCreationError, match="no 'properties' block"):
            Tool(
                name="broken",
                detail="Declares a required field it never describes.",
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                    "required": ["city"],
                },
            )

    def test_schema_missing_additional_properties_is_accepted(self):
        """additionalProperties has no downstream effect (schema_parser.py and
        _handle_set_of_parameters both default a missing key to False, and the
        latter never re-emits the top-level key anyway), so a schema that omits
        it must still build a Tool normally."""
        tool = Tool(
            name="incomplete",
            detail="Promises a property but never sets additionalProperties.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        )

        assert [p.name for p in tool.parameters] == ["city"]

    def test_schema_with_wrong_type_raises(self):
        with pytest.raises(ToolCreationError, match="'type' key set to 'object'"):
            Tool(
                name="wrong_type",
                detail="A schema whose outer type is not object.",
                parameters={"type": "array", "properties": {}},
            )


class TestToolParametersTypeGuard:
    def test_list_of_parameter_objects_is_accepted(self):
        tool = Tool(
            name="from_list",
            detail="Built with a list, like Tool.from_function produces.",
            parameters=[Parameter(name="city", param_type="string")],
        )

        assert [p.name for p in tool.parameters] == ["city"]

    def test_tuple_of_parameter_objects_is_accepted(self):
        tool = Tool(
            name="from_tuple",
            detail="A tuple of Parameter objects, not just set/list.",
            parameters=(Parameter(name="city", param_type="string"),),
        )

        assert [p.name for p in tool.parameters] == ["city"]

    def test_frozenset_of_parameter_objects_is_accepted(self):
        tool = Tool(
            name="from_frozenset",
            detail="A frozenset of Parameter objects, not just set/list.",
            parameters=frozenset({Parameter(name="city", param_type="string")}),
        )

        assert [p.name for p in tool.parameters] == ["city"]

    def test_generator_of_parameter_objects_is_not_exhausted(self):
        params = (Parameter(name=n, param_type="string") for n in ["city", "country"])
        tool = Tool(
            name="from_generator",
            detail="A single-pass iterable: validating it must not empty it.",
            parameters=params,
        )

        assert [p.name for p in tool.parameters] == ["city", "country"]

    def test_list_with_non_parameter_element_raises(self):
        with pytest.raises(ToolCreationError, match="iterable of Parameter objects"):
            Tool(
                name="bad_list",
                detail="A list that is not made of Parameter objects.",
                parameters=["city"],
            )

    def test_non_iterable_non_dict_raises(self):
        with pytest.raises(ToolCreationError, match="iterable of Parameter objects"):
            Tool(
                name="bad_type",
                detail="An int is neither a dict nor an iterable of Parameter objects.",
                parameters=1,
            )


class TestMultipleParameterSectionWarning:
    """The warning counts sections, not markers or substrings."""

    @staticmethod
    def _assert_no_section_warning(func):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            Tool.from_function(func)
        assert not [
            w for w in record if "Multiple parameter sections" in str(w.message)
        ]

    def test_two_args_sections_warn(self):
        def two_args(a: int, b: int) -> None:
            """Do a thing.

            Args:
                a: the a.

            Args:
                b: the b.
            """

        with pytest.warns(UserWarning, match="Multiple parameter sections"):
            Tool.from_function(two_args)

    def test_two_rest_params_do_not_warn(self):
        def two_rest(a: int, b: int) -> None:
            """Do a thing.

            :param a: the a.
            :param b: the b.
            """

        self._assert_no_section_warning(two_rest)

    def test_numpy_other_parameters_do_not_warn(self):
        def other_parameters(y: int) -> None:
            """Do a thing.

            Other Parameters
            ----------------
            y : int
                The y value.
            """

        self._assert_no_section_warning(other_parameters)

    def test_numpy_parameters_and_other_parameters_do_not_warn(self):
        def both_sections(a: int, b: int) -> None:
            """Do a thing.

            Parameters
            ----------
            a : int
                The first value.

            Other Parameters
            ----------------
            b : int
                The second value.
            """

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            tool = Tool.from_function(both_sections)
        assert not [
            w for w in record if "Multiple parameter sections" in str(w.message)
        ]
        assert {p.name: p.description for p in tool.parameters} == {
            "a": "The first value.",
            "b": "The second value.",
        }

    def test_google_prose_mentioning_parameters_do_not_warn(self):
        def prose(x: int) -> None:
            """Set the Parameters of the model.

            Args:
                x: the x.
            """

        self._assert_no_section_warning(prose)

    def test_google_and_rest_arg_fields_warn(self):
        def mixed(a: int, b: int) -> None:
            """Do a thing.

            Args:
                a: the a.

            :arg b: the b.
            """

        with pytest.warns(UserWarning, match="priority order: Google, NumPy, reST"):
            Tool.from_function(mixed)

    def test_keyword_role_does_not_warn(self):
        def role(x: int) -> None:
            """Do a thing.

            :keyword:`return` is not a parameter field.

            Args:
                x: the x.
            """

        self._assert_no_section_warning(role)

    def test_header_labelling_rest_fields_does_not_warn(self):
        def labelled(x: int) -> None:
            """Do a thing.

            Parameters:

            :param x: the x.
            """

        self._assert_no_section_warning(labelled)

    def test_prose_starting_with_parameters_does_not_warn(self):
        def prose(x: int) -> None:
            """Summary.

            Parameters: must be positive.

            Args:
                x: The x.
            """

        self._assert_no_section_warning(prose)
        tool = Tool.from_function(prose)
        assert {p.name: p.description for p in tool.parameters} == {"x": "The x."}


class TestRestFieldsInTools:
    """reST fields reach the tool schema, and unreadable ones are reported."""

    def test_variadic_and_complex_fields_get_descriptions(self):
        def variadic(mode: str, mapping: dict, *args: int, **kwargs: str) -> None:
            r"""Do a thing.

            :param Literal['a', 'b'] mode: The mode.
            :param dict(str, int) mapping: The mapping.
            :param \*args: Positional values.
            :param \*\*kwargs: Keyword values.
            """

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            tool = Tool.from_function(variadic)
        assert not [w for w in record if "Could not parse" in str(w.message)]
        assert {p.name: p.description for p in tool.parameters} == {
            "mode": "The mode.",
            "mapping": "The mapping.",
            "args": "Positional values.",
            "kwargs": "Keyword values.",
        }

    def test_unparsable_field_warns(self):
        def broken(x: int) -> None:
            """Do a thing.

            :param: x
            """

        with pytest.warns(UserWarning, match=r"Could not parse reST .*':param: x'"):
            tool = Tool.from_function(broken)
        assert tool.detail == "Do a thing."

    def test_explicit_params_skip_docstring_warnings(self):
        def broken(x: int) -> None:
            """Do a thing.

            :param: x
            """

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            Tool.from_function(broken, params=[])
        assert not [w for w in record if "Could not parse" in str(w.message)]


class TestToolNames:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("get_weather", "get_weather"),
            ("get-weather_2", "get-weather_2"),
            ("Weather Bot 2.0!", "Weather_Bot_2_0_"),
            ("météo", "m_t_o"),
            ("<lambda>", "_lambda_"),
        ],
    )
    def test_invalid_characters_become_underscores(self, name, expected):
        assert to_tool_name(name) == expected

    def test_long_names_are_cut_to_64_characters(self):
        assert to_tool_name("a" * 100) == "a" * 64

    def test_from_function_makes_an_explicit_name_provider_safe(self):
        def get_weather(city: str) -> str:
            """Get the weather.

            Args:
                city: The city.
            """
            return city

        tool = Tool.from_function(get_weather, name="Get Weather")

        assert tool.name == "Get_Weather"


class TestToolInferredParameterTypes:
    @pytest.mark.parametrize("kind", ["optional", "union", "list_optional"])
    def test_nested_pydantic_models_keep_schema(self, kind):
        class Model(BaseModel):
            a: int

        annotations = {
            "optional": Optional[Model],
            "union": Model | str,
            "list_optional": list[Model] | None,
        }

        def function(value):
            return value

        function.__annotations__["value"] = annotations[kind]
        schema = Tool.from_function(function).parameters[0].to_json_schema()
        options = schema["anyOf"]
        model_schema = options[0]
        if kind == "list_optional":
            assert model_schema["type"] == "array"
            model_schema = model_schema["items"]
        assert model_schema["properties"]["a"]["type"] == "integer"

    @pytest.mark.parametrize("annotation", [Any, Optional[Any], list[Any]])
    def test_any_annotations_are_accepted(self, annotation):
        def function(value):
            return value

        function.__annotations__["value"] = annotation
        assert Tool.from_function(function).parameters[0].name == "value"

    @pytest.mark.parametrize(
        "annotation", [list[bytes] | None, list[list[bytes]], dict[str, bytes]]
    )
    def test_nested_unsupported_annotation_reports_context(self, annotation):
        def function(value):
            return value

        function.__annotations__["value"] = annotation
        with pytest.raises(ToolCreationError, match="function.*value.*bytes"):
            Tool.from_function(function)

    @pytest.mark.parametrize("kind", ["plain", "optional", "list", "nested"])
    def test_enum_annotations_include_values(self, kind):
        class Color(str, Enum):
            RED = "red"
            BLUE = "blue"

        def function(value):
            return value

        function.__annotations__["value"] = {
            "plain": Color,
            "optional": Optional[Color],
            "list": list[Color],
            "nested": list[Color] | None,
        }[kind]
        schema = Tool.from_function(function).parameters[0].to_json_schema()
        if kind in ("optional", "nested"):
            schema = schema["anyOf"][0]
        if kind in ("list", "nested"):
            schema = schema["items"]
        assert schema == {"type": "string", "enum": ["red", "blue"]}

    @pytest.mark.parametrize(
        "annotation",
        [
            Optional[list[str]],
            list[int] | None,
            list[list[str]] | None,
            set[str] | None,
        ],
    )
    def test_optional_lists_have_array_schemas(self, annotation):
        def function(value):
            return value

        function.__annotations__["value"] = annotation
        parameter = Tool.from_function(function).parameters[0]
        schema = parameter.to_json_schema()["anyOf"][0]
        assert schema["type"] == "array"
        if annotation == list[list[str]] | None:
            assert schema["items"] == {"type": "array", "items": {"type": "string"}}
        else:
            assert schema["items"]["type"] == (
                "integer" if annotation == list[int] | None else "string"
            )
        assert parameter.required is False

    def test_non_enum_error_does_not_suggest_literal(self):
        with pytest.raises(ToolCreationError) as exc:
            Tool.from_function(_takes_bytes)
        assert "Literal" not in str(exc.value)

    @pytest.mark.parametrize(
        "function",
        [
            _takes_bytes,
            _takes_decimal,
            _takes_custom_type,
            _takes_list_of_bytes,
            _takes_bytes_or_text,
        ],
    )
    def test_rejects_unmapped_annotations(self, function):
        with pytest.raises(ToolCreationError, match="Unmapped Python type"):
            Tool.from_function(function)

    def test_unannotated_parameter_keeps_generic_object_schema(self):
        def accepts_anything(value):
            return value

        tool = Tool.from_function(accepts_anything)

        assert tool.parameters[0].param_type == "object"


class TestToolFromMCP:
    def test_parameters_keep_the_schema_order(self):
        names = [f"param_{i}" for i in range(12)]
        mcp_tool = type(
            "MCPTool",
            (),
            {
                "name": "search",
                "description": "Has many parameters.",
                "inputSchema": {
                    "type": "object",
                    "properties": {n: {"type": "string"} for n in names},
                    "required": names[:3],
                },
            },
        )()

        tool = Tool.from_mcp(mcp_tool)

        assert [p.name for p in tool.parameters] == names

    def test_invalid_parameter_schema_raises_creation_error(self):
        mcp_tool = type(
            "MCPTool",
            (),
            {
                "name": "broken_tool",
                "description": "Has an invalid parameter schema.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"value": {"type": "not-a-schema-type"}},
                },
            },
        )()

        with pytest.raises(
            ToolCreationError,
            match="failed to parse schema for parameter 'value'",
        ):
            Tool.from_mcp(mcp_tool)


class _LineItem(BaseModel):
    sku: str
    qty: int


class _Order(BaseModel):
    items: list[_LineItem]
    gift: Optional[_LineItem] = None


class _Tree(BaseModel):
    name: str
    children: list["_Tree"] = []


class TestNestedModelReferences:
    """A nested model reaches the parsers as a ``$ref`` into ``$defs``."""

    EXPECTED_ITEM = {
        "type": "object",
        "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
        "additionalProperties": False,
        "required": ["sku", "qty"],
    }

    def _assert_order_schema(self, order_schema):
        assert "$ref" not in json.dumps(order_schema)
        assert order_schema["properties"]["items"]["items"] == self.EXPECTED_ITEM
        assert self.EXPECTED_ITEM in order_schema["properties"]["gift"]["anyOf"]

    def test_function_argument_model(self):
        def place_order(order: _Order) -> str:
            """Place an order.

            Args:
                order: The order to place.
            """
            return "ok"

        (param,) = Tool.from_function(place_order).parameters
        self._assert_order_schema(param.to_json_schema())

    def test_mcp_input_schema(self):
        args = create_model("place_orderArguments", order=(_Order, ...))
        mcp_tool = SimpleNamespace(
            name="place_order",
            description="Place an order.",
            inputSchema=args.model_json_schema(),
        )

        (param,) = Tool.from_mcp(mcp_tool).parameters
        self._assert_order_schema(param.to_json_schema())

    def test_dict_parameters(self):
        args = create_model("place_orderArguments", order=(_Order, ...))
        tool = Tool(
            name="place_order",
            detail="Place an order.",
            parameters=args.model_json_schema(),
        )

        (param,) = tool.parameters
        self._assert_order_schema(param.to_json_schema())

    @pytest.mark.parametrize("defs", [None, [], "Item"])
    def test_mcp_input_schema_with_malformed_defs(self, defs):
        mcp_tool = SimpleNamespace(
            name="lookup",
            description="Look up an item.",
            inputSchema={
                "type": "object",
                "properties": {"item": {"$ref": "#/$defs/Item"}},
                "required": ["item"],
                "$defs": defs,
            },
        )

        (param,) = Tool.from_mcp(mcp_tool).parameters
        assert param.name == "item"


class TestRecursiveModels:
    """A model that contains itself."""

    EXPECTED_TREE = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "children": {"type": "array", "items": {"type": "object"}, "default": []},
        },
        "additionalProperties": False,
        "required": ["name"],
    }

    def test_function_argument_model(self):
        def save_tree(tree: _Tree) -> str:
            """Save a tree."""
            return "ok"

        (param,) = Tool.from_function(save_tree).parameters
        assert param.to_json_schema() == self.EXPECTED_TREE

    def test_function_argument_list_of_models(self):
        def save_trees(trees: list[_Tree]) -> str:
            """Save some trees."""
            return "ok"

        (param,) = Tool.from_function(save_trees).parameters
        items = param.to_json_schema()["items"]
        assert items["properties"] == self.EXPECTED_TREE["properties"]

    def test_mcp_input_schema(self):
        args = create_model("save_treeArguments", tree=(_Tree, ...))
        mcp_tool = SimpleNamespace(
            name="save_tree",
            description="Save a tree.",
            inputSchema=args.model_json_schema(),
        )

        (param,) = Tool.from_mcp(mcp_tool).parameters
        assert param.to_json_schema() == self.EXPECTED_TREE

    def test_model_schema_as_the_parameters(self):
        tool = Tool("save_tree", "Save a tree.", parameters=_Tree.model_json_schema())

        params = {p.name: p for p in tool.parameters}
        assert set(params) == {"name", "children"}
        for name, prop in self.EXPECTED_TREE["properties"].items():
            assert params[name].to_json_schema() == prop
        assert params["name"].required
        assert not params["children"].required


def test_mcp_ref_wrapped_in_all_of_keeps_the_model():
    """Older pydantic versions write a described model field as a one-item ``allOf``."""
    mcp_tool = SimpleNamespace(
        name="send_gift",
        description="Send a gift.",
        inputSchema={
            "type": "object",
            "properties": {
                "gift": {
                    "allOf": [{"$ref": "#/$defs/_LineItem"}],
                    "description": "The gift.",
                }
            },
            "required": ["gift"],
            "$defs": {"_LineItem": _LineItem.model_json_schema()},
        },
    )

    (param,) = Tool.from_mcp(mcp_tool).parameters
    assert param.to_json_schema() == {
        "type": "object",
        "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
        "additionalProperties": False,
        "description": "The gift.",
        "required": ["sku", "qty"],
    }
