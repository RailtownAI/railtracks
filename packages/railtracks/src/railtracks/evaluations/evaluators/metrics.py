import hashlib
import json
from typing import Annotated, ClassVar, Generic, Literal, Self, TypeVar, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    computed_field,
    field_serializer,
    model_validator,
)


def _json_default(value):
    """Fallback serializer for identifier hashing (e.g. Category instances)."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(
        f"Object of type {value.__class__.__name__} is not JSON serializable"
    )


class Metric(BaseModel):
    _str_exclude: ClassVar[set[str]] = {"identifier"}

    name: str = Field(description="Name of the metric.")
    metric_type: Literal["Metric"] = Field(
        default="Metric", description="Type of the metric."
    )
    identifier: str = Field(
        default="", description="Unique identifier generated from metric configuration."
    )
    model_config = ConfigDict(frozen=True)
    description: str | None = Field(
        default=None, description="Optional human-readable description of the metric."
    )

    @model_validator(mode="before")
    @classmethod
    def _generate_identifier(cls, values):
        """Generate deterministic identifier from configuration."""
        # Only generate identifier if not already provided
        if values.get("identifier", "") != "":
            return values

        config = {k: v for k, v in values.items() if k != "identifier"}
        config["_type"] = cls.__name__

        for key, value in list(config.items()):
            if isinstance(value, type):
                config[key] = value.__name__

        config_str = json.dumps(config, sort_keys=True, default=_json_default)
        identifier = hashlib.sha256(config_str.encode()).hexdigest()

        values["identifier"] = identifier
        return values

    def __hash__(self):
        """Hash by identifier for set/dict key usage."""
        return hash(self.identifier)

    def __eq__(self, other):
        """Equality based on identifier."""
        if not isinstance(other, Metric):
            return False
        return self.identifier == other.identifier

    def __str__(self) -> str:
        """Format the metric for the judge prompt."""
        fields = self.model_dump(exclude=self._str_exclude)
        fields_str = ", ".join(f"{k}={repr(v)}" for k, v in fields.items())
        return f"{self.__class__.__name__}({fields_str})"


_ALLOWED_CATEGORY_STATUSES = (None, "pass", "fail", "partial")


class Category(BaseModel):
    name: str
    status: Literal["pass", "fail", "partial"] | None = None
    model_config = ConfigDict(frozen=True)

    def model_post_init(self, __context) -> None:
        if self.status not in _ALLOWED_CATEGORY_STATUSES:
            raise ValueError(
                f"Category.status must be one of 'pass', 'fail', 'partial', or None; got {self.status!r}"
            )

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        if isinstance(other, str):
            return self.name == other
        if isinstance(other, Category):
            return self.name == other.name
        return NotImplemented

    def __str__(self) -> str:
        return self.name


def _to_category(category: str | Category) -> Category:
    if isinstance(category, str):
        return Category(name=category)
    return category


CategoryLike = Annotated[
    Category | str,
    BeforeValidator(_to_category, json_schema_input_type=str | Category),
]


class Categorical(Metric):
    metric_type: Literal["Categorical"] = "Categorical"  # type: ignore[assignment]
    categories: list[CategoryLike]
    shots: list[tuple[str, str]] | None = Field(
        default=None,
        description="Examples for the judge as (category name, example) pairs.",
    )

    # The judge renders examples separately from the metric description.
    _str_exclude = Metric._str_exclude | {"shots"}

    @model_validator(mode="after")
    def validate_shots(self) -> Self:
        if self.shots:
            names = set(self.category_names)
            for label, _ in self.shots:
                if label not in names:
                    raise ValueError(
                        f"Shot label {label!r} must match a configured category"
                    )
        return self

    @property
    def category_names(self) -> list[str]:
        return [str(c) for c in self.categories]

    def _names_with_status(self, status: str) -> list[str]:
        return [
            c.name
            for c in self.categories
            if isinstance(c, Category) and c.status == status
        ]

    @computed_field
    @property
    def pass_categories(self) -> list[str]:
        return self._names_with_status("pass")

    @computed_field
    @property
    def fail_categories(self) -> list[str]:
        return self._names_with_status("fail")

    @computed_field
    @property
    def partial_categories(self) -> list[str]:
        return self._names_with_status("partial")

    @field_serializer("categories")
    def _serialize_categories(self, categories: list[CategoryLike]) -> list[str]:
        return [str(c) for c in categories]


T = TypeVar("T", int, float)


class Numerical(Metric, Generic[T]):
    metric_type: Literal["Numerical"] = "Numerical"  # type: ignore[assignment]
    min_value: T | None = None
    max_value: T | None = None
    shots: list[tuple[int | float, str]] | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_min_max(cls, values):
        min_value = values.get("min_value")
        max_value = values.get("max_value")
        if min_value is not None and max_value is not None:
            if min_value >= max_value:
                raise ValueError("min_value must be less than max_value")
        shots = values.get("shots")
        if shots:
            for value, _description in shots:
                if min_value is not None and value < min_value:
                    raise ValueError(
                        f"shot value {value} must be greater than or equal to min_value {min_value}"
                    )
                if max_value is not None and value > max_value:
                    raise ValueError(
                        f"shot value {value} must be less than or equal to max_value {max_value}"
                    )
        return values


class LLMMetric(Numerical):
    """A Numerical metric specific to LLM usage statistics."""

    metric_type: Literal["LLMMetric"] = "LLMMetric"  # type: ignore[assignment]


class ToolMetric(Numerical):
    """A Numerical metric specific to tool usage statistics."""

    metric_type: Literal["ToolMetric"] = "ToolMetric"  # type: ignore[assignment]


METRIC_TYPES = Annotated[
    Union[LLMMetric, ToolMetric, Numerical, Categorical, Metric],
    Field(discriminator="metric_type"),
]
