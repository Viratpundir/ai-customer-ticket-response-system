from datetime import date, datetime
from math import isfinite
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)

DynamicFieldType = Literal["text", "textarea", "number", "dropdown", "date", "checkbox"]
DynamicScalar = StrictStr | StrictInt | StrictFloat | StrictBool

FieldName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=100,
        pattern=r"^[a-z][a-z0-9_]*$",
    ),
]
FieldLabel = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)
]
FieldOption = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]


def validate_default_value(
    field_type: DynamicFieldType,
    default_value: DynamicScalar | None,
    options: list[str] | None,
) -> None:
    if default_value is None:
        return

    if field_type in {"text", "textarea"} and isinstance(default_value, str):
        return
    if field_type == "number" and isinstance(default_value, (int, float)) and not isinstance(
        default_value, bool
    ):
        if isfinite(default_value):
            return
    if field_type == "checkbox" and isinstance(default_value, bool):
        return
    if field_type == "dropdown" and isinstance(default_value, str):
        if options is not None and default_value in options:
            return
    if field_type == "date" and isinstance(default_value, str):
        try:
            date.fromisoformat(default_value)
            return
        except ValueError:
            pass
    raise ValueError(f"Default value is not valid for field type '{field_type}'.")


class DynamicFieldCreate(BaseModel):
    field_name: FieldName
    field_label: FieldLabel
    field_type: DynamicFieldType
    required: bool = False
    options: list[FieldOption] | None = Field(default=None, max_length=100)
    default_value: DynamicScalar | None = None
    placeholder: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
    ] | None = None
    description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ] | None = None
    is_active: bool = True
    display_order: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_configuration(self) -> "DynamicFieldCreate":
        if self.field_type == "dropdown":
            if not self.options:
                raise ValueError("Dropdown fields must define at least one option.")
            normalized_options = [option.casefold() for option in self.options]
            if len(set(normalized_options)) != len(normalized_options):
                raise ValueError("Dropdown options must be unique.")
        elif self.options is not None:
            raise ValueError("Options may only be set for dropdown fields.")

        validate_default_value(self.field_type, self.default_value, self.options)
        return self

    model_config = ConfigDict(extra="forbid")


class DynamicFieldUpdate(BaseModel):
    field_name: FieldName | None = None
    field_label: FieldLabel | None = None
    field_type: DynamicFieldType | None = None
    required: bool | None = None
    options: list[FieldOption] | None = Field(default=None, max_length=100)
    default_value: DynamicScalar | None = None
    placeholder: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
    ] | None = None
    description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ] | None = None
    is_active: bool | None = None
    display_order: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def require_update_fields(self) -> "DynamicFieldUpdate":
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided.")
        return self

    model_config = ConfigDict(extra="forbid")


class DynamicFieldRead(BaseModel):
    id: int
    field_name: str
    field_label: str
    field_type: DynamicFieldType
    required: bool
    options: list[str] | None
    default_value: DynamicScalar | None
    placeholder: str | None
    description: str | None
    is_active: bool
    display_order: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TicketFieldValuesUpdate(BaseModel):
    custom_fields: dict[FieldName, DynamicScalar | None] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


class TicketFieldValueRead(BaseModel):
    field_id: int
    field_name: str
    field_label: str
    field_type: DynamicFieldType
    field_value: DynamicScalar
    created_at: datetime
    updated_at: datetime


class TicketFieldValuesRead(BaseModel):
    ticket_id: int
    custom_fields: list[TicketFieldValueRead]