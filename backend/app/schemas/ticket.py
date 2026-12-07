import hashlib
import json
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, computed_field, field_validator

from app.schemas.dynamic_field import DynamicScalar, FieldName

TicketCategory = Literal[
    "account_access",
    "billing",
    "technical_issue",
    "product_inquiry",
    "general_inquiry",
]
TicketPriority = Literal["low", "medium", "high", "critical", "urgent"]
TicketStatus = Literal["open", "in_progress", "resolved", "closed"]
ConfidenceScore = Annotated[float, Field(ge=0.0, le=1.0)]


class CategoryPrediction(BaseModel):
    predicted_category: TicketCategory
    confidence_score: ConfidenceScore


class PriorityPrediction(BaseModel):
    predicted_priority: TicketPriority
    confidence_score: ConfidenceScore


class SolutionSuggestion(BaseModel):
    predicted_solution: str


class MLSolutionPredictionRead(BaseModel):
    id: int
    ticket_id: int
    predicted_solution: str | None
    model_name: str
    model_version: str
    prediction_method: str
    dataset_version: str
    dataset_sha256: str
    similarity: ConfidenceScore
    similarity_threshold: ConfidenceScore
    abstained: bool
    matched_example_ids: list[str]
    created_at: datetime
    matches_current_input: bool
    is_current_suggestion: bool


class ResponseDraft(BaseModel):
    generated_response: str


class FinalResponseSubmit(BaseModel):
    final_response: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)
    ]
    expected_updated_at: datetime | None = None
    expected_review_token: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None
    replace_existing: bool = False

    model_config = ConfigDict(extra="forbid")


class TicketCreate(BaseModel):
    customer_name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ]
    subject: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
    ]
    description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)
    ]
    category: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]
    priority: TicketPriority
    custom_fields: dict[FieldName, DynamicScalar | None] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


class TicketUpdate(BaseModel):
    customer_name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ] | None = None
    subject: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
    ] | None = None
    description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)
    ] | None = None
    category: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ] | None = None
    priority: TicketPriority | None = None
    status: TicketStatus | None = None

    @field_validator(
        "customer_name", "subject", "description", "category", "priority", "status",
        mode="before",
    )
    @classmethod
    def reject_null_values(cls, value: object) -> object:
        if value is None:
            raise ValueError("This field cannot be null.")
        return value

    model_config = ConfigDict(extra="forbid")


class TicketRead(BaseModel):
    id: int
    ticket_number: str
    customer_name: str
    subject: str
    description: str
    category: str
    priority: TicketPriority
    predicted_solution: str | None
    generated_response: str | None
    final_response: str | None
    status: TicketStatus
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @computed_field
    @property
    def review_token(self) -> str:
        payload = self.model_dump(mode="json", exclude={"review_token"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class TicketListResponse(BaseModel):
    tickets: list[TicketRead]
    total: int
    skip: int
    limit: int