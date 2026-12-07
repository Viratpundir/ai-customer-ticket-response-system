import hashlib
import json
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, computed_field, field_validator, model_validator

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


class UnknownSuggestion(BaseModel):
    source: Literal["unknown"] = "unknown"
    model_config = ConfigDict(extra="forbid")


class MLSuggestionReference(BaseModel):
    source: Literal["local_ml"] = "local_ml"
    prediction_run_id: int = Field(gt=0)
    model_config = ConfigDict(extra="forbid")


class RuleSuggestionReference(BaseModel):
    source: Literal["rule_based"] = "rule_based"
    rule_result_id: str = Field(min_length=1)
    model_config = ConfigDict(extra="forbid")


ActiveSuggestion = Annotated[
    UnknownSuggestion | MLSuggestionReference | RuleSuggestionReference,
    Field(discriminator="source"),
]


class RuleSuggestionSnapshot(BaseModel):
    result_id: str
    text: str
    ruleset_id: str
    ruleset_version: str
    input_hash: str
    category: str
    created_at: datetime
    model_config = ConfigDict(extra="forbid")


class ResponseSuggestionUse(BaseModel):
    suggestion: ActiveSuggestion
    suggestion_text: str | None
    rule_suggestion: RuleSuggestionSnapshot | None = None
    response_sha256: str
    recorded_at: datetime
    relationship: Literal["template_input", "active_at_approval"]
    model_config = ConfigDict(extra="forbid")


class SolutionProvenance(BaseModel):
    schema_version: Literal[1] = 1
    active: ActiveSuggestion = Field(default_factory=UnknownSuggestion)
    last_rule_suggestion: RuleSuggestionSnapshot | None = None
    generated_response: ResponseSuggestionUse | None = None
    final_response: ResponseSuggestionUse | None = None
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_rule_reference(self) -> "SolutionProvenance":
        if self.active.source == "rule_based" and (
            self.last_rule_suggestion is None
            or self.active.rule_result_id != self.last_rule_suggestion.result_id
        ):
            raise ValueError("Active rule reference does not match the saved rule result.")
        return self


class SuggestionSelection(BaseModel):
    suggestion: Annotated[
        MLSuggestionReference | RuleSuggestionReference, Field(discriminator="source")
    ]
    expected_review_token: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    model_config = ConfigDict(extra="forbid")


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
    solution_provenance: SolutionProvenance | None = None
    active_ml_prediction: MLSolutionPredictionRead | None = None
    last_ml_suggestion: MLSolutionPredictionRead | None = None
    rule_suggestion_matches_current_input: bool | None = None
    generated_response_suggestion: ResponseSuggestionUse | None = None

    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="after")
    def validate_active_rule_text(self) -> "TicketRead":
        provenance = self.solution_provenance
        if provenance and provenance.active.source == "rule_based":
            rule = provenance.last_rule_suggestion
            if rule is None or rule.text != self.predicted_solution:
                raise ValueError("Active rule text does not match the saved suggestion.")
        return self

    @computed_field
    @property
    def review_token(self) -> str:
        # Derived ML currentness is not a ticket edit (e.g. a later abstained run).
        payload = self.model_dump(mode="json", exclude={
            "review_token", "active_ml_prediction", "last_ml_suggestion",
            "rule_suggestion_matches_current_input", "generated_response_suggestion",
        })
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class TicketListResponse(BaseModel):
    tickets: list[TicketRead]
    total: int
    skip: int
    limit: int