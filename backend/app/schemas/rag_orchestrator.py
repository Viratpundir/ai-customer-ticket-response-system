from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, field_validator

from app.schemas.rag import (
    RAGContextAssessment,
    RAGRetrievalAssessment,
    TicketRAGSourceRead,
    RAGAbstentionReason,
    TicketRAGEvidenceExcerpt,
    RAGExecutionMode,
    TicketRAGRetrievedSource,
    TicketRAGRetrievalRead,
)

SourceIdentifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=2,
        max_length=8,
        pattern=r"^S[1-9][0-9]*$",
    ),
]


class GeneratedRAGResponse(BaseModel):
    customer_response: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=10000),
    ]
    source_references: list[SourceIdentifier] = Field(max_length=6)
    human_investigation_recommended: StrictBool
    insufficient_evidence: StrictBool

    @field_validator("source_references")
    @classmethod
    def require_unique_source_references(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Source references must be unique.")
        return values

    model_config = ConfigDict(extra="forbid")


class TicketRAGSourceAttribution(BaseModel):
    source_id: SourceIdentifier
    source_record_id: int = Field(ge=1)
    included_in_prompt: bool


class RAGRequestComponent(BaseModel):
    request_id: str = Field(pattern=r"^R[1-8]$")
    request_text: str = Field(min_length=1, max_length=10000)


class GeneratedRequestSupport(BaseModel):
    supporting_quote: Annotated[str, StringConstraints(strip_whitespace=True, max_length=6000)]
    source_references: list[SourceIdentifier] = Field(max_length=1)

    @field_validator("source_references")
    @classmethod
    def unique_references(cls, values: list[str]) -> list[str]:
        return GeneratedRAGResponse.require_unique_source_references(values)

    model_config = ConfigDict(extra="forbid")


class RAGRequestCoverage(RAGRequestComponent):
    status: Literal["supported", "unsupported"]
    source_references: list[SourceIdentifier] = Field(default_factory=list)
    supporting_quote: str | None = None
    retrieval: TicketRAGRetrievalRead | None = None


class RAGComponentDraft(BaseModel):
    request_id: str = Field(pattern=r"^R[1-8]$")
    generated_response: str = Field(min_length=1, max_length=10000)
    source_references: list[SourceIdentifier] = Field(default_factory=list)


class RAGGenerationAttempt(BaseModel):
    request_id: str | None = Field(default=None, pattern=r"^R[1-8]$")
    attempt: int = Field(ge=1)
    allowed_source_ids: list[SourceIdentifier] = Field(default_factory=list)
    expected_answer: str | None = None
    raw_response: str | None = None
    validated: bool = False
    validation_error: str | None = None


class TicketRAGOrchestrationRead(BaseModel):
    generation_attempts: list[RAGGenerationAttempt] = Field(default_factory=list)
    request_coverage: list[RAGRequestCoverage] = Field(default_factory=list)
    component_drafts: list[RAGComponentDraft] = Field(default_factory=list)
    original_generated_response: str | None = None
    coverage_assessment_called: bool | None = None
    execution_mode: RAGExecutionMode = Field(default_factory=RAGExecutionMode)
    generation_called: bool | None = None
    citation_validation_status: Literal["validated", "not_generated", "unrecorded"] = "unrecorded"
    excluded_evidence: list[TicketRAGRetrievedSource] = Field(default_factory=list)
    run_id: int = Field(ge=1)
    ticket_id: int = Field(ge=1)
    status: Literal["completed", "insufficient_evidence"]
    top_k: int = Field(ge=1)
    retrieval_threshold: float | None = None
    retrieval_sufficient: bool
    generated_response: str
    source_references: list[SourceIdentifier] = Field(default_factory=list)
    human_investigation_recommended: bool
    insufficient_evidence: bool
    retrieval_assessment: RAGRetrievalAssessment
    evidence_assessment: RAGContextAssessment
    abstention_reason: RAGAbstentionReason | None = None
    accepted_evidence: list[TicketRAGEvidenceExcerpt] = Field(default_factory=list)
    embedding_duration_ms: int = Field(ge=0)
    retrieval_duration_ms: int = Field(ge=0)
    generation_duration_ms: int = Field(ge=0)
    total_duration_ms: int = Field(ge=0)
    created_at: datetime
    completed_at: datetime
    sources: list[TicketRAGSourceRead] = Field(default_factory=list)
    source_attributions: list[TicketRAGSourceAttribution] = Field(default_factory=list)