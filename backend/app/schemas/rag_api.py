from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.schemas.rag import (
    RAGContextAssessment,
    RAGRetrievalAssessment,
    TicketRAGSourceRead,
    RAGAbstentionReason,
    RAGRunStatus,
    TicketRAGEvidenceExcerpt,
    RAGExecutionMode,
    TicketRAGRetrievedSource,
)
from app.schemas.rag_orchestrator import (
    RAGComponentDraft, RAGRequestCoverage, SourceIdentifier,
    TicketRAGSourceAttribution,
)
from app.schemas.dynamic_field import FieldName


class TicketRAGGenerationRequest(BaseModel):
    approved_dynamic_field_names: list[FieldName] = Field(
        default_factory=list,
        max_length=20,
    )

    @field_validator("approved_dynamic_field_names")
    @classmethod
    def require_unique_field_names(cls, names: list[str]) -> list[str]:
        if len(names) != len(set(names)):
            raise ValueError("Approved dynamic field names must be unique.")
        return names

    model_config = ConfigDict(extra="forbid")


class TicketRAGRunPublicRead(BaseModel):
    id: int = Field(ge=1)
    ticket_id: int = Field(ge=1)
    top_k: int = Field(ge=1)
    retrieval_threshold: float | None = None
    retrieval_sufficient: bool
    human_investigation_recommended: bool
    status: Literal["completed", "insufficient_evidence"]
    embedding_duration_ms: int = Field(ge=0)
    retrieval_duration_ms: int = Field(ge=0)
    generation_duration_ms: int = Field(ge=0)
    total_duration_ms: int = Field(ge=0)
    created_at: datetime
    completed_at: datetime
    sources: list[TicketRAGSourceRead] = Field(default_factory=list)


class RAGGenerationAttemptPublic(BaseModel):
    request_id: str | None = Field(default=None, pattern=r"^R[1-8]$")
    attempt: int = Field(ge=1)
    validated: bool
    validation_error: str | None

    model_config = ConfigDict(extra="ignore")


class TicketRAGGenerationResponse(BaseModel):
    generation_attempts: list[RAGGenerationAttemptPublic] = Field(default_factory=list)
    request_coverage: list[RAGRequestCoverage] = Field(default_factory=list)
    component_drafts: list[RAGComponentDraft] = Field(default_factory=list)
    original_generated_response: str | None = None
    coverage_assessment_called: bool | None = None
    execution_mode: RAGExecutionMode = Field(default_factory=RAGExecutionMode)
    generation_called: bool | None = None
    citation_validation_status: Literal["validated", "not_generated", "unrecorded"] = "unrecorded"
    excluded_evidence: list[TicketRAGRetrievedSource] = Field(default_factory=list)
    rag_run: TicketRAGRunPublicRead
    generated_response: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)
    ]
    retrieval_assessment: RAGRetrievalAssessment
    evidence_assessment: RAGContextAssessment
    abstention_reason: RAGAbstentionReason | None = None
    accepted_evidence: list[TicketRAGEvidenceExcerpt] = Field(default_factory=list)
    source_references: list[SourceIdentifier] = Field(default_factory=list)
    source_attributions: list[TicketRAGSourceAttribution] = Field(default_factory=list)


class TicketRAGHistoryRun(BaseModel):
    generation_attempts: list[RAGGenerationAttemptPublic] = Field(default_factory=list)
    audit_persisted: bool | None = None
    id: int
    status: RAGRunStatus
    error_code: str | None
    created_at: datetime
    completed_at: datetime | None

    model_config = ConfigDict(from_attributes=True)


class TicketRAGHistoryRead(BaseModel):
    latest_run: TicketRAGHistoryRun | None = None
    latest_draft_run: TicketRAGHistoryRun | None = None
    response: TicketRAGGenerationResponse | None = None