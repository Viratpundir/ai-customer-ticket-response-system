from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, field_validator

from app.schemas.rag import (
    RAGContextAssessment,
    RAGRetrievalAssessment,
    TicketRAGSourceRead,
    RAGAbstentionReason,
    TicketRAGEvidenceExcerpt,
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


class TicketRAGOrchestrationRead(BaseModel):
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