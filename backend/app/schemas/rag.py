from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RAGRunStatus = Literal[
    "pending",
    "retrieving",
    "generating",
    "completed",
    "insufficient_evidence",
    "failed",
]
RAGRetrievalAssessment = Literal[
    "no_indexed_knowledge",
    "no_eligible_chunks",
    "insufficient_evidence",
    "partial",
    "results_available",
]
RAGContextAssessment = Literal[
    "no_retrieved_chunks",
    "no_usable_excerpts",
    "insufficient_evidence",
    "partial_evidence",
    "unassessed",
    "available_for_review",
]
RAGAbstentionReason = Literal[
    "no_indexed_knowledge",
    "no_eligible_chunks",
    "no_usable_excerpts",
    "partial_evidence",
    "threshold_not_configured",
    "relevance_not_assessed",
    "below_similarity_threshold",
    "insufficient_evidence",
    "model_insufficient_evidence",
]


class RAGExecutionMode(BaseModel):
    mode: Literal["standard", "synthetic_demo", "unrecorded"] = "unrecorded"
    profile: str | None = None
    ollama_model: str | None = None
    corpus_sha256: str | None = None
    notice: str | None = None


class TicketRAGRunCreate(BaseModel):
    ticket_id: int = Field(ge=1)
    query_hash: str = Field(min_length=64, max_length=64, pattern=r"^[0-9A-Fa-f]{64}$")
    embedding_config_fingerprint: str = Field(min_length=64, max_length=64, pattern=r"^[0-9A-Fa-f]{64}$")
    faiss_generation_id: str | None = Field(default=None, max_length=128)
    ollama_model: str | None = Field(default=None, max_length=100)
    top_k: int = Field(default=5, ge=1, le=100)
    retrieval_threshold: float | None = Field(default=None, ge=-1, le=1)

    model_config = ConfigDict(extra="forbid")


class TicketRAGSourceCreate(BaseModel):
    rag_run_id: int = Field(ge=1)
    chunk_id: int | None = Field(default=None, ge=1)
    document_id: int | None = Field(default=None, ge=1)
    document_filename: str = Field(min_length=1, max_length=255)
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    rank: int = Field(ge=1)
    similarity_score: float = Field(ge=-1, le=1)
    included_in_prompt: bool = True

    model_config = ConfigDict(extra="forbid")


class TicketRAGSourceRead(BaseModel):
    id: int
    rag_run_id: int
    chunk_id: int | None
    document_id: int | None
    document_filename: str
    page_number: int | None
    chunk_index: int
    rank: int
    similarity_score: float
    included_in_prompt: bool
    created_at: datetime


class TicketRAGRunRead(BaseModel):
    id: int
    ticket_id: int
    query_hash: str
    embedding_config_fingerprint: str
    faiss_generation_id: str | None
    ollama_model: str | None
    top_k: int
    retrieval_threshold: float | None
    retrieval_sufficient: bool
    human_investigation_recommended: bool
    status: RAGRunStatus
    error_code: str | None
    embedding_duration_ms: int
    retrieval_duration_ms: int
    generation_duration_ms: int
    total_duration_ms: int
    created_at: datetime
    completed_at: datetime | None
    sources: list[TicketRAGSourceRead] = Field(default_factory=list)


class TicketRAGRunListRead(BaseModel):
    ticket_id: int
    runs: list[TicketRAGRunRead]


class TicketRAGRunStatusRead(BaseModel):
    id: int
    ticket_id: int
    status: RAGRunStatus
    retrieval_sufficient: bool
    human_investigation_recommended: bool
    error_code: str | None
    completed_at: datetime | None


class TicketRAGRetrievedSource(BaseModel):
    chunk_id: int
    document_id: int
    document_filename: str
    page_number: int | None
    chunk_index: int
    chunk_text: str
    rank: int
    similarity_score: float
    embedding_version_id: int
    faiss_generation_id: str


class TicketRAGRetrievalRead(BaseModel):
    assessment: RAGRetrievalAssessment
    results: list[TicketRAGRetrievedSource] = Field(default_factory=list)
    raw_candidates: list[TicketRAGRetrievedSource] = Field(default_factory=list)
    top_k: int
    candidate_limit: int
    indexed_vector_count: int | None = None
    faiss_generation_id: str | None = None
    rejected_result_count: int = 0
    threshold_rejected_count: int = 0
    similarity_threshold: float | None = None
    relevance_assessed: bool = False
    similarity_threshold_met: bool | None = None
    embedding_duration_ms: int = Field(default=0, ge=0)
    retrieval_duration_ms: int = Field(default=0, ge=0)

    @property
    def accepted_evidence(self) -> list[TicketRAGRetrievedSource]:
        if not self.relevance_assessed or self.similarity_threshold_met is not True:
            return []
        return self.results

    @property
    def evidence_sufficient(self) -> bool:
        return self.assessment == "results_available" and bool(self.accepted_evidence)

    @property
    def abstention_reason(self) -> RAGAbstentionReason | None:
        if self.evidence_sufficient:
            return None
        if self.assessment in ("no_indexed_knowledge", "no_eligible_chunks"):
            return self.assessment
        if self.assessment == "partial":
            return "partial_evidence"
        if self.relevance_assessed and self.similarity_threshold_met is False:
            return "below_similarity_threshold"
        if not self.results and not self.raw_candidates:
            return "no_eligible_chunks"
        if not self.relevance_assessed:
            return (
                "threshold_not_configured"
                if self.similarity_threshold is None
                else "relevance_not_assessed"
            )
        return "insufficient_evidence"


class TicketRAGContextSource(BaseModel):
    source_id: str = Field(pattern=r"^S[1-9][0-9]*$")
    chunk_id: int = Field(ge=1)
    document_id: int = Field(ge=1)
    document_filename: str = Field(min_length=1, max_length=255)
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    rank: int = Field(ge=1)
    similarity_score: float = Field(ge=-1, le=1)
    included_in_prompt: bool
    duplicate_of: str | None = Field(default=None, pattern=r"^S[1-9][0-9]*$")


class TicketRAGEvidenceExcerpt(BaseModel):
    source_id: str = Field(pattern=r"^S[1-9][0-9]*$")
    text: str
    truncated: bool = False
    overlap_trimmed: bool = False
    original_char_count: int = Field(ge=0)
    included_char_count: int = Field(ge=0)


class TicketRAGContextPackage(BaseModel):
    context_text: str
    excerpts: list[TicketRAGEvidenceExcerpt] = Field(default_factory=list)
    sources: list[TicketRAGContextSource] = Field(default_factory=list)
    retrieval_assessment: RAGRetrievalAssessment
    evidence_assessment: RAGContextAssessment
    relevance_assessed: bool
    similarity_threshold_met: bool | None
    max_context_chars: int = Field(ge=1)
    total_context_length: int = Field(ge=0)
    truncation_occurred: bool = False
    truncated_source_ids: list[str] = Field(default_factory=list)
    omitted_source_ids: list[str] = Field(default_factory=list)
    candidate_limit_reached: bool = False
    evidence_is_untrusted: bool = True
    source_consistency_assessed: bool = False
