from datetime import datetime

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.rag import RAGAbstentionReason, RAGExecutionMode, RAGRetrievalAssessment


class VectorSearchRequest(BaseModel):
    query_vector: list[float] = Field(min_length=384, max_length=384)
    top_k: int | None = Field(default=None, ge=1, le=100)
    document_id: int | None = Field(default=None, ge=1)

    model_config = ConfigDict(extra="forbid")


class VectorSearchResult(BaseModel):
    chunk_id: int
    document_id: int
    chunk_text: str
    page_number: int | None
    chunk_index: int
    similarity_score: float
    source_filename: str


class VectorSearchResponse(BaseModel):
    results: list[VectorSearchResult]


class TextKnowledgeSearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)]
    top_k: int | None = Field(default=None, ge=1, le=10)

    model_config = ConfigDict(extra="forbid")


class TextKnowledgeSearchResult(BaseModel):
    chunk_id: int
    document_id: int
    document_filename: str
    page_number: int | None
    chunk_index: int
    chunk_text: str
    rank: int
    similarity_score: float


class TextKnowledgeSearchResponse(BaseModel):
    assessment: RAGRetrievalAssessment
    relevance_assessed: bool
    abstention_reason: RAGAbstentionReason | None = None
    similarity_threshold: float | None
    similarity_threshold_met: bool | None
    threshold_rejected_count: int
    results: list[TextKnowledgeSearchResult]
    raw_candidates: list[TextKnowledgeSearchResult] = Field(default_factory=list)
    accepted_evidence: list[TextKnowledgeSearchResult] = Field(default_factory=list)
    evidence_sufficient: bool = Field(
        default=False,
        description="Retrieval gate passed, not a guarantee of factual support or correctness.",
    )


class TextKnowledgeSearchConfiguration(BaseModel):
    execution_mode: RAGExecutionMode = Field(default_factory=RAGExecutionMode)
    production_similarity_threshold: float | None = None
    max_query_chars: int
    default_top_k: int
    max_top_k: int
    similarity_threshold: float | None


class VectorIndexStatus(BaseModel):
    available: bool
    generation_id: str | None
    generation_timestamp: datetime | None
    vector_count: int
    embedding_model_identifier: str | None
    embedding_dimensions: int
    distance_metric: str
    compatible: bool
    error_message: str | None


class VectorIndexOperation(BaseModel):
    generation_id: str
    vector_count: int
    rebuilt: bool
