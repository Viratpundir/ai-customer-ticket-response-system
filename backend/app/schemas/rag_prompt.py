from pydantic import BaseModel, Field

from app.schemas.rag import (
    RAGContextAssessment,
    RAGRetrievalAssessment,
    TicketRAGContextSource,
)


class TicketRAGPromptPackage(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    system_instructions: str = Field(min_length=1)
    user_content: str = Field(min_length=1)
    allowed_source_ids: list[str] = Field(default_factory=list)
    source_mappings: list[TicketRAGContextSource] = Field(default_factory=list)
    retrieval_assessment: RAGRetrievalAssessment
    evidence_assessment: RAGContextAssessment
    relevance_assessed: bool
    similarity_threshold_met: bool | None
    omitted_duplicate_fields: list[str] = Field(default_factory=list)
    max_prompt_chars: int = Field(ge=1, le=12000)
    prompt_char_count: int = Field(ge=1, le=12000)