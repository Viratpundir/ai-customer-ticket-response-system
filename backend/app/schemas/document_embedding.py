from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

EmbeddingRunStatus = Literal["processing", "completed", "failed"]


class DocumentEmbeddingRunRead(BaseModel):
    id: int
    document_id: int
    model_name: str
    model_revision: str
    config_fingerprint: str
    dimension: int
    batch_size: int
    status: EmbeddingRunStatus
    chunks_total: int
    chunks_processed: int
    error_message: str | None
    started_at: datetime
    completed_at: datetime | None

    model_config = ConfigDict(from_attributes=True)


class DocumentEmbeddingMetadata(BaseModel):
    chunk_id: int
    version_id: int
    version_number: int
    source_hash: str
    model_name: str
    model_revision: str
    config_fingerprint: str
    dimension: int
    is_current: bool
    created_at: datetime


class DocumentEmbeddingsRead(BaseModel):
    document_id: int
    embeddings: list[DocumentEmbeddingMetadata]