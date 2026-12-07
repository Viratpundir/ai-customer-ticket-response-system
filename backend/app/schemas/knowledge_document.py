from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

KnowledgeFileType = Literal["pdf", "txt", "md"]
DocumentProcessingStatus = Literal["uploaded", "processing", "processed", "failed"]


class KnowledgeDocumentRead(BaseModel):
    id: int
    document_name: str
    original_filename: str
    file_type: KnowledgeFileType
    file_size: int
    sha256_hash: str
    processing_status: DocumentProcessingStatus
    error_message: str | None
    uploaded_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentChunkRead(BaseModel):
    id: int
    document_id: int
    source_filename: str
    chunk_index: int
    chunk_text: str
    page_number: int | None
    token_count: int
    created_at: datetime


class DocumentChunksRead(BaseModel):
    document_id: int
    chunks: list[DocumentChunkRead]


class DocumentProcessingRead(BaseModel):
    document: KnowledgeDocumentRead
    chunks_created: int