from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.services.document_text import DocumentTextError, chunk_pages, extract_document_text
from app.services.knowledge_documents import managed_document_path


def process_document(
    session: Session,
    document_id: int,
    *,
    storage_directory: Path,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
) -> tuple[KnowledgeDocument, int] | None:
    document = session.get(KnowledgeDocument, document_id)
    if document is None:
        return None

    document.processing_status = "processing"
    document.error_message = None
    try:
        session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        session.commit()
    except Exception:
        session.rollback()
        raise

    try:
        source_path = managed_document_path(storage_directory, document.storage_path)
        if not source_path.is_file():
            raise DocumentTextError("The stored document file is missing.")
        pages = extract_document_text(source_path, document.file_type)
        chunks = chunk_pages(
            pages,
            chunk_size_tokens=chunk_size_tokens,
            overlap_tokens=chunk_overlap_tokens,
        )
        if not chunks:
            raise DocumentTextError("The document contains no chunkable text.")

        for chunk in chunks:
            session.add(
                DocumentChunk(
                    document_id=document_id,
                    chunk_index=chunk.chunk_index,
                    chunk_text=chunk.chunk_text,
                    page_number=chunk.page_number,
                    token_count=chunk.token_count,
                )
            )
        document.processing_status = "processed"
        document.error_message = None
        session.commit()
        session.refresh(document)
        return document, len(chunks)
    except Exception as error:
        session.rollback()
        document = session.get(KnowledgeDocument, document_id)
        if document is None:
            raise
        document.processing_status = "failed"
        document.error_message = str(error)[:2000] or "Document processing failed."
        try:
            session.commit()
            session.refresh(document)
        except Exception:
            session.rollback()
            raise
        return document, 0


def list_document_chunks(
    session: Session, document_id: int
) -> tuple[KnowledgeDocument, list[DocumentChunk]] | None:
    document = session.get(KnowledgeDocument, document_id)
    if document is None:
        return None
    chunks = list(
        session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
    )
    return document, chunks