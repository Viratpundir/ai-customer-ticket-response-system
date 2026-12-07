from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.document_embedding import DocumentEmbeddingRun
from app.models.knowledge_document import KnowledgeDocument
from app.schemas.knowledge_document import (
    DocumentChunksRead,
    DocumentProcessingRead,
    KnowledgeDocumentRead,
)
from app.schemas.document_embedding import (
    DocumentEmbeddingRunRead,
    DocumentEmbeddingsRead,
)
from app.services.document_processing import list_document_chunks, process_document
from app.services.document_embeddings import (
    embed_document_chunks,
    list_document_embedding_metadata,
    list_document_embedding_runs,
)
from app.services.knowledge_documents import (
    DocumentTooLargeError,
    DuplicateDocumentError,
    InvalidDocumentError,
    UnsupportedDocumentTypeError,
    delete_document,
    get_document,
    list_documents,
    upload_document,
)

router = APIRouter(prefix="/knowledge/documents", tags=["knowledge documents"])


def _storage_directory(request: Request) -> Path:
    return request.app.state.settings.knowledge_storage_dir


@router.post("", response_model=KnowledgeDocumentRead, status_code=status.HTTP_201_CREATED)
def create_document(
    request: Request,
    file: UploadFile = File(...),
    session: Session = Depends(get_db),
) -> KnowledgeDocument:
    settings = request.app.state.settings
    try:
        return upload_document(
            session,
            file.file,
            file.filename,
            storage_directory=_storage_directory(request),
            max_size_bytes=settings.max_upload_size_mb * 1024 * 1024,
        )
    except UnsupportedDocumentTypeError as error:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(error),
        ) from error
    except DocumentTooLargeError as error:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(error),
        ) from error
    except DuplicateDocumentError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except InvalidDocumentError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error


@router.get("", response_model=list[KnowledgeDocumentRead])
def get_documents(session: Session = Depends(get_db)) -> list[KnowledgeDocument]:
    return list_documents(session)


@router.post("/{document_id}/process", response_model=DocumentProcessingRead)
def process_knowledge_document(
    document_id: int,
    request: Request,
    session: Session = Depends(get_db),
) -> DocumentProcessingRead:
    settings = request.app.state.settings
    result = process_document(
        session,
        document_id,
        storage_directory=_storage_directory(request),
        chunk_size_tokens=settings.document_chunk_size_tokens,
        chunk_overlap_tokens=settings.document_chunk_overlap_tokens,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge document not found",
        )
    document, chunks_created = result
    return DocumentProcessingRead(document=document, chunks_created=chunks_created)


@router.get("/{document_id}/chunks", response_model=DocumentChunksRead)
def get_document_chunks(
    document_id: int, session: Session = Depends(get_db)
) -> DocumentChunksRead:
    result = list_document_chunks(session, document_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge document not found",
        )
    document, chunks = result
    return DocumentChunksRead(
        document_id=document_id,
        chunks=[
            {
                "id": chunk.id,
                "document_id": chunk.document_id,
                "source_filename": document.original_filename,
                "chunk_index": chunk.chunk_index,
                "chunk_text": chunk.chunk_text,
                "page_number": chunk.page_number,
                "token_count": chunk.token_count,
                "created_at": chunk.created_at,
            }
            for chunk in chunks
        ],
    )


@router.post("/{document_id}/embed", response_model=DocumentEmbeddingRunRead)
def embed_knowledge_document(
    document_id: int,
    request: Request,
    session: Session = Depends(get_db),
) -> DocumentEmbeddingRun:
    settings = request.app.state.settings
    run = embed_document_chunks(
        session,
        document_id,
        request.app.state.embedding_provider,
        expected_dimension=settings.embedding_expected_dimension,
        batch_size=settings.embedding_batch_size,
        window_overlap_tokens=settings.embedding_window_overlap_tokens,
    )
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge document not found",
        )
    return run


@router.get("/{document_id}/embeddings", response_model=DocumentEmbeddingsRead)
def get_document_embeddings(
    document_id: int, session: Session = Depends(get_db)
) -> DocumentEmbeddingsRead:
    embeddings = list_document_embedding_metadata(session, document_id)
    if embeddings is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge document not found",
        )
    return embeddings


@router.get("/{document_id}/embedding-runs", response_model=list[DocumentEmbeddingRunRead])
def get_document_embedding_runs(
    document_id: int, session: Session = Depends(get_db)
) -> list[DocumentEmbeddingRun]:
    runs = list_document_embedding_runs(session, document_id)
    if runs is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge document not found",
        )
    return runs


@router.get("/{document_id}", response_model=KnowledgeDocumentRead)
def get_document_by_id(
    document_id: int, session: Session = Depends(get_db)
) -> KnowledgeDocument:
    document = get_document(session, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge document not found",
        )
    return document


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document_by_id(
    document_id: int,
    request: Request,
    session: Session = Depends(get_db),
) -> Response:
    try:
        deleted = delete_document(
            session,
            document_id,
            storage_directory=_storage_directory(request),
        )
    except OSError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Knowledge document storage could not be updated.",
        ) from error
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge document not found",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)