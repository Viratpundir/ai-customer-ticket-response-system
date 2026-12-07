from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.rag_demo import RAGDemoError, execution_mode, retrieval_threshold
from app.schemas.vector_search import (
    VectorIndexOperation,
    VectorIndexStatus,
    TextKnowledgeSearchRequest,
    TextKnowledgeSearchConfiguration,
    TextKnowledgeSearchResponse,
    TextKnowledgeSearchResult,
    VectorSearchRequest,
    VectorSearchResponse,
)
from app.services.vector_index import (
    InvalidQueryVectorError,
    VectorIndexUnavailableError,
    get_index_status,
    rebuild_local_index,
    search_local_index,
    sync_local_index,
)
from app.services.ticket_retrieval import (
    TicketRetrievalEmbeddingCompatibilityError,
    TicketRetrievalEmbeddingError,
    TicketRetrievalIndexUnavailableError,
    retrieve_ticket_knowledge,
)

router = APIRouter(tags=["knowledge vector search"])


@router.post("/knowledge/index/rebuild", response_model=VectorIndexOperation)
def rebuild_vector_index(
    request: Request,
    session: Session = Depends(get_db),
) -> VectorIndexOperation:
    settings = request.app.state.settings
    try:
        result = rebuild_local_index(
            session,
            index_directory=settings.faiss_index_dir,
            dimension=settings.embedding_expected_dimension,
            batch_size=settings.faiss_index_batch_size,
        )
    except VectorIndexUnavailableError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
    return VectorIndexOperation(**result)


@router.post("/knowledge/index/sync", response_model=VectorIndexOperation)
def sync_vector_index(
    request: Request,
    session: Session = Depends(get_db),
) -> VectorIndexOperation:
    settings = request.app.state.settings
    try:
        result = sync_local_index(
            session,
            index_directory=settings.faiss_index_dir,
            dimension=settings.embedding_expected_dimension,
            batch_size=settings.faiss_index_batch_size,
        )
    except VectorIndexUnavailableError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
    return VectorIndexOperation(**result)


@router.get("/knowledge/index/status", response_model=VectorIndexStatus)
def vector_index_status(request: Request) -> VectorIndexStatus:
    settings = request.app.state.settings
    status_payload = get_index_status(
        settings.faiss_index_dir,
        settings.embedding_expected_dimension,
    )
    return VectorIndexStatus(**status_payload)


@router.post("/knowledge/search", response_model=VectorSearchResponse)
def vector_search(
    request: Request,
    search_request: VectorSearchRequest,
    session: Session = Depends(get_db),
) -> VectorSearchResponse:
    settings = request.app.state.settings
    requested_top_k = (
        search_request.top_k
        if search_request.top_k is not None
        else settings.faiss_search_default_top_k
    )
    top_k = min(requested_top_k, settings.faiss_search_max_top_k)
    try:
        results = search_local_index(
            session,
            index_directory=settings.faiss_index_dir,
            dimension=settings.embedding_expected_dimension,
            query_vector=search_request.query_vector,
            top_k=top_k,
            document_id=search_request.document_id,
        )
    except InvalidQueryVectorError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error
    except VectorIndexUnavailableError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
    return VectorSearchResponse(results=results)


@router.post("/knowledge/search/text", response_model=TextKnowledgeSearchResponse)
def text_knowledge_search(
    search_request: TextKnowledgeSearchRequest,
    request: Request,
    session: Session = Depends(get_db),
) -> TextKnowledgeSearchResponse:
    try:
        result = retrieve_ticket_knowledge(
            session,
            search_request.query,
            request.app.state.embedding_provider,
            request.app.state.settings,
            top_k=search_request.top_k,
        )
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid search query or result limit.") from error
    except RAGDemoError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (TicketRetrievalEmbeddingCompatibilityError, TicketRetrievalEmbeddingError, TicketRetrievalIndexUnavailableError) as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Local embedding or knowledge index is unavailable or incompatible.") from error
    return TextKnowledgeSearchResponse(
        assessment=result.assessment,
        relevance_assessed=result.relevance_assessed,
        abstention_reason=result.abstention_reason,
        similarity_threshold=result.similarity_threshold,
        similarity_threshold_met=result.similarity_threshold_met,
        threshold_rejected_count=result.threshold_rejected_count,
        results=[TextKnowledgeSearchResult.model_validate(source.model_dump()) for source in result.results],
        raw_candidates=[
            TextKnowledgeSearchResult.model_validate(source.model_dump())
            for source in result.raw_candidates
        ],
        accepted_evidence=[
            TextKnowledgeSearchResult.model_validate(source.model_dump())
            for source in result.accepted_evidence
        ],
        evidence_sufficient=result.evidence_sufficient,
    )


@router.get("/knowledge/search/config", response_model=TextKnowledgeSearchConfiguration)
def text_knowledge_search_configuration(request: Request) -> TextKnowledgeSearchConfiguration:
    settings = request.app.state.settings
    return TextKnowledgeSearchConfiguration(
        execution_mode=execution_mode(settings),
        production_similarity_threshold=settings.rag_retrieval_min_similarity,
        max_query_chars=settings.ticket_retrieval_query_max_chars,
        default_top_k=settings.rag_retrieval_default_top_k,
        max_top_k=settings.rag_retrieval_max_top_k,
        similarity_threshold=retrieval_threshold(settings),
    )
