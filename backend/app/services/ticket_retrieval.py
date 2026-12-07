from collections.abc import Sequence
from hashlib import sha256
import math
from time import perf_counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import (
    CurrentDocumentEmbedding,
    DocumentEmbeddingVersion,
)
from app.models.knowledge_document import KnowledgeDocument
from app.schemas.rag import TicketRAGRetrievedSource, TicketRAGRetrievalRead
from app.services.document_embeddings import _configuration_fingerprint
from app.services.embedding_provider import EmbeddingError, EmbeddingProvider
from app.services.rag_demo import retrieval_threshold, validate_demo_corpus
from app.services.vector_index import (
    EMBEDDING_DIMENSION,
    InvalidQueryVectorError,
    VectorIndexUnavailableError,
    get_index_status,
    search_local_index,
    validate_query_vector,
)

MAX_CHUNKS_PER_DOCUMENT = 2


class TicketRetrievalError(Exception):
    pass


class TicketRetrievalEmbeddingError(TicketRetrievalError):
    pass


class TicketRetrievalIndexUnavailableError(TicketRetrievalError):
    pass


class TicketRetrievalEmbeddingCompatibilityError(TicketRetrievalError):
    pass


def _empty_result(
    *,
    assessment: str,
    top_k: int,
    candidate_limit: int,
    indexed_vector_count: int | None = None,
    faiss_generation_id: str | None = None,
    rejected_result_count: int = 0,
    threshold_rejected_count: int = 0,
    raw_candidates: list[TicketRAGRetrievedSource] | None = None,
    similarity_threshold: float | None = None,
    embedding_duration_ms: int = 0,
    retrieval_duration_ms: int = 0,
) -> TicketRAGRetrievalRead:
    return TicketRAGRetrievalRead(
        assessment=assessment,
        top_k=top_k,
        candidate_limit=candidate_limit,
        indexed_vector_count=indexed_vector_count,
        faiss_generation_id=faiss_generation_id,
        rejected_result_count=rejected_result_count,
        threshold_rejected_count=threshold_rejected_count,
        raw_candidates=raw_candidates or [],
        similarity_threshold=similarity_threshold,
        embedding_duration_ms=embedding_duration_ms,
        retrieval_duration_ms=retrieval_duration_ms,
    )


def _get_authoritative_source(
    session: Session, hit: dict[str, object]
) -> tuple[DocumentChunk, KnowledgeDocument, DocumentEmbeddingVersion] | None:
    chunk_id = hit.get("chunk_id")
    embedding_version_id = hit.get("embedding_version_id")
    if (
        not isinstance(chunk_id, int)
        or isinstance(chunk_id, bool)
        or chunk_id < 1
        or not isinstance(embedding_version_id, int)
        or isinstance(embedding_version_id, bool)
        or embedding_version_id < 1
    ):
        return None

    row = session.execute(
        select(
            DocumentChunk,
            KnowledgeDocument,
            CurrentDocumentEmbedding,
            DocumentEmbeddingVersion,
        )
        .join(KnowledgeDocument, KnowledgeDocument.id == DocumentChunk.document_id)
        .join(
            CurrentDocumentEmbedding,
            CurrentDocumentEmbedding.chunk_id == DocumentChunk.id,
        )
        .join(
            DocumentEmbeddingVersion,
            DocumentEmbeddingVersion.id == CurrentDocumentEmbedding.embedding_id,
        )
        .where(DocumentChunk.id == chunk_id)
    ).one_or_none()
    if row is None:
        return None

    chunk, document, current, embedding = row
    document_id = hit.get("document_id")
    if (
        not isinstance(document_id, int)
        or isinstance(document_id, bool)
        or chunk.document_id != document_id
        or current.chunk_id != chunk.id
        or current.embedding_id != embedding_version_id
        or embedding.id != embedding_version_id
        or embedding.chunk_id != chunk.id
        or embedding.dimension != EMBEDDING_DIMENSION
        or document.processing_status != "processed"
    ):
        return None

    source_hash = sha256(chunk.chunk_text.encode("utf-8")).hexdigest()
    if (
        embedding.source_hash != source_hash
        or hit.get("embedding_source_hash") != embedding.source_hash
        or hit.get("embedding_config_fingerprint") != embedding.config_fingerprint
        or hit.get("embedding_model_name") != embedding.model_name
    ):
        return None
    return chunk, document, embedding


def retrieve_ticket_knowledge(
    session: Session,
    query: str,
    provider: EmbeddingProvider,
    settings: Settings,
    *,
    top_k: int | None = None,
) -> TicketRAGRetrievalRead:
    """Embed a constructed ticket query and return eligible, ranked sources.

    This function never synchronizes or rebuilds the FAISS index. The index must
    already exist and be valid; returned mapping metadata is checked against the
    current embedding pointers and document/chunk records before inclusion.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty retrieval query is required.")
    if len(query) > settings.ticket_retrieval_query_max_chars:
        raise ValueError("Retrieval query exceeds the configured character limit.")
    if settings.embedding_expected_dimension != EMBEDDING_DIMENSION:
        raise TicketRetrievalEmbeddingError(
            f"Retrieval requires {EMBEDDING_DIMENSION}-dimensional embeddings."
        )

    requested_top_k = (
        settings.rag_retrieval_default_top_k if top_k is None else top_k
    )
    if (
        not isinstance(requested_top_k, int)
        or isinstance(requested_top_k, bool)
        or requested_top_k < 1
        or requested_top_k > settings.rag_retrieval_max_top_k
    ):
        raise ValueError(
            f"top_k must be between 1 and {settings.rag_retrieval_max_top_k}."
        )
    candidate_limit = settings.rag_retrieval_candidate_limit
    validate_demo_corpus(session, settings)
    similarity_threshold = retrieval_threshold(settings)
    relevance_assessed = similarity_threshold is not None

    embedding_started = perf_counter()
    try:
        vectors = provider.embed_chunks(
            [query],
            batch_size=settings.embedding_batch_size,
            window_overlap_tokens=settings.embedding_window_overlap_tokens,
        )
    except EmbeddingError as error:
        raise TicketRetrievalEmbeddingError(str(error)) from error
    embedding_duration_ms = round((perf_counter() - embedding_started) * 1000)
    if (
        not isinstance(vectors, Sequence)
        or isinstance(vectors, (str, bytes))
        or len(vectors) != 1
        or not isinstance(vectors[0], Sequence)
    ):
        raise TicketRetrievalEmbeddingError(
            "Embedding provider must return exactly one query vector."
        )

    try:
        query_vector = validate_query_vector(vectors[0]).tolist()
        query_config_fingerprint = _configuration_fingerprint(
            provider,
            batch_size=settings.embedding_batch_size,
            window_overlap_tokens=settings.embedding_window_overlap_tokens,
        )
    except (InvalidQueryVectorError, TypeError, ValueError, OverflowError) as error:
        raise TicketRetrievalEmbeddingError(str(error)) from error
    except EmbeddingError as error:
        raise TicketRetrievalEmbeddingError(str(error)) from error

    retrieval_started = perf_counter()
    try:
        hits = search_local_index(
            session,
            index_directory=settings.faiss_index_dir,
            dimension=EMBEDDING_DIMENSION,
            query_vector=query_vector,
            top_k=candidate_limit,
            document_id=None,
        )
    except InvalidQueryVectorError as error:
        raise TicketRetrievalEmbeddingError(str(error)) from error
    except VectorIndexUnavailableError as error:
        raise TicketRetrievalIndexUnavailableError(str(error)) from error

    if not hits:
        index_status = get_index_status(
            settings.faiss_index_dir, EMBEDDING_DIMENSION
        )
        if not index_status["available"]:
            raise TicketRetrievalIndexUnavailableError(
                index_status["error_message"] or "FAISS index is unavailable."
            )
        vector_count = int(index_status["vector_count"])
        assessment = "no_indexed_knowledge" if vector_count == 0 else "no_eligible_chunks"
        return _empty_result(
            assessment=assessment,
            top_k=requested_top_k,
            candidate_limit=candidate_limit,
            indexed_vector_count=vector_count,
            faiss_generation_id=index_status["generation_id"],
            similarity_threshold=similarity_threshold,
            embedding_duration_ms=embedding_duration_ms,
            retrieval_duration_ms=round((perf_counter() - retrieval_started) * 1000),
        )

    generation_id = hits[0].get("faiss_generation_id")
    generation_id = generation_id if isinstance(generation_id, str) else None
    eligible: list[tuple[dict[str, object], DocumentChunk, KnowledgeDocument]] = []
    rejected_result_count = 0
    seen_chunks: set[int] = set()

    for hit in hits:
        if (
            generation_id is None
            or hit.get("faiss_generation_id") != generation_id
        ):
            rejected_result_count += 1
            continue
        score = hit.get("similarity_score")
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or score < -1.01
            or score > 1.01
        ):
            rejected_result_count += 1
            continue

        source = _get_authoritative_source(session, hit)
        if source is None:
            rejected_result_count += 1
            continue
        chunk, document, embedding = source
        if embedding.config_fingerprint != query_config_fingerprint:
            raise TicketRetrievalEmbeddingCompatibilityError(
                "Query embedding configuration does not match the indexed source embeddings."
            )
        if chunk.id in seen_chunks:
            continue
        seen_chunks.add(chunk.id)
        eligible.append((hit, chunk, document))

    selected: list[tuple[dict[str, object], DocumentChunk, KnowledgeDocument]] = []
    document_counts: dict[int, int] = {}
    for item in eligible:
        hit, chunk, document = item
        count = document_counts.get(document.id, 0)
        if count >= MAX_CHUNKS_PER_DOCUMENT:
            continue
        selected.append(item)
        document_counts[document.id] = count + 1

    selected = selected[:requested_top_k]
    if not selected:
        return _empty_result(
            assessment="no_eligible_chunks",
            top_k=requested_top_k,
            candidate_limit=candidate_limit,
            faiss_generation_id=generation_id,
            rejected_result_count=rejected_result_count,
            similarity_threshold=similarity_threshold,
            embedding_duration_ms=embedding_duration_ms,
            retrieval_duration_ms=round((perf_counter() - retrieval_started) * 1000),
        )

    raw_candidates = [
        TicketRAGRetrievedSource(
            chunk_id=chunk.id,
            document_id=document.id,
            document_filename=document.original_filename,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            chunk_text=chunk.chunk_text,
            rank=rank,
            similarity_score=float(hit["similarity_score"]),
            embedding_version_id=int(hit["embedding_version_id"]),
            faiss_generation_id=generation_id,
        )
        for rank, (hit, chunk, document) in enumerate(selected, start=1)
    ]

    if similarity_threshold is None:
        results = raw_candidates
        threshold_met = None
        threshold_rejected_count = 0
        assessment = "results_available"
    else:
        results = [
            candidate
            for candidate in raw_candidates
            if candidate.similarity_score >= similarity_threshold
        ]
        threshold_met = bool(results)
        threshold_rejected_count = len(raw_candidates) - len(results)
        if not results:
            assessment = "insufficient_evidence"
        elif len(results) < settings.rag_retrieval_min_accepted_sources:
            assessment = "partial"
        else:
            assessment = "results_available"
    return TicketRAGRetrievalRead(
        assessment=assessment,
        results=results,
        raw_candidates=raw_candidates,
        top_k=requested_top_k,
        candidate_limit=candidate_limit,
        faiss_generation_id=generation_id,
        rejected_result_count=rejected_result_count,
        threshold_rejected_count=threshold_rejected_count,
        similarity_threshold=similarity_threshold,
        relevance_assessed=relevance_assessed,
        similarity_threshold_met=threshold_met,
        embedding_duration_ms=embedding_duration_ms,
        retrieval_duration_ms=round((perf_counter() - retrieval_started) * 1000),
    )