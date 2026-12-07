import hashlib
import json
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import (
    CurrentDocumentEmbedding,
    DocumentEmbeddingRun,
    DocumentEmbeddingVersion,
)
from app.models.knowledge_document import KnowledgeDocument
from app.models.ticket import utc_now
from app.schemas.document_embedding import (
    DocumentEmbeddingMetadata,
    DocumentEmbeddingsRead,
)
from app.services.embedding_provider import (
    EmbeddingInferenceError,
    EmbeddingProvider,
    normalize_vector,
    pack_vector,
)


def _configuration_fingerprint(
    provider: EmbeddingProvider, *, batch_size: int, window_overlap_tokens: int
) -> str:
    configuration = {
        "model_name": provider.model_name,
        "model_revision": provider.model_revision,
        "artifact_fingerprint": provider.artifact_fingerprint,
        "dimension": provider.dimension,
        "max_input_tokens": provider.max_input_tokens,
        "batch_size": batch_size,
        "window_overlap_tokens": window_overlap_tokens,
        "normalization": "l2-after-window-mean-float32",
    }
    payload = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _update_current_pointer(
    session: Session, chunk_id: int, embedding_id: int
) -> None:
    current = session.get(CurrentDocumentEmbedding, chunk_id)
    if current is None:
        session.add(
            CurrentDocumentEmbedding(chunk_id=chunk_id, embedding_id=embedding_id)
        )
    elif current.embedding_id != embedding_id:
        current.embedding_id = embedding_id
        current.updated_at = utc_now()


def _new_version_number(session: Session, chunk_id: int) -> int:
    highest = session.scalar(
        select(func.max(DocumentEmbeddingVersion.version_number)).where(
            DocumentEmbeddingVersion.chunk_id == chunk_id
        )
    )
    return (highest or 0) + 1


def _record_failure(
    session: Session, run_id: int, error: Exception
) -> DocumentEmbeddingRun:
    session.rollback()
    run = session.get(DocumentEmbeddingRun, run_id)
    if run is None:
        raise RuntimeError("Embedding run disappeared before failure could be recorded.") from error
    run.status = "failed"
    run.error_message = str(error)[:2000] or "Embedding run failed."
    run.completed_at = utc_now()
    try:
        session.commit()
        session.refresh(run)
    except Exception:
        session.rollback()
        raise
    return run


def embed_document_chunks(
    session: Session,
    document_id: int,
    provider: EmbeddingProvider,
    *,
    expected_dimension: int,
    batch_size: int,
    window_overlap_tokens: int,
) -> DocumentEmbeddingRun | None:
    document = session.get(KnowledgeDocument, document_id)
    if document is None:
        return None

    requested_config = {
        "model_name": provider.model_name,
        "model_revision": provider.model_revision,
        "expected_dimension": expected_dimension,
        "batch_size": batch_size,
        "window_overlap_tokens": window_overlap_tokens,
    }
    requested_payload = json.dumps(requested_config, sort_keys=True, separators=(",", ":"))
    run = DocumentEmbeddingRun(
        document_id=document_id,
        model_name=provider.model_name,
        model_revision=provider.model_revision,
        config_fingerprint=hashlib.sha256(requested_payload.encode("utf-8")).hexdigest(),
        dimension=expected_dimension,
        batch_size=batch_size,
        status="processing",
    )
    session.add(run)
    try:
        session.commit()
        session.refresh(run)
    except Exception:
        session.rollback()
        raise
    run_id = run.id

    try:
        if batch_size < 1:
            raise EmbeddingInferenceError("Embedding batch size must be at least one.")
        if window_overlap_tokens < 0:
            raise EmbeddingInferenceError("Window overlap cannot be negative.")

        run.config_fingerprint = _configuration_fingerprint(
            provider,
            batch_size=batch_size,
            window_overlap_tokens=window_overlap_tokens,
        )
        run.dimension = provider.dimension
        if provider.dimension != expected_dimension:
            raise EmbeddingInferenceError(
                f"Model returned dimension {provider.dimension}; expected {expected_dimension}."
            )

        chunks_total = session.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
        ) or 0
        run.chunks_total = chunks_total
        session.commit()

        if chunks_total == 0:
            raise EmbeddingInferenceError("The document has no persisted chunks to embed.")

        for offset in range(0, chunks_total, batch_size):
            chunk_batch = list(
                session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == document_id)
                    .order_by(DocumentChunk.chunk_index.asc())
                    .offset(offset)
                    .limit(batch_size)
                ).all()
            )
            if not chunk_batch:
                break
            source_hashes = [
                hashlib.sha256(chunk.chunk_text.encode("utf-8")).hexdigest()
                for chunk in chunk_batch
            ]
            existing_versions: list[DocumentEmbeddingVersion | None] = []
            to_embed: list[tuple[int, DocumentChunk]] = []

            for batch_index, (chunk, source_hash) in enumerate(
                zip(chunk_batch, source_hashes, strict=True)
            ):
                existing = session.scalar(
                    select(DocumentEmbeddingVersion).where(
                        DocumentEmbeddingVersion.chunk_id == chunk.id,
                        DocumentEmbeddingVersion.source_hash == source_hash,
                        DocumentEmbeddingVersion.config_fingerprint
                        == run.config_fingerprint,
                    )
                )
                existing_versions.append(existing)
                if existing is None:
                    to_embed.append((batch_index, chunk))

            new_vectors: dict[int, list[float]] = {}
            if to_embed:
                vectors = provider.embed_chunks(
                    [chunk.chunk_text for _, chunk in to_embed],
                    batch_size=batch_size,
                    window_overlap_tokens=window_overlap_tokens,
                )
                if len(vectors) != len(to_embed):
                    raise EmbeddingInferenceError(
                        "Embedding provider returned an unexpected number of vectors."
                    )
                for (batch_index, _), vector in zip(to_embed, vectors, strict=True):
                    new_vectors[batch_index] = normalize_vector(
                        vector, expected_dimension
                    )

            for batch_index, (chunk, source_hash) in enumerate(
                zip(chunk_batch, source_hashes, strict=True)
            ):
                version = existing_versions[batch_index]
                if version is None:
                    vector = new_vectors[batch_index]
                    version = DocumentEmbeddingVersion(
                        chunk_id=chunk.id,
                        version_number=_new_version_number(session, chunk.id),
                        source_hash=source_hash,
                        model_name=provider.model_name,
                        model_revision=provider.model_revision,
                        config_fingerprint=run.config_fingerprint,
                        dimension=expected_dimension,
                        vector_data=pack_vector(vector),
                    )
                    session.add(version)
                    session.flush()
                _update_current_pointer(session, chunk.id, version.id)

            run.chunks_processed += len(chunk_batch)
            session.commit()

        run.status = "completed"
        run.error_message = None
        run.completed_at = utc_now()
        session.commit()
        session.refresh(run)
        return run
    except Exception as error:
        return _record_failure(session, run_id, error)


def list_document_embedding_metadata(
    session: Session, document_id: int
) -> DocumentEmbeddingsRead | None:
    document = session.get(KnowledgeDocument, document_id)
    if document is None:
        return None

    rows = session.execute(
        select(DocumentChunk, DocumentEmbeddingVersion, CurrentDocumentEmbedding.chunk_id)
        .join(
            DocumentEmbeddingVersion,
            DocumentEmbeddingVersion.chunk_id == DocumentChunk.id,
        )
        .outerjoin(
            CurrentDocumentEmbedding,
            CurrentDocumentEmbedding.embedding_id == DocumentEmbeddingVersion.id,
        )
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index.asc(), DocumentEmbeddingVersion.version_number.asc())
    ).all()
    embeddings = [
        DocumentEmbeddingMetadata(
            chunk_id=chunk.id,
            version_id=embedding.id,
            version_number=embedding.version_number,
            source_hash=embedding.source_hash,
            model_name=embedding.model_name,
            model_revision=embedding.model_revision,
            config_fingerprint=embedding.config_fingerprint,
            dimension=embedding.dimension,
            is_current=current_chunk_id is not None,
            created_at=embedding.created_at,
        )
        for chunk, embedding, current_chunk_id in rows
    ]
    return DocumentEmbeddingsRead(document_id=document_id, embeddings=embeddings)


def list_document_embedding_runs(
    session: Session, document_id: int
) -> list[DocumentEmbeddingRun] | None:
    if session.get(KnowledgeDocument, document_id) is None:
        return None
    return list(
        session.scalars(
            select(DocumentEmbeddingRun)
            .where(DocumentEmbeddingRun.document_id == document_id)
            .order_by(DocumentEmbeddingRun.started_at.desc(), DocumentEmbeddingRun.id.desc())
        ).all()
    )