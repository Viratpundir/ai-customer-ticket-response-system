from collections.abc import Sequence
from hashlib import sha256
import math
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.core.config import Settings
from app.db.init_db import initialize_database
from app.db.session import create_database_engine, create_session_factory
from app.main import create_app
from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import (
    CurrentDocumentEmbedding,
    DocumentEmbeddingVersion,
)
from app.models.knowledge_document import KnowledgeDocument
from app.services.document_embeddings import _configuration_fingerprint
from app.services.ticket_retrieval import (
    TicketRetrievalEmbeddingCompatibilityError,
    TicketRetrievalEmbeddingError,
    TicketRetrievalIndexUnavailableError,
    retrieve_ticket_knowledge,
)
from app.services.vector_index import (
    VectorIndexUnavailableError,
    rebuild_local_index,
)


def normalized_vector(seed: float = 1.0) -> list[float]:
    values = [seed] + [((index + 1) * 0.001) for index in range(383)]
    magnitude = math.sqrt(sum(value * value for value in values))
    return [value / magnitude for value in values]


class FakeEmbeddingProvider:
    model_name = "test/all-MiniLM-L6-v2"
    model_revision = "test-revision"
    dimension = 384
    artifact_fingerprint = "a" * 64
    max_input_tokens = 256

    def __init__(self, vector: Sequence[float] | None = None) -> None:
        self.vector = list(vector) if vector is not None else normalized_vector()
        self.queries: list[str] = []

    def embed_chunks(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        window_overlap_tokens: int,
    ) -> list[list[float]]:
        self.queries.extend(texts)
        return [self.vector for _ in texts]


@pytest.fixture
def retrieval_env(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'retrieval_test.db'}",
        faiss_index_dir=tmp_path / "faiss",
        knowledge_storage_dir=tmp_path / "knowledge",
        rag_retrieval_candidate_limit=20,
    )
    engine = create_database_engine(settings.database_url)
    initialize_database(engine)
    factory = create_session_factory(engine)
    yield factory, settings, engine
    engine.dispose()


def add_source(
    session,
    settings: Settings,
    provider: FakeEmbeddingProvider,
    *,
    document_number: int = 1,
    chunk_index: int = 0,
    text: str = "VPN connection troubleshooting steps",
    document: KnowledgeDocument | None = None,
    status: str = "processed",
    vector: list[float] | None = None,
) -> tuple[KnowledgeDocument, DocumentChunk, DocumentEmbeddingVersion]:
    if document is None:
        document = KnowledgeDocument(
            document_name=f"guide-{document_number}.txt",
            original_filename=f"guide-{document_number}.txt",
            storage_path=f"/private/storage/guide-{document_number}.txt",
            file_type="txt",
            file_size=100,
            sha256_hash=f"{document_number:064x}",
            processing_status=status,
        )
        session.add(document)
        session.flush()

    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=chunk_index,
        chunk_text=text,
        page_number=chunk_index + 1,
        token_count=max(1, len(text.split())),
    )
    session.add(chunk)
    session.flush()
    config_fingerprint = _configuration_fingerprint(
        provider,
        batch_size=settings.embedding_batch_size,
        window_overlap_tokens=settings.embedding_window_overlap_tokens,
    )
    embedding = DocumentEmbeddingVersion(
        chunk_id=chunk.id,
        version_number=1,
        source_hash=sha256(text.encode("utf-8")).hexdigest(),
        model_name=provider.model_name,
        model_revision=provider.model_revision,
        config_fingerprint=config_fingerprint,
        dimension=384,
        vector_data=struct.pack("<384f", *(vector or normalized_vector())),
    )
    session.add(embedding)
    session.flush()
    session.add(
        CurrentDocumentEmbedding(chunk_id=chunk.id, embedding_id=embedding.id)
    )
    session.commit()
    return document, chunk, embedding


def make_hit(
    document: KnowledgeDocument,
    chunk: DocumentChunk,
    embedding: DocumentEmbeddingVersion,
    *,
    score: float = 0.8,
    generation_id: str = "generation-test",
) -> dict[str, object]:
    return {
        "chunk_id": chunk.id,
        "document_id": document.id,
        "chunk_text": "untrusted FAISS text",
        "page_number": 999,
        "chunk_index": 999,
        "similarity_score": score,
        "source_filename": "untrusted-path.txt",
        "embedding_version_id": embedding.id,
        "embedding_source_hash": embedding.source_hash,
        "embedding_config_fingerprint": embedding.config_fingerprint,
        "embedding_model_name": embedding.model_name,
        "faiss_generation_id": generation_id,
    }


def mock_search(monkeypatch, hits: list[dict[str, object]]) -> list[dict[str, object]]:
    captured: dict[str, object] = {}

    def search(*args: object, **kwargs: object) -> list[dict[str, object]]:
        captured.update(kwargs)
        return hits

    monkeypatch.setattr("app.services.ticket_retrieval.search_local_index", search)
    return captured  # type: ignore[return-value]


def test_query_is_embedded_and_valid_source_metadata_is_database_authoritative(
    retrieval_env, monkeypatch
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, embedding = add_source(session, settings, provider)
        mock_search(monkeypatch, [make_hit(document, chunk, embedding)])

        result = retrieve_ticket_knowledge(
            session, "  VPN error NET-104  ", provider, settings
        )

    assert provider.queries == ["  VPN error NET-104  "]
    assert result.assessment == "results_available"
    assert len(result.results) == 1
    source = result.results[0]
    assert source.chunk_id == chunk.id
    assert source.document_id == document.id
    assert source.document_filename == "guide-1.txt"
    assert source.page_number == 1
    assert source.chunk_index == 0
    assert source.chunk_text == "VPN connection troubleshooting steps"
    assert source.rank == 1
    assert source.embedding_version_id == embedding.id
    assert source.faiss_generation_id == "generation-test"
    assert "untrusted" not in source.document_filename
    assert not hasattr(source, "storage_path")
    assert result.relevance_assessed is False
    assert result.similarity_threshold_met is None


@pytest.mark.parametrize(
    "vector",
    [
        [1.0] * 383,
        [float("nan")] + [0.0] * 383,
        [2.0] + [0.0] * 383,
    ],
    ids=["wrong-dimension", "non-finite", "not-normalized"],
)
def test_invalid_query_vectors_are_rejected_before_faiss(
    retrieval_env, monkeypatch, vector: list[float]
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider(vector)
    search_called = False

    def fail_search(*args: object, **kwargs: object) -> list[dict[str, object]]:
        nonlocal search_called
        search_called = True
        return []

    monkeypatch.setattr("app.services.ticket_retrieval.search_local_index", fail_search)
    with factory() as session, pytest.raises(TicketRetrievalEmbeddingError):
        retrieve_ticket_knowledge(session, "VPN issue", provider, settings)

    assert search_called is False


def test_malformed_embedding_provider_output_is_rejected(retrieval_env) -> None:
    factory, settings, _ = retrieval_env

    class MalformedProvider(FakeEmbeddingProvider):
        def embed_chunks(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
            window_overlap_tokens: int,
        ) -> list[list[float]]:
            return None  # type: ignore[return-value]

    with factory() as session, pytest.raises(TicketRetrievalEmbeddingError):
        retrieve_ticket_knowledge(
            session, "VPN issue", MalformedProvider(), settings
        )


def test_deterministic_vector_integration_with_real_faiss(retrieval_env) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, embedding = add_source(
            session, settings, provider, vector=provider.vector
        )
        rebuilt = rebuild_local_index(
            session,
            index_directory=settings.faiss_index_dir,
            dimension=384,
            batch_size=settings.faiss_index_batch_size,
        )

    assert rebuilt["vector_count"] == 1
    with factory() as session:
        result = retrieve_ticket_knowledge(session, "VPN support", provider, settings)

    assert result.assessment == "results_available"
    assert result.faiss_generation_id == result.results[0].faiss_generation_id
    assert result.results[0].chunk_id == chunk.id
    assert result.results[0].document_id == document.id
    assert result.results[0].embedding_version_id == embedding.id
    assert result.results[0].similarity_score == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("delete_document", [False, True], ids=["chunk", "document"])
def test_deleted_chunk_or_document_is_rejected(
    retrieval_env, monkeypatch, delete_document: bool
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, embedding = add_source(session, settings, provider)
        hit = make_hit(document, chunk, embedding)
        if delete_document:
            session.execute(
                delete(KnowledgeDocument).where(KnowledgeDocument.id == document.id)
            )
        else:
            session.execute(delete(DocumentChunk).where(DocumentChunk.id == chunk.id))
        session.commit()
        mock_search(monkeypatch, [hit])

        result = retrieve_ticket_knowledge(session, "VPN issue", provider, settings)

    assert result.assessment == "no_eligible_chunks"
    assert result.results == []
    assert result.rejected_result_count == 1


def test_unprocessed_document_is_not_eligible(retrieval_env, monkeypatch) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, embedding = add_source(
            session, settings, provider, status="processing"
        )
        mock_search(monkeypatch, [make_hit(document, chunk, embedding)])

        result = retrieve_ticket_knowledge(session, "VPN issue", provider, settings)

    assert result.assessment == "no_eligible_chunks"
    assert result.results == []


def test_stale_current_embedding_pointer_is_rejected(retrieval_env, monkeypatch) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, old_embedding = add_source(session, settings, provider)
        new_embedding = DocumentEmbeddingVersion(
            chunk_id=chunk.id,
            version_number=2,
            source_hash=sha256(
                f"{old_embedding.source_hash}:new-version".encode("utf-8")
            ).hexdigest(),
            model_name=provider.model_name,
            model_revision=provider.model_revision,
            config_fingerprint=old_embedding.config_fingerprint,
            dimension=384,
            vector_data=old_embedding.vector_data,
        )
        session.add(new_embedding)
        session.flush()
        current = session.get(CurrentDocumentEmbedding, chunk.id)
        current.embedding_id = new_embedding.id
        session.commit()
        mock_search(monkeypatch, [make_hit(document, chunk, old_embedding)])

        result = retrieve_ticket_knowledge(session, "VPN issue", provider, settings)

    assert result.assessment == "no_eligible_chunks"
    assert result.results == []
    assert result.rejected_result_count == 1


def test_changed_chunk_text_invalidates_old_embedding(retrieval_env, monkeypatch) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, embedding = add_source(session, settings, provider)
        hit = make_hit(document, chunk, embedding)
        chunk.chunk_text = "Changed after embedding"
        session.commit()
        mock_search(monkeypatch, [hit])

        result = retrieve_ticket_knowledge(session, "VPN issue", provider, settings)

    assert result.assessment == "no_eligible_chunks"
    assert result.results == []


@pytest.mark.parametrize("message", ["manifest missing", "index is corrupt"])
def test_missing_or_corrupt_index_is_reported(
    retrieval_env, monkeypatch, message: str
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()

    def unavailable(*args: object, **kwargs: object) -> list[dict[str, object]]:
        raise VectorIndexUnavailableError(message)

    monkeypatch.setattr("app.services.ticket_retrieval.search_local_index", unavailable)
    with factory() as session, pytest.raises(
        TicketRetrievalIndexUnavailableError, match=message
    ):
        retrieve_ticket_knowledge(session, "VPN issue", provider, settings)


def test_empty_index_is_distinguished_from_no_eligible_chunks(
    retrieval_env, monkeypatch
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    mock_search(monkeypatch, [])
    monkeypatch.setattr(
        "app.services.ticket_retrieval.get_index_status",
        lambda *args: {
            "available": True,
            "vector_count": 0,
            "generation_id": "empty-generation",
            "error_message": None,
        },
    )

    with factory() as session:
        result = retrieve_ticket_knowledge(session, "VPN issue", provider, settings)

    assert result.assessment == "no_indexed_knowledge"
    assert result.indexed_vector_count == 0


def test_empty_results_with_nonempty_index_mean_no_eligible_chunks(
    retrieval_env, monkeypatch
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    mock_search(monkeypatch, [])
    monkeypatch.setattr(
        "app.services.ticket_retrieval.get_index_status",
        lambda *args: {
            "available": True,
            "vector_count": 8,
            "generation_id": "generation-old",
            "error_message": None,
        },
    )

    with factory() as session:
        result = retrieve_ticket_knowledge(session, "VPN issue", provider, settings)

    assert result.assessment == "no_eligible_chunks"
    assert result.indexed_vector_count == 8


def test_duplicate_chunks_document_cap_and_ranking_are_preserved(
    retrieval_env, monkeypatch
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, first_chunk, first_embedding = add_source(
            session, settings, provider, chunk_index=0, text="first chunk"
        )
        second_document, second_chunk, second_embedding = add_source(
            session,
            settings,
            provider,
            chunk_index=1,
            text="second chunk",
            document=document,
        )
        _, third_chunk, third_embedding = add_source(
            session,
            settings,
            provider,
            chunk_index=2,
            text="third chunk",
            document=document,
        )
        other_document, other_chunk, other_embedding = add_source(
            session,
            settings,
            provider,
            document_number=2,
            text="another document chunk",
        )
        hits = [
            make_hit(document, first_chunk, first_embedding, score=0.95),
            make_hit(document, first_chunk, first_embedding, score=0.94),
            make_hit(document, second_chunk, second_embedding, score=0.85),
            make_hit(document, third_chunk, third_embedding, score=0.75),
            make_hit(other_document, other_chunk, other_embedding, score=0.65),
        ]
        captured = mock_search(monkeypatch, hits)

        result = retrieve_ticket_knowledge(
            session, "VPN issue", provider, settings, top_k=3
        )

    assert captured["top_k"] == settings.rag_retrieval_candidate_limit
    assert [source.chunk_id for source in result.results] == [
        first_chunk.id,
        second_chunk.id,
        other_chunk.id,
    ]
    assert [source.rank for source in result.results] == [1, 2, 3]
    assert result.results[0].similarity_score > result.results[1].similarity_score
    assert third_chunk.id not in [source.chunk_id for source in result.results]


def test_top_k_limits_and_threshold_assessment(retrieval_env, monkeypatch) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, embedding = add_source(session, settings, provider)
        mock_search(monkeypatch, [make_hit(document, chunk, embedding, score=0.4)])
        with pytest.raises(ValueError, match="top_k"):
            retrieve_ticket_knowledge(session, "VPN issue", provider, settings, top_k=11)

        settings.rag_retrieval_min_similarity = 0.7
        result = retrieve_ticket_knowledge(session, "VPN issue", provider, settings)

    assert result.assessment == "insufficient_evidence"
    assert result.relevance_assessed is True
    assert result.similarity_threshold_met is False
    assert result.results == []
    assert len(result.raw_candidates) == 1
    assert result.threshold_rejected_count == 1


def test_candidate_threshold_is_inclusive_and_preserves_original_rank(
    retrieval_env, monkeypatch
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    settings.rag_retrieval_default_top_k = 3
    settings.rag_retrieval_min_similarity = 0.7
    with factory() as session:
        high_document, high_chunk, high_embedding = add_source(
            session, settings, provider, document_number=1, text="high candidate"
        )
        boundary_document, boundary_chunk, boundary_embedding = add_source(
            session, settings, provider, document_number=2, text="boundary candidate"
        )
        low_document, low_chunk, low_embedding = add_source(
            session, settings, provider, document_number=3, text="low candidate"
        )
        mock_search(
            monkeypatch,
            [
                make_hit(high_document, high_chunk, high_embedding, score=0.9),
                make_hit(boundary_document, boundary_chunk, boundary_embedding, score=0.7),
                make_hit(low_document, low_chunk, low_embedding, score=0.699),
            ],
        )

        result = retrieve_ticket_knowledge(
            session, "candidate query", provider, settings, top_k=3
        )

    assert [item.chunk_id for item in result.raw_candidates] == [
        high_chunk.id,
        boundary_chunk.id,
        low_chunk.id,
    ]
    assert [item.chunk_id for item in result.results] == [
        high_chunk.id,
        boundary_chunk.id,
    ]
    assert [item.rank for item in result.results] == [1, 2]
    assert result.results[1].similarity_score == 0.7
    assert result.threshold_rejected_count == 1
    assert result.assessment == "results_available"
    assert result.similarity_threshold_met is True


def test_unset_threshold_accepts_candidates_but_marks_relevance_unassessed(
    retrieval_env, monkeypatch
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    settings.rag_retrieval_min_similarity = None
    with factory() as session:
        document, chunk, embedding = add_source(session, settings, provider)
        mock_search(monkeypatch, [make_hit(document, chunk, embedding, score=0.2)])

        result = retrieve_ticket_knowledge(session, "unassessed query", provider, settings)

    assert result.results == result.raw_candidates
    assert len(result.results) == 1
    assert result.threshold_rejected_count == 0
    assert result.relevance_assessed is False
    assert result.similarity_threshold_met is None
    assert result.assessment == "results_available"


def test_invalid_candidate_scores_are_rejected_before_results(retrieval_env, monkeypatch) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, embedding = add_source(session, settings, provider)
        mock_search(
            monkeypatch,
            [
                make_hit(document, chunk, embedding, score=float("nan")),
                make_hit(document, chunk, embedding, score=1.5),
            ],
        )

        result = retrieve_ticket_knowledge(session, "invalid scores", provider, settings)

    assert result.results == []
    assert result.raw_candidates == []
    assert result.rejected_result_count == 2
    assert result.assessment == "no_eligible_chunks"


def test_minimum_accepted_sources_marks_nonempty_evidence_partial(
    retrieval_env, monkeypatch
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    settings.rag_retrieval_default_top_k = 2
    settings.rag_retrieval_min_similarity = 0.5
    settings.rag_retrieval_min_accepted_sources = 2
    with factory() as session:
        document, first_chunk, first_embedding = add_source(
            session, settings, provider, document_number=1, chunk_index=0, text="accepted"
        )
        second_document, second_chunk, second_embedding = add_source(
            session,
            settings,
            provider,
            document_number=2,
            chunk_index=0,
            text="rejected",
        )
        mock_search(
            monkeypatch,
            [
                make_hit(document, first_chunk, first_embedding, score=0.8),
                make_hit(second_document, second_chunk, second_embedding, score=0.4),
            ],
        )

        result = retrieve_ticket_knowledge(
            session, "partial evidence query", provider, settings, top_k=2
        )

    assert [item.chunk_id for item in result.results] == [first_chunk.id]
    assert len(result.raw_candidates) == 2
    assert result.threshold_rejected_count == 1
    assert result.assessment == "partial"


def test_query_embedding_configuration_must_match_indexed_vectors(
    retrieval_env, monkeypatch
) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session:
        document, chunk, embedding = add_source(session, settings, provider)
        mock_search(monkeypatch, [make_hit(document, chunk, embedding)])
        settings.embedding_window_overlap_tokens += 1

        with pytest.raises(TicketRetrievalEmbeddingCompatibilityError):
            retrieve_ticket_knowledge(session, "VPN issue", provider, settings)


def test_invalid_top_k_is_rejected(retrieval_env) -> None:
    factory, settings, _ = retrieval_env
    provider = FakeEmbeddingProvider()
    with factory() as session, pytest.raises(ValueError, match="top_k"):
        retrieve_ticket_knowledge(session, "VPN issue", provider, settings, top_k=0)


def test_application_startup_does_not_load_embedding_model(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'startup_test.db'}",
        faiss_index_dir=tmp_path / "faiss",
        knowledge_storage_dir=tmp_path / "knowledge",
    )

    with TestClient(create_app(settings)) as client:
        assert client.app.state.embedding_provider._model is None


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_text_search_uses_local_index_and_respects_configured_threshold(
    tmp_path: Path, threshold: float | None
) -> None:
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'search.db'}", knowledge_storage_dir=tmp_path / "knowledge", faiss_index_dir=tmp_path / "faiss", rag_retrieval_min_similarity=threshold)
    app = create_app(settings)
    provider = FakeEmbeddingProvider()
    app.state.embedding_provider = provider
    with TestClient(app) as client:
        with app.state.session_factory() as session:
            document, chunk, _ = add_source(session, settings, provider)
            rebuild_local_index(session, index_directory=settings.faiss_index_dir, dimension=384, batch_size=4)
            document_id, chunk_id = document.id, chunk.id
        response = client.post("/api/knowledge/search/text", json={"query": "VPN connection help", "top_k": 3})
        assert response.status_code == 200
        payload = response.json()
        assert payload["assessment"] == "results_available"
        assert payload["relevance_assessed"] is (threshold is not None)
        assert payload["similarity_threshold"] == threshold
        assert payload["results"][0]["document_id"] == document_id
        assert payload["results"][0]["chunk_id"] == chunk_id
        assert payload["results"][0]["document_filename"] == "guide-1.txt"
        assert payload["results"][0]["chunk_text"] == "VPN connection troubleshooting steps"
        assert payload["raw_candidates"] == payload["results"]
        assert payload["accepted_evidence"] == (payload["results"] if threshold is not None else [])
        assert payload["evidence_sufficient"] is (threshold is not None)
        assert "embedding_version_id" not in payload["raw_candidates"][0]
        assert "storage_path" not in response.text
        provider.vector = [-value for value in provider.vector]
        unrelated = client.post("/api/knowledge/search/text", json={"query": "Unrelated synthetic question", "top_k": 3})
        assert unrelated.status_code == 200
        rejected = unrelated.json()
        assert rejected["assessment"] == ("insufficient_evidence" if threshold is not None else "results_available")
        assert len(rejected["results"]) == (0 if threshold is not None else 1)
        assert rejected["threshold_rejected_count"] == (1 if threshold is not None else 0)
        assert len(rejected["raw_candidates"]) == 1
        assert rejected["accepted_evidence"] == []
        assert rejected["evidence_sufficient"] is False
        if threshold is not None:
            provider.vector = [-value for value in provider.vector]
            settings.rag_retrieval_min_accepted_sources = 2
            partial = client.post("/api/knowledge/search/text", json={"query": "VPN", "top_k": 3}).json()
            assert partial["assessment"] == "partial"
            assert len(partial["accepted_evidence"]) == 1
            assert partial["evidence_sufficient"] is False


def test_text_search_validates_input_and_sanitizes_service_failures(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'search.db'}", knowledge_storage_dir=tmp_path / "knowledge", faiss_index_dir=tmp_path / "faiss", rag_retrieval_default_top_k=3, rag_retrieval_max_top_k=3)
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/api/knowledge/search/config").json() == {
            "max_query_chars": settings.ticket_retrieval_query_max_chars,
            "default_top_k": 3, "max_top_k": 3, "similarity_threshold": None,
            "production_similarity_threshold": None,
            "execution_mode": {
                "mode": "standard", "profile": None, "ollama_model": "llama3.2:3b",
                "corpus_sha256": None, "notice": None,
            },
        }
        assert client.post("/api/knowledge/search/text", json={"query": "   "}).status_code == 422
        assert client.post("/api/knowledge/search/text", json={"query": "test", "top_k": 11}).status_code == 422
        assert client.post("/api/knowledge/search/text", json={"query": "test", "top_k": 4}).status_code == 422
        assert client.post("/api/knowledge/search/text", json={"query": "test", "threshold": 0.2}).status_code == 422

        def unavailable(*_args, **_kwargs):
            raise TicketRetrievalIndexUnavailableError("private storage path")

        monkeypatch.setattr("app.api.routes.vector_search.retrieve_ticket_knowledge", unavailable)
        response = client.post("/api/knowledge/search/text", json={"query": "test"})
        assert response.status_code == 503
        assert "private storage path" not in response.text