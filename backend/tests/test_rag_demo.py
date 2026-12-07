from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.db.init_db import initialize_database
from app.db.session import create_database_engine, create_session_factory
from app.main import create_app
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.services.document_processing import process_document
from app.services.embedding_provider import EmbeddingModelUnavailableError
from app.services.knowledge_documents import upload_document
from app.services.ollama_client import OllamaUnavailableError
from app.services.rag_demo import (
    DEMO_DOCUMENTS, DEMO_EMBEDDING_ARTIFACT, DEMO_THRESHOLD, RAGDemoError,
    execution_mode, retrieval_threshold, validate_demo_corpus,
)


@pytest.fixture
def demo_corpus(tmp_path):
    database = tmp_path / "demo.db"
    base = Settings(
        _env_file=None, database_url="sqlite:///" + database.as_posix(),
        knowledge_storage_dir=tmp_path / "knowledge", faiss_index_dir=tmp_path / "faiss",
    )
    engine = create_database_engine(base.database_url)
    initialize_database(engine)
    factory = create_session_factory(engine)
    samples = Path(__file__).resolve().parents[2] / "sample_knowledge"
    with factory() as session:
        for relative in DEMO_DOCUMENTS:
            path = samples / relative
            doc = upload_document(
                session, BytesIO(path.read_bytes()), path.name,
                storage_directory=base.knowledge_storage_dir, max_size_bytes=100000,
            )
            result = process_document(
                session, doc.id, storage_directory=base.knowledge_storage_dir,
                chunk_size_tokens=500, chunk_overlap_tokens=80,
            )
            assert result is not None and result[0].processing_status == "processed"
    settings = Settings.model_validate({
        **base.model_dump(), "rag_demo_mode_enabled": True, "rag_demo_profile": "synthetic-ten-v1",
        "rag_retrieval_max_top_k": 5,
    })
    yield settings, factory
    engine.dispose()


def test_default_and_demo_thresholds_are_independent(demo_corpus):
    settings, factory = demo_corpus
    default = Settings(_env_file=None)
    assert execution_mode(default).mode == "standard"
    assert retrieval_threshold(default) is None
    with factory() as session:
        validate_demo_corpus(session, settings)
    assert retrieval_threshold(settings) == DEMO_THRESHOLD
    assert settings.rag_retrieval_min_similarity is None
    settings.rag_retrieval_min_similarity = 0.99
    assert retrieval_threshold(settings) == DEMO_THRESHOLD
    assert settings.rag_retrieval_min_similarity == 0.99


@pytest.mark.parametrize("changes", [
    {"rag_demo_profile": None},
    {"embedding_model_name": "different/model"},
    {"embedding_expected_dimension": 768},
    {"ollama_model": "different-model"},
    {"document_chunk_size_tokens": 300},
    {"rag_retrieval_max_top_k": 10},
    {"faiss_index_dir": Path(__file__).resolve().parents[1] / "data" / "faiss"},
])
def test_invalid_demo_configuration_is_rejected(demo_corpus, changes):
    settings, _ = demo_corpus
    with pytest.raises(ValidationError):
        Settings.model_validate({**settings.model_dump(), **changes})


def test_genuine_database_and_disabled_profile_are_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_demo_mode_enabled=True, rag_demo_profile="synthetic-ten-v1")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_demo_profile="synthetic-ten-v1")


@pytest.mark.parametrize("change", ["filename", "chunk", "storage"])
def test_changed_or_unrelated_corpus_fails_closed(demo_corpus, change):
    settings, factory = demo_corpus
    with factory() as session:
        if change == "chunk":
            session.scalar(select(DocumentChunk)).chunk_text += " Unapproved extra policy."
        else:
            doc = session.scalar(select(KnowledgeDocument))
            if change == "filename":
                doc.original_filename = "unrelated.md"
            else:
                doc.storage_path = str(Path(__file__).resolve())
        session.commit()
        with pytest.raises(RAGDemoError):
            validate_demo_corpus(session, settings)


@pytest.mark.parametrize("failure", ["model_missing", "ollama_unavailable", "embedding_unavailable", "embedding_mismatch"])
def test_demo_startup_requires_real_local_prerequisites(demo_corpus, monkeypatch, failure):
    settings, _ = demo_corpus
    if failure == "embedding_unavailable":
        settings.embedding_model_path = settings.knowledge_storage_dir.parent / "missing-model"
    app = create_app(settings)
    if failure != "embedding_unavailable":
        app.state.embedding_provider = SimpleNamespace(
            dimension=384,
            artifact_fingerprint="different" if failure == "embedding_mismatch" else DEMO_EMBEDDING_ARTIFACT,
        )
    monkeypatch.setattr("app.services.rag_demo.get_index_status", lambda *args: {
        "available": True, "compatible": True, "vector_count": 15,
    })

    async def models():
        if failure == "ollama_unavailable":
            raise OllamaUnavailableError("Ollama is unavailable.")
        return []

    app.state.ollama_client.list_models = models
    with pytest.raises((RAGDemoError, OllamaUnavailableError, EmbeddingModelUnavailableError)):
        with TestClient(app):
            pytest.fail("Demo startup should refuse missing prerequisites.")
