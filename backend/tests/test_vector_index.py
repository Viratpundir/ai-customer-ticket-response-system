import json
import math
import struct
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import (
    CurrentDocumentEmbedding,
    DocumentEmbeddingVersion,
)
from app.models.knowledge_document import KnowledgeDocument


def normalized_vector(seed: float) -> list[float]:
    vector = [seed] + [((index + 1) * 0.002) for index in range(383)]
    import math
    magnitude = math.sqrt(sum(value * value for value in vector))
    return [value / magnitude for value in vector]


def pack_vector(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


@pytest.fixture
def app_env(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'vector_test.db'}",
        knowledge_storage_dir=tmp_path / "knowledge",
        faiss_index_dir=tmp_path / "faiss",
        embedding_expected_dimension=384,
        faiss_index_batch_size=128,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client, settings


def insert_chunk(session, document_number: int, chunk_index: int, text: str, vector: list[float]):
    document = KnowledgeDocument(
        document_name=f"guide-{document_number}.txt",
        original_filename=f"guide-{document_number}.txt",
        storage_path=f"/private/generated-{document_number}.txt",
        file_type="txt",
        file_size=100,
        sha256_hash=f"{document_number:064x}",
        processing_status="processed",
    )
    session.add(document)
    session.flush()

    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=chunk_index,
        chunk_text=text,
        page_number=document_number,
        token_count=max(1, len(text.split())),
    )
    session.add(chunk)
    session.flush()

    source_hash = f"{chunk.id:064x}"
    config_fingerprint = "a" * 64
    embedding = DocumentEmbeddingVersion(
        chunk_id=chunk.id,
        version_number=1,
        source_hash=source_hash,
        model_name="test/all-MiniLM-L6-v2",
        model_revision="test",
        config_fingerprint=config_fingerprint,
        dimension=384,
        vector_data=pack_vector(vector),
    )
    session.add(embedding)
    session.flush()
    session.add(CurrentDocumentEmbedding(chunk_id=chunk.id, embedding_id=embedding.id))
    session.commit()
    return document, chunk, embedding


def test_rebuild_search_and_persistence_across_service_restart(app_env) -> None:
    client, settings = app_env
    with client.app.state.session_factory() as session:
        insert_chunk(session, 1, 0, "closest account information", normalized_vector(1.0))
        insert_chunk(session, 2, 0, "second billing information", normalized_vector(0.2))

    rebuilt = client.post("/api/knowledge/index/rebuild")
    assert rebuilt.status_code == 200
    assert rebuilt.json()["vector_count"] == 2

    status = client.get("/api/knowledge/index/status")
    assert status.status_code == 200
    assert status.json()["available"] is True
    assert status.json()["vector_count"] == 2

    query = normalized_vector(1.0)
    search = client.post(
        "/api/knowledge/search",
        json={"query_vector": query, "top_k": 2},
    )
    assert search.status_code == 200
    assert len(search.json()["results"]) == 2
    assert search.json()["results"][0]["chunk_text"] == "closest account information"

    restarted_app = create_app(settings)
    with TestClient(restarted_app) as restarted:
        restarted_status = restarted.get("/api/knowledge/index/status")
        restarted_search = restarted.post(
            "/api/knowledge/search",
            json={"query_vector": query, "top_k": 1},
        )

    assert restarted_status.json()["available"] is True
    assert restarted_status.json()["vector_count"] == 2
    assert restarted_search.status_code == 200
    assert restarted_search.json()["results"][0]["chunk_text"] == "closest account information"


def test_empty_index_and_missing_index_recovery(app_env) -> None:
    client, _ = app_env

    rebuilt_empty = client.post("/api/knowledge/index/rebuild")
    assert rebuilt_empty.status_code == 200
    assert rebuilt_empty.json()["vector_count"] == 0

    status = client.get("/api/knowledge/index/status")
    assert status.json()["available"] is True

    search = client.post(
        "/api/knowledge/search",
        json={"query_vector": normalized_vector(1.0), "top_k": 5},
    )
    assert search.status_code == 200
    assert search.json()["results"] == []

    index_root = client.app.state.settings.faiss_index_dir
    manifest = index_root / "manifest.json"
    manifest.unlink(missing_ok=True)

    missing_status = client.get("/api/knowledge/index/status")
    assert missing_status.json()["available"] is False

    recovered = client.post("/api/knowledge/index/rebuild")
    assert recovered.status_code == 200
    assert client.get("/api/knowledge/index/status").json()["available"] is True


def test_corrupt_index_and_metadata_recovery(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        insert_chunk(session, 1, 0, "single stable record", normalized_vector(1.0))
    client.post("/api/knowledge/index/rebuild")

    index_root = client.app.state.settings.faiss_index_dir
    manifest = json.loads((index_root / "manifest.json").read_text(encoding="utf-8"))
    index_file = index_root / manifest["generation_directory"] / "index.faiss"
    index_file.write_bytes(b"not a faiss index")

    status = client.get("/api/knowledge/index/status")
    assert status.json()["available"] is False

    recovered = client.post("/api/knowledge/index/rebuild")
    assert recovered.status_code == 200
    assert client.get("/api/knowledge/index/status").json()["available"] is True


def test_sync_skips_unchanged_and_replaces_new_embedding_version(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        _, chunk, first_embedding = insert_chunk(
            session, 1, 0, "version one", normalized_vector(1.0)
        )

    first_rebuild = client.post("/api/knowledge/index/rebuild")
    unchanged_sync = client.post("/api/knowledge/index/sync")
    assert first_rebuild.json()["vector_count"] == 1
    assert unchanged_sync.json()["rebuilt"] is False

    with client.app.state.session_factory() as session:
        new_embedding = DocumentEmbeddingVersion(
            chunk_id=chunk.id,
            version_number=2,
            source_hash=f"{chunk.id:063x}a",
            model_name="test/all-MiniLM-L6-v2",
            model_revision="test",
            config_fingerprint="b" * 64,
            dimension=384,
            vector_data=pack_vector(normalized_vector(0.0)),
        )
        session.add(new_embedding)
        session.flush()
        current = session.get(CurrentDocumentEmbedding, chunk.id)
        current.embedding_id = new_embedding.id
        session.commit()

    sync = client.post("/api/knowledge/index/sync")
    assert sync.status_code == 200
    assert sync.json()["rebuilt"] is True

    status = client.get("/api/knowledge/index/status")
    assert status.json()["vector_count"] == 1


def test_deleted_document_is_removed_by_sync(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        document, chunk, _ = insert_chunk(
            session, 1, 0, "delete this source", normalized_vector(1.0)
        )
        document_id = document.id
    client.post("/api/knowledge/index/rebuild")

    with client.app.state.session_factory() as session:
        document = session.get(KnowledgeDocument, document_id)
        session.delete(document)
        session.commit()

    sync = client.post("/api/knowledge/index/sync")
    assert sync.status_code == 200
    assert sync.json()["vector_count"] == 0
    assert client.get("/api/knowledge/index/status").json()["vector_count"] == 0


def test_invalid_query_vectors_return_422(app_env) -> None:
    client, _ = app_env

    wrong_dimension = client.post(
        "/api/knowledge/search",
        json={"query_vector": [1.0] * 383, "top_k": 3},
    )
    nan_response = client.post(
        "/api/knowledge/search",
        json={"query_vector": ["NaN"] + ([0.0] * 383), "top_k": 3},
    )
    infinity_response = client.post(
        "/api/knowledge/search",
        json={"query_vector": ["Infinity"] + ([0.0] * 383), "top_k": 3},
    )
    nonnormalized = [1.0] + ([0.0] * 383)
    nonnormalized[0] = 2.0

    nonnormalized_response = client.post(
        "/api/knowledge/search",
        json={"query_vector": nonnormalized, "top_k": 3},
    )

    assert wrong_dimension.status_code == 422
    assert nan_response.status_code == 422
    assert infinity_response.status_code == 422
    assert nonnormalized_response.status_code == 422


def test_malformed_persisted_vector_fails_rebuild(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        _, _, embedding = insert_chunk(
            session, 1, 0, "malformed vector", normalized_vector(1.0)
        )
        embedding.vector_data = struct.pack("<3f", 1.0, 0.0, 0.0)
        session.commit()

    response = client.post("/api/knowledge/index/rebuild")

    assert response.status_code == 503
    assert client.get("/api/knowledge/index/status").json()["available"] is False


def test_nonnormalized_persisted_vector_fails_rebuild(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        _, _, embedding = insert_chunk(
            session, 1, 0, "nonnormalized vector", normalized_vector(1.0)
        )
        embedding.vector_data = pack_vector([2.0] + ([0.0] * 383))
        session.commit()

    response = client.post("/api/knowledge/index/rebuild")

    assert response.status_code == 503


def test_document_filter_and_top_k(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        insert_chunk(session, 1, 0, "document one", normalized_vector(1.0))
        insert_chunk(session, 2, 0, "document two", normalized_vector(0.5))
    client.post("/api/knowledge/index/rebuild")

    response = client.post(
        "/api/knowledge/search",
        json={"query_vector": normalized_vector(1.0), "top_k": 1, "document_id": 2},
    )

    assert response.status_code == 200
    assert len(response.json()["results"]) == 1
    assert response.json()["results"][0]["document_id"] == 2


def test_rebuild_is_duplicate_free(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        insert_chunk(session, 1, 0, "one unique chunk", normalized_vector(1.0))

    first = client.post("/api/knowledge/index/rebuild")
    second = client.post("/api/knowledge/index/rebuild")
    sync = client.post("/api/knowledge/index/sync")

    assert first.json()["vector_count"] == 1
    assert second.json()["vector_count"] == 1
    assert sync.json()["vector_count"] == 1
    assert sync.json()["rebuilt"] is False


def test_deleted_chunk_is_removed_by_sync(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        _, chunk, _ = insert_chunk(
            session, 1, 0, "delete this chunk", normalized_vector(1.0)
        )
        chunk_id = chunk.id
    client.post("/api/knowledge/index/rebuild")

    with client.app.state.session_factory() as session:
        chunk = session.get(DocumentChunk, chunk_id)
        session.delete(chunk)
        session.commit()

    sync = client.post("/api/knowledge/index/sync")

    assert sync.status_code == 200
    assert sync.json()["vector_count"] == 0
    assert client.get("/api/knowledge/index/status").json()["available"] is True


def test_corrupt_metadata_is_recovered_by_rebuild(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        insert_chunk(session, 1, 0, "metadata recovery", normalized_vector(1.0))
    client.post("/api/knowledge/index/rebuild")

    index_root = client.app.state.settings.faiss_index_dir
    manifest = json.loads((index_root / "manifest.json").read_text(encoding="utf-8"))
    metadata_path = index_root / manifest["generation_directory"] / "metadata.json"
    metadata_path.write_text('{"format_version": "corrupt"}', encoding="utf-8")

    status = client.get("/api/knowledge/index/status")
    assert status.json()["available"] is False

    rebuilt = client.post("/api/knowledge/index/rebuild")
    assert rebuilt.status_code == 200
    assert client.get("/api/knowledge/index/status").json()["available"] is True


def test_nan_persisted_vector_fails_rebuild(app_env) -> None:
    client, _ = app_env
    with client.app.state.session_factory() as session:
        _, _, embedding = insert_chunk(
            session, 1, 0, "nan vector", normalized_vector(1.0)
        )
        embedding.vector_data = pack_vector([float("nan")] + ([0.0] * 383))
        session.commit()

    response = client.post("/api/knowledge/index/rebuild")

    assert response.status_code == 503
