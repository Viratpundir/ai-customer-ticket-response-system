import hashlib
import math
import struct
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import (
    CurrentDocumentEmbedding,
    DocumentEmbeddingRun,
    DocumentEmbeddingVersion,
)
from app.services.embedding_provider import (
    EmbeddingInferenceError,
    EmbeddingModelUnavailableError,
    LocalSentenceTransformerProvider,
    build_token_windows,
    normalize_vector,
)


class DeterministicEmbeddingProvider:
    model_name = "test/all-MiniLM-L6-v2"
    dimension = 384
    max_input_tokens = 256

    def __init__(self, revision: str = "test-revision", *, fail: bool = False) -> None:
        self.model_revision = revision
        self.fail = fail
        self.batch_sizes: list[int] = []

    @property
    def artifact_fingerprint(self) -> str:
        return hashlib.sha256(self.model_revision.encode("utf-8")).hexdigest()

    def embed_chunks(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        window_overlap_tokens: int,
    ) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("Injected deterministic inference failure")
        assert len(texts) <= batch_size
        self.batch_sizes.append(len(texts))
        vectors: list[list[float]] = []
        for text in texts:
            seed = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([float(seed[index % len(seed)] + 1) for index in range(self.dimension)])
        return vectors


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'embedding_test.db'}",
        knowledge_storage_dir=tmp_path / "private-knowledge",
        max_upload_size_mb=1,
        document_chunk_size_tokens=40,
        document_chunk_overlap_tokens=5,
        embedding_model_path=tmp_path / "not-downloaded-model",
        embedding_expected_dimension=384,
        embedding_batch_size=4,
        embedding_window_overlap_tokens=32,
    )
    app = create_app(settings)
    app.state.embedding_provider = DeterministicEmbeddingProvider()
    with TestClient(app) as test_client:
        yield test_client


def create_processed_document(
    client: TestClient, content: str | None = None
) -> dict[str, object]:
    body = content or " ".join(f"supportword{index}" for index in range(240))
    uploaded = client.post(
        "/api/knowledge/documents",
        files={"file": ("embedding-guide.txt", body.encode("utf-8"), "text/plain")},
    )
    assert uploaded.status_code == 201
    document = uploaded.json()
    processed = client.post(f"/api/knowledge/documents/{document['id']}/process")
    assert processed.status_code == 200
    assert processed.json()["document"]["processing_status"] == "processed"
    return document


def run_embeddings(client: TestClient, document_id: int):
    return client.post(f"/api/knowledge/documents/{document_id}/embed")


def test_token_windows_cover_all_tokens_with_overlap() -> None:
    token_ids = list(range(1000))
    windows = build_token_windows(
        token_ids, max_content_tokens=224, overlap_tokens=32
    )

    assert all(0 < len(window) <= 224 for window in windows)
    assert set(token for window in windows for token in window) == set(token_ids)
    assert windows[0][-32:] == windows[1][:32]


def test_vector_normalization_validates_dimension_and_values() -> None:
    vector = normalize_vector([3.0, 4.0], expected_dimension=2)

    assert vector == [0.6, 0.8]
    assert math.isclose(sum(value * value for value in vector), 1.0)
    with pytest.raises(EmbeddingInferenceError):
        normalize_vector([1.0], expected_dimension=2)


def test_embed_persists_normalized_384_dimensional_vectors(client: TestClient) -> None:
    document = create_processed_document(client)

    response = run_embeddings(client, document["id"])
    metadata = client.get(f"/api/knowledge/documents/{document['id']}/embeddings")

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["chunks_processed"] == response.json()["chunks_total"]
    assert metadata.status_code == 200
    assert metadata.json()["embeddings"]
    assert all(item["dimension"] == 384 for item in metadata.json()["embeddings"])
    assert all(item["is_current"] for item in metadata.json()["embeddings"])

    with client.app.state.session_factory() as session:
        version = session.scalar(select(DocumentEmbeddingVersion))
        vector = struct.unpack(f"<{version.dimension}f", version.vector_data)
    assert len(vector) == 384
    assert math.isclose(sum(value * value for value in vector), 1.0, rel_tol=1e-5)


def test_embedding_inference_uses_configured_small_batches(client: TestClient) -> None:
    document = create_processed_document(client)
    provider = client.app.state.embedding_provider

    response = run_embeddings(client, document["id"])

    assert response.json()["status"] == "completed"
    assert response.json()["chunks_total"] > 4
    assert provider.batch_sizes
    assert max(provider.batch_sizes) <= 4
    assert provider.batch_sizes[-1] <= 4


def test_repeat_embedding_skips_unchanged_chunks(client: TestClient) -> None:
    document = create_processed_document(client)
    provider = client.app.state.embedding_provider

    first = run_embeddings(client, document["id"])
    calls_after_first = len(provider.batch_sizes)
    second = run_embeddings(client, document["id"])
    metadata = client.get(f"/api/knowledge/documents/{document['id']}/embeddings").json()

    assert first.json()["status"] == second.json()["status"] == "completed"
    assert second.json()["chunks_processed"] == second.json()["chunks_total"]
    assert len(provider.batch_sizes) == calls_after_first
    assert len(metadata["embeddings"]) == first.json()["chunks_total"]
    assert len(client.get(f"/api/knowledge/documents/{document['id']}/embedding-runs").json()) == 2


def test_model_revision_change_creates_new_current_versions(client: TestClient) -> None:
    document = create_processed_document(client)
    first = run_embeddings(client, document["id"])
    provider = client.app.state.embedding_provider
    provider.model_revision = "new-local-revision"
    provider.batch_sizes.clear()

    second = run_embeddings(client, document["id"])
    metadata = client.get(f"/api/knowledge/documents/{document['id']}/embeddings").json()[
        "embeddings"
    ]

    assert first.json()["status"] == second.json()["status"] == "completed"
    assert len(metadata) == first.json()["chunks_total"] * 2
    for chunk_id in {item["chunk_id"] for item in metadata}:
        chunk_versions = [item for item in metadata if item["chunk_id"] == chunk_id]
        assert len(chunk_versions) == 2
        assert sum(item["is_current"] for item in chunk_versions) == 1
        assert len({item["config_fingerprint"] for item in chunk_versions}) == 2


def test_changed_chunk_content_creates_a_new_historical_version(
    client: TestClient,
) -> None:
    document = create_processed_document(client, "one source chunk")
    run_embeddings(client, document["id"])
    with client.app.state.session_factory() as session:
        chunk = session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document["id"])
        )
        chunk.chunk_text = "edited source chunk"
        session.commit()

    response = run_embeddings(client, document["id"])
    metadata = client.get(f"/api/knowledge/documents/{document['id']}/embeddings").json()[
        "embeddings"
    ]

    assert response.json()["status"] == "completed"
    assert len(metadata) == 2
    assert sum(item["is_current"] for item in metadata) == 1
    assert len({item["source_hash"] for item in metadata}) == 2


def test_document_without_persisted_chunks_records_failed_run(client: TestClient) -> None:
    response = client.post(
        "/api/knowledge/documents",
        files={"file": ("unprocessed.txt", b"not chunked", "text/plain")},
    )
    document_id = response.json()["id"]

    result = run_embeddings(client, document_id)
    runs = client.get(f"/api/knowledge/documents/{document_id}/embedding-runs")

    assert result.status_code == 200
    assert result.json()["status"] == "failed"
    assert "no persisted chunks" in result.json()["error_message"]
    assert runs.json()[0]["status"] == "failed"


def test_inference_failure_records_failed_run_without_current_vectors(
    client: TestClient,
) -> None:
    document = create_processed_document(client)
    client.app.state.embedding_provider.fail = True

    response = run_embeddings(client, document["id"])
    metadata = client.get(f"/api/knowledge/documents/{document['id']}/embeddings").json()

    assert response.json()["status"] == "failed"
    assert "inference failure" in response.json()["error_message"]
    assert metadata["embeddings"] == []


def test_wrong_model_dimension_records_failed_run(client: TestClient) -> None:
    document = create_processed_document(client)
    client.app.state.embedding_provider.dimension = 3

    response = run_embeddings(client, document["id"])

    assert response.json()["status"] == "failed"
    assert "expected 384" in response.json()["error_message"]


def test_local_provider_handles_missing_model_and_load_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = LocalSentenceTransformerProvider(
        model_name="local/test",
        model_revision="local",
        model_path=tmp_path / "missing",
        expected_dimension=384,
    )
    with pytest.raises(EmbeddingModelUnavailableError, match="not found"):
        _ = missing.dimension

    model_directory = tmp_path / "model"
    model_directory.mkdir()
    broken = LocalSentenceTransformerProvider(
        model_name="local/test",
        model_revision="local",
        model_path=model_directory,
        expected_dimension=384,
    )
    monkeypatch.setattr(
        "app.services.embedding_provider._load_runtime",
        lambda: (_ for _ in ()).throw(RuntimeError("simulated load failure")),
    )
    with pytest.raises(EmbeddingModelUnavailableError, match="could not be initialized"):
        _ = broken.dimension


def test_local_provider_supports_transformers_without_prepare_for_model(
    tmp_path: Path,
) -> None:
    class FakeTensor:
        def detach(self) -> "FakeTensor":
            return self

        def cpu(self) -> "FakeTensor":
            return self

        def tolist(self) -> list[list[float]]:
            return [[3.0, 4.0]]

    class ModernTokenizer:
        model_input_names = ["input_ids", "attention_mask"]

        def num_special_tokens_to_add(self, *, pair: bool) -> int:
            return 2

        def __call__(self, text: str, **kwargs: object) -> dict[str, list[list[int]]]:
            assert isinstance(text, str)
            assert kwargs["return_overflowing_tokens"] is True
            assert kwargs["max_length"] == 16
            assert kwargs["stride"] == 0
            return {
                "input_ids": [[101, *range(14), 102], [101, 14, 15, 102]],
                "attention_mask": [[1] * 16, [1] * 4],
                "overflow_to_sample_mapping": [[0], [0]],
            }

        def decode(self, token_ids: list[int], **kwargs: object) -> str:
            raise AssertionError("Token windows must not be decoded and re-tokenized.")

        def pad(
            self, features: list[dict[str, list[int]]], **kwargs: object
        ) -> list[dict[str, list[int]]]:
            for feature in features:
                assert set(feature) == {"input_ids", "attention_mask"}
                assert len(feature["input_ids"]) <= 16
                observed_tokens.extend(feature["input_ids"][1:-1])
            return features

    class FakeModel:
        tokenizer = ModernTokenizer()

        def __call__(self, features: object) -> dict[str, FakeTensor]:
            return {"sentence_embedding": FakeTensor()}

    observed_tokens: list[int] = []
    provider = LocalSentenceTransformerProvider(
        model_name="local/test",
        model_revision="test",
        model_path=tmp_path / "already-loaded",
        expected_dimension=2,
    )
    provider._model = FakeModel()
    provider._torch = SimpleNamespace(inference_mode=nullcontext)
    provider._dimension = 2
    provider._max_input_tokens = 16

    vectors = provider.embed_chunks(
        ["input without the legacy tokenizer API"],
        batch_size=1,
        window_overlap_tokens=0,
    )

    assert vectors == [[0.6, 0.8]]
    assert observed_tokens == list(range(16))


def test_embedding_endpoints_return_404_for_missing_document(client: TestClient) -> None:
    embed = client.post("/api/knowledge/documents/999/embed")
    metadata = client.get("/api/knowledge/documents/999/embeddings")
    runs = client.get("/api/knowledge/documents/999/embedding-runs")

    assert embed.status_code == 404
    assert metadata.status_code == 404
    assert runs.status_code == 404