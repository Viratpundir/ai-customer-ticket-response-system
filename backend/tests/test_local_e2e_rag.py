import math
import os
import struct
from time import perf_counter
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.core.config import Settings
from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import DocumentEmbeddingVersion
from app.models.knowledge_document import KnowledgeDocument
from app.models.rag import TicketRAGRun, TicketRAGSource
from app.models.ticket import Ticket
from app.services.embedding_provider import EmbeddingModelUnavailableError
from app.services.ticket_retrieval_query import build_ticket_retrieval_query

RUN_LOCAL_E2E_RAG_TEST = "RUN_LOCAL_E2E_RAG_TEST"
DEFAULT_TEST_THRESHOLD = 0.640692

pytestmark = pytest.mark.skipif(
    os.getenv(RUN_LOCAL_E2E_RAG_TEST) != "1",
    reason=f"Set {RUN_LOCAL_E2E_RAG_TEST}=1 to run the local MiniLM/FAISS/Ollama integration test.",
)


@pytest.fixture
def local_e2e_client(tmp_path: Path):
    model_path = Path(
        os.getenv(
            "LOCAL_E2E_EMBEDDING_MODEL_PATH",
            str(Path(__file__).resolve().parents[1] / "models" / "all-MiniLM-L6-v2"),
        )
    ).expanduser().resolve()
    if not model_path.is_dir():
        pytest.skip(f"Local MiniLM model directory is unavailable: {model_path}")

    try:
        test_threshold = float(
            os.getenv("LOCAL_E2E_RAG_THRESHOLD", str(DEFAULT_TEST_THRESHOLD))
        )
    except ValueError as error:
        pytest.fail(f"LOCAL_E2E_RAG_THRESHOLD must be numeric: {error}")

    database_path = tmp_path / "rag-e2e.sqlite3"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{database_path}",
        knowledge_storage_dir=tmp_path / "knowledge",
        faiss_index_dir=tmp_path / "faiss",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision="local",
        embedding_model_path=model_path,
        embedding_expected_dimension=384,
        embedding_device="cpu",
        embedding_batch_size=4,
        embedding_window_overlap_tokens=32,
        document_chunk_size_tokens=180,
        document_chunk_overlap_tokens=20,
        rag_retrieval_min_similarity=test_threshold,
        rag_retrieval_min_accepted_sources=1,
        ollama_base_url=os.getenv(
            "LOCAL_E2E_OLLAMA_URL", "http://127.0.0.1:11434"
        ),
        ollama_model=os.getenv("LOCAL_E2E_OLLAMA_MODEL", "llama3.2:3b"),
    )

    # Importing app.main constructs its module-level app. Supply isolated settings
    # during that import too, so this test never causes an implicit .env read.
    with patch("app.core.config.get_settings", return_value=settings):
        from app.main import create_app

    with TestClient(create_app(settings)) as client:
        provider = client.app.state.embedding_provider
        try:
            if provider.dimension != 384:
                pytest.skip("Configured local embedding model is not 384-dimensional.")
        except EmbeddingModelUnavailableError as error:
            pytest.skip(f"Local MiniLM runtime/model is unavailable: {error}")

        ollama_health = client.get("/api/llm/health")
        if ollama_health.status_code != 200:
            pytest.skip(
                "Local Ollama is unavailable: "
                f"HTTP {ollama_health.status_code} {ollama_health.text}"
            )
        if not ollama_health.json().get("model_installed"):
            pytest.skip(
                "Configured local Ollama model is not installed: "
                f"{settings.ollama_model}"
            )

        yield client, settings, database_path


def test_local_end_to_end_rag_and_human_approval(
    local_e2e_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings, database_path = local_e2e_client
    temporary_root = database_path.parent.resolve()
    assert database_path.resolve().is_relative_to(temporary_root)
    assert settings.knowledge_storage_dir.resolve().is_relative_to(temporary_root)
    assert settings.faiss_index_dir.resolve().is_relative_to(temporary_root)
    assert settings.rag_retrieval_min_similarity is not None

    documents = [
        (
            "synthetic-vpn-guide.txt",
            "Fictional VPN troubleshooting for error NET-104. If NET-104 appears "
            "after reconnecting, fully quit the Northstar VPN client, reopen it, "
            "and select Reconnect once. If the error returns, record the client "
            "version and contact support. Never share credentials.",
        ),
        (
            "synthetic-billing-guide.txt",
            "Billing and invoice troubleshooting for fictional invoice BILL-902. "
            "Check the invoice balance, payment method, and billing cycle. For a "
            "duplicate invoice, contact the billing team with the invoice number. "
            "This guide contains no VPN troubleshooting instructions.",
        ),
    ]
    document_ids: dict[str, int] = {}
    chunk_ids_by_filename: dict[str, int] = {}
    expected_vectors = 0

    for filename, contents in documents:
        uploaded = client.post(
            "/api/knowledge/documents",
            files={"file": (filename, contents.encode("utf-8"), "text/plain")},
        )
        assert uploaded.status_code == 201, uploaded.text
        document_id = uploaded.json()["id"]
        document_ids[filename] = document_id

        processed = client.post(f"/api/knowledge/documents/{document_id}/process")
        assert processed.status_code == 200, processed.text
        assert processed.json()["document"]["processing_status"] == "processed"
        assert processed.json()["chunks_created"] >= 1

        chunks_response = client.get(
            f"/api/knowledge/documents/{document_id}/chunks"
        )
        assert chunks_response.status_code == 200, chunks_response.text
        chunks = chunks_response.json()["chunks"]
        assert chunks
        assert all(chunk["chunk_text"].strip() for chunk in chunks)
        chunk_ids_by_filename[filename] = chunks[0]["id"]

        embedding_run = client.post(
            f"/api/knowledge/documents/{document_id}/embed"
        )
        assert embedding_run.status_code == 200, embedding_run.text
        assert embedding_run.json()["status"] == "completed"
        assert embedding_run.json()["chunks_processed"] == embedding_run.json()["chunks_total"]

        embedding_metadata = client.get(
            f"/api/knowledge/documents/{document_id}/embeddings"
        )
        assert embedding_metadata.status_code == 200, embedding_metadata.text
        current_embeddings = [
            embedding
            for embedding in embedding_metadata.json()["embeddings"]
            if embedding["is_current"]
        ]
        assert current_embeddings
        assert all(embedding["dimension"] == 384 for embedding in current_embeddings)
        expected_vectors += len(current_embeddings)

    with client.app.state.session_factory() as session:
        persisted_vectors = list(
            session.scalars(select(DocumentEmbeddingVersion)).all()
        )
        assert len(persisted_vectors) == expected_vectors
        for embedding in persisted_vectors:
            assert embedding.dimension == 384
            values = struct.unpack("<384f", embedding.vector_data)
            assert all(math.isfinite(value) for value in values)
            assert math.isclose(
                math.sqrt(sum(value * value for value in values)),
                1.0,
                rel_tol=1e-5,
                abs_tol=1e-5,
            )

    synced = client.post("/api/knowledge/index/sync")
    assert synced.status_code == 200, synced.text
    assert synced.json()["vector_count"] == expected_vectors
    index_status = client.get("/api/knowledge/index/status")
    assert index_status.status_code == 200, index_status.text
    assert index_status.json()["available"] is True
    assert index_status.json()["vector_count"] == expected_vectors

    ticket_response = client.post(
        "/api/tickets",
        json={
            "customer_name": "Synthetic Test Customer",
            "subject": "VPN returns NET-104 after reconnecting.",
            "description": (
                "The fictional VPN client displays NET-104 after the customer "
                "reconnects. The customer wants troubleshooting instructions."
            ),
            "category": "technical_issue",
            "priority": "medium",
        },
    )
    assert ticket_response.status_code == 201, ticket_response.text
    ticket_id = ticket_response.json()["id"]

    with client.app.state.session_factory() as session:
        ticket = session.get(Ticket, ticket_id)
        assert ticket is not None
        retrieval_query = build_ticket_retrieval_query(
            ticket,
            max_query_chars=settings.ticket_retrieval_query_max_chars,
        )

    text_search = client.post("/api/knowledge/search/text", json={"query": retrieval_query, "top_k": 5})
    assert text_search.status_code == 200, text_search.text
    assert text_search.json()["relevance_assessed"] is True
    assert any(item["document_filename"] == "synthetic-vpn-guide.txt" for item in text_search.json()["results"])
    unrelated = client.post("/api/knowledge/search/text", json={"query": "How do I repair a broken office chair?", "top_k": 5})
    assert unrelated.status_code == 200, unrelated.text
    assert unrelated.json()["assessment"] == "insufficient_evidence"
    assert unrelated.json()["results"] == []

    provider = client.app.state.embedding_provider
    query_vector = provider.embed_chunks(
        [retrieval_query],
        batch_size=settings.embedding_batch_size,
        window_overlap_tokens=settings.embedding_window_overlap_tokens,
    )[0]
    measured = client.post(
        "/api/knowledge/search",
        json={"query_vector": query_vector, "top_k": 10},
    )
    assert measured.status_code == 200, measured.text
    scored_by_filename = {
        result["source_filename"]: result for result in measured.json()["results"]
    }
    relevant = scored_by_filename["synthetic-vpn-guide.txt"]
    hard_negative = scored_by_filename["synthetic-billing-guide.txt"]
    relevant_score = relevant["similarity_score"]
    hard_negative_score = hard_negative["similarity_score"]
    threshold = settings.rag_retrieval_min_similarity
    assert threshold is not None
    assert (
        relevant_score >= threshold > hard_negative_score
    ), (
        "Test-only threshold did not separate the measured sources: "
        f"relevant={relevant_score:.6f}, hard_negative={hard_negative_score:.6f}, "
        f"threshold={threshold:.6f}. Scores are reported; threshold was not adjusted."
    )
    print(
        "Measured FAISS scores: "
        f"relevant={relevant_score:.6f}, "
        f"hard_negative={hard_negative_score:.6f}, threshold={threshold:.6f}"
    )

    ollama_client = client.app.state.ollama_client
    real_generate = ollama_client.generate
    prompts: list[str] = []
    raw_generations: list[str] = []

    async def record_real_ollama_prompt(prompt: str, **kwargs: object):
        prompts.append(prompt)
        generation = await real_generate(prompt, **kwargs)
        raw_generations.append(generation.response)
        return generation

    monkeypatch.setattr(ollama_client, "generate", record_real_ollama_prompt)
    generated = client.post(
        f"/api/tickets/{ticket_id}/generate-rag-response"
    )
    assert generated.status_code == 200, (
        f"{generated.text}; raw synthetic Ollama output={raw_generations!r}"
    )
    payload = generated.json()
    assert payload["rag_run"]["status"] == "completed"
    assert payload["retrieval_assessment"] == "results_available"
    assert payload["evidence_assessment"] == "available_for_review"
    assert payload["rag_run"]["retrieval_threshold"] == pytest.approx(threshold)
    assert payload["generated_response"].strip()
    assert 1 <= len(prompts) <= 2, "Expected one generation and at most one correction."
    assert all("BILL-902" not in prompt for prompt in prompts)
    assert all("synthetic-billing-guide.txt" not in prompt for prompt in prompts)

    source_snapshots = payload["rag_run"]["sources"]
    assert source_snapshots
    assert all(
        source["document_filename"] != "synthetic-billing-guide.txt"
        for source in source_snapshots
    )
    included_source_ids = {
        attribution["source_id"]
        for attribution in payload["source_attributions"]
        if attribution["included_in_prompt"]
    }
    source_references = payload["source_references"]
    assert source_references, "Company-specific troubleshooting requires a citation."
    assert set(source_references) <= included_source_ids
    source_attributions = {
        attribution["source_id"]: attribution
        for attribution in payload["source_attributions"]
    }
    snapshots_by_id = {source["id"]: source for source in source_snapshots}
    for source_id in source_references:
        attribution = source_attributions[source_id]
        snapshot = snapshots_by_id[attribution["source_record_id"]]
        assert attribution["included_in_prompt"] is True
        assert snapshot["included_in_prompt"] is True
        assert snapshot["document_filename"] == "synthetic-vpn-guide.txt"
    print(f"Validated source references: {source_references}")
    print(f"Actual local Ollama draft: {payload['generated_response']}")

    relevant_snapshots = [
        source
        for source in source_snapshots
        if source["document_filename"] == "synthetic-vpn-guide.txt"
    ]
    assert relevant_snapshots
    with client.app.state.session_factory() as session:
        run = session.get(TicketRAGRun, payload["rag_run"]["id"])
        assert run is not None
        assert run.status == "completed"
        assert run.faiss_generation_id == index_status.json()["generation_id"]
        for snapshot in relevant_snapshots:
            source_row = session.get(TicketRAGSource, snapshot["id"])
            assert source_row is not None
            assert source_row.chunk_id == chunk_ids_by_filename[
                "synthetic-vpn-guide.txt"
            ]
            assert source_row.document_id == document_ids["synthetic-vpn-guide.txt"]
            chunk = session.get(DocumentChunk, source_row.chunk_id)
            document = session.get(KnowledgeDocument, source_row.document_id)
            assert chunk is not None and document is not None
            assert chunk.document_id == document.id
            assert document.original_filename == "synthetic-vpn-guide.txt"
            assert source_row.included_in_prompt is True

        persisted_ticket = session.get(Ticket, ticket_id)
        assert persisted_ticket is not None
        generated_draft = persisted_ticket.generated_response
        assert generated_draft == payload["generated_response"]
        assert persisted_ticket.final_response is None
        assert persisted_ticket.status == "open"

    human_edited_response = (
        "I reviewed the guide. Please fully quit the Northstar VPN client, reopen "
        "it, and select Reconnect once. If NET-104 returns, record the client "
        "version and contact support."
    )
    approved = client.post(
        f"/api/tickets/{ticket_id}/final-response",
        json={"final_response": human_edited_response},
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["final_response"] == human_edited_response
    assert approved.json()["status"] == "resolved"
    assert approved.json()["generated_response"] == generated_draft

    with client.app.state.session_factory() as session:
        persisted_ticket = session.get(Ticket, ticket_id)
        assert persisted_ticket is not None
        assert persisted_ticket.final_response == human_edited_response
        assert persisted_ticket.generated_response == generated_draft
        assert persisted_ticket.status == "resolved"
        assert session.get(TicketRAGRun, payload["rag_run"]["id"]) is not None
        source_count = session.scalar(
            select(func.count())
            .select_from(TicketRAGSource)
            .where(TicketRAGSource.rag_run_id == payload["rag_run"]["id"])
        )
        assert source_count == len(source_snapshots)


def test_local_password_recovery_ml_rag_and_approval(local_e2e_client) -> None:
    client, settings, database_path = local_e2e_client
    assert settings.knowledge_storage_dir.resolve().is_relative_to(database_path.parent.resolve())
    assert settings.faiss_index_dir.resolve().is_relative_to(database_path.parent.resolve())
    guide = (
        "Password recovery guide. If you forgot your account password and need to reset it "
        "to access your account, use the official password-reset flow. Select Forgot password "
        "on the sign-in page and follow the instructions sent through your verified recovery "
        "channel. Contact account support if the reset cannot be completed. Never share passwords."
    )
    uploaded = client.post("/api/knowledge/documents", files={"file": ("synthetic-password-recovery.txt", guide.encode(), "text/plain")})
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]
    assert client.post(f"/api/knowledge/documents/{document_id}/process").json()["document"]["processing_status"] == "processed"
    started = perf_counter()
    embedding = client.post(f"/api/knowledge/documents/{document_id}/embed")
    embedding_ms = (perf_counter() - started) * 1000
    assert embedding.status_code == 200 and embedding.json()["status"] == "completed", embedding.text
    assert client.post("/api/knowledge/index/sync").status_code == 200
    created = client.post("/api/tickets", json={"customer_name": "Synthetic Customer", "subject": "Forgot account password", "description": "I forgot my password and need to reset it to access my account.", "category": "general_inquiry", "priority": "medium"})
    assert created.status_code == 201, created.text
    ticket_id = created.json()["id"]
    started = perf_counter()
    prediction = client.post(f"/api/tickets/{ticket_id}/predict-solution")
    prediction_ms = (perf_counter() - started) * 1000
    assert prediction.status_code == 200 and prediction.json()["abstained"] is False, prediction.text
    assert client.get(f"/api/tickets/{ticket_id}").json()["predicted_solution"] == prediction.json()["predicted_solution"]
    started = perf_counter()
    generated = client.post(f"/api/tickets/{ticket_id}/generate-rag-response")
    generation_ms = (perf_counter() - started) * 1000
    assert generated.status_code == 200, generated.text
    payload = generated.json()
    assert payload["rag_run"]["status"] == "completed"
    assert payload["retrieval_assessment"] == "results_available"
    assert any(source["document_filename"] == "synthetic-password-recovery.txt" and source["included_in_prompt"] for source in payload["rag_run"]["sources"])
    assert payload["generated_response"].strip()
    reviewed = client.get(f"/api/tickets/{ticket_id}").json()
    assert reviewed["final_response"] is None
    edited = "Please use the Forgot password option on the sign-in page and follow the recovery instructions. Contact account support if you cannot complete the reset."
    approved = client.post(f"/api/tickets/{ticket_id}/final-response", json={"final_response": edited, "expected_updated_at": reviewed["updated_at"], "expected_review_token": reviewed["review_token"]})
    assert approved.status_code == 200, approved.text
    reopened = client.get(f"/api/tickets/{ticket_id}").json()
    assert reopened["status"] == "resolved" and reopened["final_response"] == edited
    assert reopened["predicted_solution"] == prediction.json()["predicted_solution"]
    print(f"Password workflow timings (in-process TestClient): embedding={embedding_ms:.2f} ms, ML={prediction_ms:.2f} ms, RAG and Ollama={generation_ms:.2f} ms")
    print(f"Password workflow similarity={prediction.json()['similarity']}; draft={payload['generated_response']}")