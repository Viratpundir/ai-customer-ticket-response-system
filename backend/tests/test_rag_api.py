import json
from collections.abc import Iterator, Sequence
from hashlib import sha256
import struct
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.main import create_app
from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import CurrentDocumentEmbedding, DocumentEmbeddingVersion
from app.models.dynamic_field import DynamicField
from app.models.knowledge_document import KnowledgeDocument
from app.models.rag import TicketRAGRun, TicketRAGSource
from app.models.ticket import Ticket
from app.models.ticket_field_value import TicketFieldValue
from app.schemas.rag import TicketRAGRetrievedSource, TicketRAGRetrievalRead
from app.services.document_embeddings import _configuration_fingerprint
from app.services.ollama_client import (
    OllamaGenerationTimeoutError,
    OllamaModelMissingError,
    OllamaUnavailableError,
)
from app.services.rag_orchestrator import TicketRAGOrchestrationError
from app.services.ticket_retrieval import (
    TicketRetrievalEmbeddingError,
    TicketRetrievalIndexUnavailableError,
)
from app.services.vector_index import rebuild_local_index


class FakeEmbeddingProvider:
    model_name = "test/all-MiniLM-L6-v2"
    model_revision = "test-revision"
    artifact_fingerprint = "a" * 64
    dimension = 384
    max_input_tokens = 256

    def embed_chunks(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        window_overlap_tokens: int,
    ) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]


class FakeOllamaClient:
    model = "llama3.2:3b"

    def __init__(self, response: str | None = None, error: Exception | None = None):
        self.response = response or json.dumps(
            {
                "customer_response": "I understand the connection issue. Try restarting the client.",
                "source_references": ["S1"],
                "human_investigation_recommended": False,
                "insufficient_evidence": False,
            }
        )
        self.error = error
        self.prompts: list[str] = []

    async def generate(self, prompt: str, **kwargs: object):
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(response=self.response, duration_seconds=0.01)


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'rag_api_test.db'}",
        faiss_index_dir=tmp_path / "faiss",
        knowledge_storage_dir=tmp_path / "knowledge",
        rag_retrieval_min_similarity=0.5,
    )
    with TestClient(create_app(settings)) as test_client:
        test_client.app.state.embedding_provider = FakeEmbeddingProvider()
        test_client.app.state.ollama_client = FakeOllamaClient()
        yield test_client


def seed_ticket(client: TestClient) -> tuple[Ticket, KnowledgeDocument, DocumentChunk]:
    with client.app.state.session_factory() as session:
        ticket = Ticket(
            ticket_number="TKT-RAG-API-TEST",
            customer_name="Private API Customer",
            subject="VPN connection fails",
            description="The VPN client returns NET-104 after reconnecting.",
            category="technical_issue",
            priority="high",
            generated_response="Previous draft must survive failures.",
            final_response="Approved final response remains untouched.",
            status="in_progress",
        )
        document = KnowledgeDocument(
            document_name="VPN Support Guide",
            original_filename="vpn-support-guide.txt",
            storage_path="/private/storage/vpn-support-guide.txt",
            file_type="txt",
            file_size=100,
            sha256_hash=sha256(b"vpn-support-guide").hexdigest(),
            processing_status="processed",
        )
        session.add_all([ticket, document])
        session.flush()
        chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            chunk_text="Restart the VPN client and retry the connection.",
            page_number=2,
            token_count=9,
        )
        session.add(chunk)
        session.commit()
        session.refresh(ticket)
        session.refresh(document)
        session.refresh(chunk)
        return ticket, document, chunk


def retrieval_for(
    document: KnowledgeDocument,
    chunk: DocumentChunk,
    *,
    assessment: str = "results_available",
    relevance_assessed: bool = True,
    threshold_met: bool | None = True,
) -> TicketRAGRetrievalRead:
    results = []
    if assessment != "no_indexed_knowledge":
        results.append(
            TicketRAGRetrievedSource(
                chunk_id=chunk.id,
                document_id=document.id,
                document_filename=document.original_filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                chunk_text=chunk.chunk_text,
                rank=1,
                similarity_score=0.88,
                embedding_version_id=5,
                faiss_generation_id="generation-api-test",
            )
        )
    return TicketRAGRetrievalRead(
        assessment=assessment,
        results=results,
        top_k=5,
        candidate_limit=50,
        indexed_vector_count=len(results),
        faiss_generation_id="generation-api-test",
        similarity_threshold=0.5 if relevance_assessed else None,
        relevance_assessed=relevance_assessed,
        similarity_threshold_met=threshold_met,
        embedding_duration_ms=4,
        retrieval_duration_ms=6,
    )


def mock_retrieval(monkeypatch, result: TicketRAGRetrievalRead, captured=None) -> None:
    def retrieve(session, query, provider, settings, **kwargs):
        if captured is not None:
            captured["query"] = query
            captured["provider"] = provider
        return result

    monkeypatch.setattr("app.services.rag_orchestrator.retrieve_ticket_knowledge", retrieve)


def test_rag_snapshot_survives_new_application_and_human_edits(client, monkeypatch):
    ticket, document, chunk = seed_ticket(client)
    mock_retrieval(monkeypatch, retrieval_for(document, chunk))
    generated = client.post(f"/api/tickets/{ticket.id}/generate-rag-response").json()
    assert generated["accepted_evidence"][0]["source_id"] == "S1"
    latest = client.get(f"/api/tickets/{ticket.id}").json()
    approved = client.post(f"/api/tickets/{ticket.id}/final-response", json={
        "final_response": "An explicitly reviewed different final response.",
        "replace_existing": True,
        "expected_updated_at": latest["updated_at"],
        "expected_review_token": latest["review_token"],
    })
    assert approved.status_code == 200
    with TestClient(create_app(client.app.state.settings)) as restarted:
        history = restarted.get(f"/api/tickets/{ticket.id}/rag-response")
        assert history.status_code == 200
        assert history.json()["response"] == generated
        assert restarted.get(f"/api/tickets/{ticket.id}").json()["final_response"] == approved.json()["final_response"]
    assert generated["generated_response"] != approved.json()["final_response"]


def test_history_preserves_last_saved_result_when_latest_attempt_fails(client, monkeypatch):
    ticket, document, chunk = seed_ticket(client)
    mock_retrieval(monkeypatch, retrieval_for(document, chunk))
    saved = client.post(f"/api/tickets/{ticket.id}/generate-rag-response").json()
    client.app.state.ollama_client = FakeOllamaClient(error=OllamaUnavailableError())
    failure = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")
    assert failure.status_code == 503
    assert failure.json()["error_code"] == "ollama_unavailable"
    history = client.get(f"/api/tickets/{ticket.id}/rag-response").json()
    assert history["latest_run"]["status"] == "failed"
    assert history["latest_run"]["error_code"] == "ollama_unavailable"
    assert len(history["latest_run"]["generation_attempts"]) == 1
    attempt = history["latest_run"]["generation_attempts"][0]
    assert set(attempt) == {"request_id", "attempt", "validated", "validation_error"}
    assert history["latest_run"]["audit_persisted"] is True
    assert attempt["validation_error"] == "ollama_unavailable"
    assert not attempt["validated"]
    assert history["response"] == saved


def test_failed_citation_attempts_are_available_after_restart(client, monkeypatch):
    ticket, document, chunk = seed_ticket(client)
    mock_retrieval(monkeypatch, retrieval_for(document, chunk))
    saved = client.post(f"/api/tickets/{ticket.id}/generate-rag-response").json()
    original = json.dumps({
        "customer_response": "Restart the VPN client and retry the connection.",
        "source_references": [],
        "human_investigation_recommended": True,
        "insufficient_evidence": False,
    })
    client.app.state.ollama_client = FakeOllamaClient(response=original)
    failed = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")
    assert failed.status_code == 502
    assert failed.json()["error_code"] == "missing_required_citations"
    with TestClient(create_app(client.app.state.settings)) as restarted:
        history = restarted.get(f"/api/tickets/{ticket.id}/rag-response").json()
        attempts = history["latest_run"]["generation_attempts"]
        assert len(attempts) == 2
        assert all(set(attempt) == {"request_id", "attempt", "validated", "validation_error"} for attempt in attempts)
        assert all(attempt["validation_error"] == "missing_required_citations" for attempt in attempts)
        assert history["response"] == saved
        with restarted.app.state.session_factory() as session:
            internal = session.get(TicketRAGRun, history["latest_run"]["id"]).result_snapshot
            assert all(attempt["raw_response"] == original for attempt in internal["generation_attempts"])


def test_public_generation_and_history_project_only_safe_attempt_metadata(client, monkeypatch):
    ticket, document, chunk = seed_ticket(client)
    mock_retrieval(monkeypatch, retrieval_for(document, chunk))
    original = json.dumps({
        "customer_response": "Restart the client. PRIVATE_REJECTED_REPLY",
        "source_references": [],
        "human_investigation_recommended": False,
        "insufficient_evidence": False,
    })
    correct = client.app.state.ollama_client.response
    replies = iter([original, correct])

    async def generate(prompt, **kwargs):
        return SimpleNamespace(response=next(replies), duration_seconds=0.01)

    monkeypatch.setattr(client.app.state.ollama_client, "generate", generate)
    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")
    assert response.status_code == 200
    public = response.json()
    history = client.get(f"/api/tickets/{ticket.id}/rag-response").json()
    for payload in [public, history["response"], history["latest_run"], history["latest_draft_run"]]:
        assert len(payload["generation_attempts"]) == 2
        assert all(
            set(attempt) == {"request_id", "attempt", "validated", "validation_error"}
            for attempt in payload["generation_attempts"]
        )
        assert "PRIVATE_REJECTED_REPLY" not in json.dumps(payload)
    with client.app.state.session_factory() as session:
        attempts = session.get(TicketRAGRun, public["rag_run"]["id"]).result_snapshot["generation_attempts"]
        assert [attempt["raw_response"] for attempt in attempts] == [original, correct]
        assert all("expected_answer" in attempt and attempt["allowed_source_ids"] == ["S1"] for attempt in attempts)
    schema = client.get("/openapi.json").json()["components"]["schemas"]["RAGGenerationAttemptPublic"]
    assert set(schema["properties"]) == {"request_id", "attempt", "validated", "validation_error"}


@pytest.mark.parametrize("citation_failure,failed_commits,error_type", [
    (False, {3}, SQLAlchemyError),
    (False, {3, 4}, SQLAlchemyError),
    (True, set(), SQLAlchemyError),
    (True, {3}, SQLAlchemyError),
    (False, {3, 4}, RuntimeError),
])
def test_api_distinguishes_recovered_and_unpersisted_audits(
    client, monkeypatch, citation_failure, failed_commits, error_type,
):
    ticket, document, chunk = seed_ticket(client)
    mock_retrieval(monkeypatch, retrieval_for(document, chunk))
    saved = client.post(f"/api/tickets/{ticket.id}/generate-rag-response").json()
    current = client.get(f"/api/tickets/{ticket.id}").json()
    approved = client.post(f"/api/tickets/{ticket.id}/final-response", json={
        "final_response": "Previously approved final response.",
        "replace_existing": True,
        "expected_updated_at": current["updated_at"],
        "expected_review_token": current["review_token"],
    })
    assert approved.status_code == 200
    if citation_failure:
        client.app.state.ollama_client.response = json.dumps({
            "customer_response": "Restart the client.",
            "source_references": [],
            "human_investigation_recommended": False,
            "insufficient_evidence": False,
        })
    commit = Session.commit
    calls = 0

    def failing_commit(session):
        nonlocal calls
        calls += 1
        if calls in failed_commits:
            raise error_type("Injected audit persistence failure")
        return commit(session)

    monkeypatch.setattr(Session, "commit", failing_commit)
    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")
    original_error = (
        "missing_required_citations" if citation_failure else
        "persistence_failed" if error_type is SQLAlchemyError else "rag_execution_failed"
    )
    recovery_commit = 3 if citation_failure else 4
    persisted = recovery_commit not in failed_commits
    body = response.json()
    assert response.status_code == (502 if citation_failure and persisted else 500)
    assert body["audit_persisted"] is persisted
    assert body["error_code"] == (original_error if persisted else "audit_persistence_failed")
    if persisted:
        assert "original_error_code" not in body
    else:
        assert body["original_error_code"] == original_error
        assert "not confirmed preserved" in body["detail"]
    history = client.get(f"/api/tickets/{ticket.id}/rag-response").json()
    assert history["response"] == saved
    assert history["latest_run"]["status"] == ("failed" if persisted else "generating")
    assert history["latest_run"]["audit_persisted"] == (True if persisted else None)
    with client.app.state.session_factory() as session:
        run = session.get(TicketRAGRun, history["latest_run"]["id"])
        if persisted:
            assert run.error_code == original_error
            attempts = run.result_snapshot["generation_attempts"]
            assert len(attempts) == (2 if citation_failure else 1)
            assert all(attempt["raw_response"] == client.app.state.ollama_client.response for attempt in attempts)
        else:
            assert run.result_snapshot is None
    retained = client.get(f"/api/tickets/{ticket.id}").json()
    assert retained["generated_response"] == current["generated_response"]
    assert retained["final_response"] == approved.json()["final_response"]


def test_history_legacy_records_do_not_invent_drafts_or_citations(client, monkeypatch):
    ticket, document, chunk = seed_ticket(client)
    mock_retrieval(monkeypatch, retrieval_for(document, chunk))
    saved = client.post(f"/api/tickets/{ticket.id}/generate-rag-response").json()
    with client.app.state.session_factory() as session:
        session.get(TicketRAGRun, saved["rag_run"]["id"]).result_snapshot = None
        session.commit()
    history = client.get(f"/api/tickets/{ticket.id}/rag-response").json()
    assert history["latest_draft_run"]["id"] == saved["rag_run"]["id"]
    assert history["response"] is None
    assert client.get("/api/tickets/999999/rag-response").status_code == 404


@pytest.mark.parametrize("reason", [
    "no_indexed_knowledge", "no_eligible_chunks", "threshold_not_configured",
    "relevance_not_assessed", "below_similarity_threshold", "model_insufficient_evidence",
])
def test_abstention_reports_actual_cause_and_restores_it(client, monkeypatch, reason):
    ticket, document, chunk = seed_ticket(client)
    retrieval = retrieval_for(document, chunk)
    if reason in ("no_indexed_knowledge", "no_eligible_chunks"):
        retrieval.assessment = reason
        retrieval.results = []
        retrieval.similarity_threshold = None
        retrieval.relevance_assessed = False
        retrieval.similarity_threshold_met = None
    elif reason in ("threshold_not_configured", "relevance_not_assessed"):
        retrieval.relevance_assessed = False
        retrieval.similarity_threshold_met = None
        retrieval.similarity_threshold = None if reason == "threshold_not_configured" else 0.5
    elif reason == "below_similarity_threshold":
        retrieval.raw_candidates = retrieval.results
        retrieval.results = []
        retrieval.assessment = "insufficient_evidence"
        retrieval.similarity_threshold_met = False
    else:
        client.app.state.ollama_client = FakeOllamaClient(response=json.dumps({
            "customer_response": "This needs further investigation.",
            "source_references": [],
            "human_investigation_recommended": True,
            "insufficient_evidence": True,
        }))
    mock_retrieval(monkeypatch, retrieval)
    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")
    assert response.status_code == 200, response.text
    assert response.json()["abstention_reason"] == reason
    assert response.json()["rag_run"]["status"] == "insufficient_evidence"
    if reason != "model_insufficient_evidence":
        assert not client.app.state.ollama_client.prompts
        assert response.json()["accepted_evidence"] == []
    assert client.get(f"/api/tickets/{ticket.id}/rag-response").json()["response"] == response.json()


def test_generate_rag_response_serializes_public_run_and_preserves_approval_fields(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticket, document, chunk = seed_ticket(client)
    client.app.state.settings.rag_allowed_dynamic_field_names = ["device_model"]
    capture: dict[str, object] = {}
    mock_retrieval(monkeypatch, retrieval_for(document, chunk), capture)
    field_values = client.app.state.session_factory
    with field_values() as session:
        active = DynamicField(
            field_name="device_model",
            field_label="Device model",
            field_type="text",
            is_active=True,
        )
        inactive = DynamicField(
            field_name="legacy_note",
            field_label="Legacy note",
            field_type="text",
            is_active=False,
        )
        session.add_all([active, inactive])
        session.flush()
        session.add_all(
            [
                TicketFieldValue(ticket_id=ticket.id, field_id=active.id, field_value="Router X"),
                TicketFieldValue(ticket_id=ticket.id, field_id=inactive.id, field_value="Private stale value"),
            ]
        )
        session.commit()

    provider = client.app.state.embedding_provider
    ollama = client.app.state.ollama_client
    response = client.post(
        f"/api/tickets/{ticket.id}/generate-rag-response",
        json={
            "approved_dynamic_field_names": [
                "device_model",
                "legacy_note",
                "not_approved",
            ]
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["generated_response"].startswith("I understand the connection")
    assert payload["retrieval_assessment"] == "results_available"
    assert payload["evidence_assessment"] == "available_for_review"
    assert payload["source_references"] == ["S1"]
    assert payload["rag_run"]["status"] == "completed"
    assert payload["rag_run"]["ticket_id"] == ticket.id
    assert payload["rag_run"]["embedding_duration_ms"] == 4
    assert payload["rag_run"]["retrieval_duration_ms"] == 6
    assert payload["rag_run"]["sources"][0]["document_filename"] == "vpn-support-guide.txt"
    assert payload["source_attributions"][0]["source_id"] == "S1"
    assert capture["provider"] is provider
    assert "Device model: Router X" in capture["query"]
    assert "Legacy note" not in capture["query"]
    assert "not_approved" not in capture["query"]
    assert "Private stale value" not in ollama.prompts[0]
    assert "storage_path" not in response.text
    assert "/private/storage" not in response.text
    assert "prompt" not in payload

    with client.app.state.session_factory() as session:
        persisted_ticket = session.get(Ticket, ticket.id)
        assert persisted_ticket.generated_response == payload["generated_response"]
        assert persisted_ticket.final_response == "Approved final response remains untouched."
        assert persisted_ticket.status == "in_progress"


def test_unallowlisted_and_sensitive_fields_never_enter_rag_context(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    ticket, document, chunk = seed_ticket(client)
    client.app.state.settings.rag_allowed_dynamic_field_names = ["email_address"]
    capture: dict[str, object] = {}
    mock_retrieval(monkeypatch, retrieval_for(document, chunk), capture)
    with client.app.state.session_factory() as session:
        device = DynamicField(field_name="device_model", field_label="Device model", field_type="text", is_active=True)
        email = DynamicField(field_name="email_address", field_label="Email address", field_type="text", is_active=True)
        session.add_all([device, email])
        session.flush()
        session.add_all([
            TicketFieldValue(ticket_id=ticket.id, field_id=device.id, field_value="PrivateDeviceValue"),
            TicketFieldValue(ticket_id=ticket.id, field_id=email.id, field_value="private@example.test"),
        ])
        session.commit()
    policy = client.get("/api/rag/context-policy")
    assert policy.status_code == 200
    assert policy.json()["allowed_dynamic_field_names"] == []
    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response", json={"approved_dynamic_field_names": ["device_model", "email_address"]})
    assert response.status_code == 200, response.text
    assert "PrivateDeviceValue" not in capture["query"]
    assert "private@example.test" not in capture["query"]
    assert "PrivateDeviceValue" not in client.app.state.ollama_client.prompts[-1]
    assert "private@example.test" not in client.app.state.ollama_client.prompts[-1]


def test_generate_rag_response_accepts_no_body(client: TestClient, monkeypatch) -> None:
    ticket, document, chunk = seed_ticket(client)
    mock_retrieval(monkeypatch, retrieval_for(document, chunk))

    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")

    assert response.status_code == 200
    assert response.json()["rag_run"]["id"] > 0


def test_public_endpoint_uses_real_deterministic_faiss_search(client: TestClient) -> None:
    ticket, _, chunk = seed_ticket(client)
    provider = client.app.state.embedding_provider
    settings = client.app.state.settings
    with client.app.state.session_factory() as session:
        fingerprint = _configuration_fingerprint(
            provider,
            batch_size=settings.embedding_batch_size,
            window_overlap_tokens=settings.embedding_window_overlap_tokens,
        )
        embedding = DocumentEmbeddingVersion(
            chunk_id=chunk.id,
            version_number=1,
            source_hash=sha256(chunk.chunk_text.encode("utf-8")).hexdigest(),
            model_name=provider.model_name,
            model_revision=provider.model_revision,
            config_fingerprint=fingerprint,
            dimension=384,
            vector_data=struct.pack("<384f", 1.0, *([0.0] * 383)),
        )
        session.add(embedding)
        session.flush()
        session.add(CurrentDocumentEmbedding(chunk_id=chunk.id, embedding_id=embedding.id))
        session.commit()
        rebuilt = rebuild_local_index(
            session,
            index_directory=settings.faiss_index_dir,
            dimension=384,
            batch_size=settings.faiss_index_batch_size,
        )

    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")

    assert rebuilt["vector_count"] == 1
    assert response.status_code == 200, response.text
    assert response.json()["retrieval_assessment"] == "results_available"
    assert response.json()["source_references"] == ["S1"]


def test_generate_rag_response_ticket_not_found(client: TestClient) -> None:
    response = client.post("/api/tickets/999/generate-rag-response")

    assert response.status_code == 404
    assert response.json()["detail"] == "Ticket not found."


@pytest.mark.parametrize(
    ("retrieval", "expected_run_status", "expected_assessment"),
    [
        ("empty", "insufficient_evidence", "no_retrieved_chunks"),
        ("unassessed", "insufficient_evidence", "unassessed"),
        ("insufficient", "insufficient_evidence", "insufficient_evidence"),
    ],
)
def test_no_eligible_unassessed_and_insufficient_evidence_return_safe_draft(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    retrieval: str,
    expected_run_status: str,
    expected_assessment: str,
) -> None:
    ticket, document, chunk = seed_ticket(client)
    if retrieval == "empty":
        result = retrieval_for(
            document,
            chunk,
            assessment="no_indexed_knowledge",
            relevance_assessed=False,
            threshold_met=None,
        )
    elif retrieval == "unassessed":
        result = retrieval_for(
            document, chunk, relevance_assessed=False, threshold_met=None
        )
    else:
        result = retrieval_for(
            document,
            chunk,
            assessment="insufficient_evidence",
            threshold_met=False,
        )
    mock_retrieval(monkeypatch, result)

    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")

    assert response.status_code == 200
    payload = response.json()
    assert payload["rag_run"]["status"] == expected_run_status
    assert payload["evidence_assessment"] == expected_assessment
    assert payload["rag_run"]["retrieval_sufficient"] is False
    assert payload["rag_run"]["human_investigation_recommended"] is True
    assert payload["source_references"] == []
    assert payload["generated_response"]
    assert client.app.state.ollama_client.prompts == []


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_detail"),
    [
        (TicketRetrievalEmbeddingError("private model path"), 503, "Embedding provider is unavailable."),
        (TicketRetrievalIndexUnavailableError("private FAISS path"), 503, "Knowledge index is unavailable."),
        (OllamaUnavailableError("private server detail"), 503, "Local generation service is unavailable."),
        (OllamaModelMissingError("private model details"), 409, "Configured local model is not installed."),
        (OllamaGenerationTimeoutError("private timeout detail"), 504, "Local generation timed out."),
    ],
)
def test_expected_provider_failures_are_mapped_without_leaking_details(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_status: int,
    expected_detail: str,
) -> None:
    ticket, document, chunk = seed_ticket(client)
    if isinstance(error, (TicketRetrievalEmbeddingError, TicketRetrievalIndexUnavailableError)):
        def fail_retrieval(*args, **kwargs):
            raise error

        monkeypatch.setattr("app.services.rag_orchestrator.retrieve_ticket_knowledge", fail_retrieval)
    else:
        mock_retrieval(monkeypatch, retrieval_for(document, chunk))
        client.app.state.ollama_client = FakeOllamaClient(error=error)

    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")

    assert response.status_code == expected_status
    assert response.json()["detail"] == expected_detail
    assert "private" not in response.text


@pytest.mark.parametrize(
    ("raw_response", "expected_status"),
    [
        ("invalid json", 502),
        (
            json.dumps(
                {
                    "customer_response": "Restart the VPN client and retry.",
                    "source_references": [],
                    "human_investigation_recommended": False,
                    "insufficient_evidence": False,
                }
            ),
            502,
        ),
        (
            json.dumps(
                {
                    "customer_response": "Use invented-guide.pdf on page 99.",
                    "source_references": [],
                    "human_investigation_recommended": False,
                    "insufficient_evidence": False,
                }
            ),
            502,
        ),
        (
            json.dumps(
                {
                    "customer_response": "Try the documented step.",
                    "source_references": ["S99"],
                    "human_investigation_recommended": False,
                    "insufficient_evidence": False,
                }
            ),
            502,
        ),
    ],
    ids=[
        "malformed-json",
        "missing-required-citation",
        "invented-source-metadata",
        "invalid-citation",
    ],
)
def test_invalid_model_output_returns_gateway_error_and_preserves_draft(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    raw_response: str,
    expected_status: int,
) -> None:
    ticket, document, chunk = seed_ticket(client)
    mock_retrieval(monkeypatch, retrieval_for(document, chunk))
    client.app.state.ollama_client = FakeOllamaClient(response=raw_response)

    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")

    assert response.status_code == expected_status
    assert "source" in response.json()["detail"].lower() or "format" in response.json()["detail"].lower()
    with client.app.state.session_factory() as session:
        persisted = session.get(Ticket, ticket.id)
        assert persisted.generated_response == "Previous draft must survive failures."
        assert persisted.final_response == "Approved final response remains untouched."
        assert persisted.status == "in_progress"


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"approved_dynamic_field_names": ["bad field name"]}, 422),
        ({"approved_dynamic_field_names": ["valid_name"] * 21}, 422),
        ({"approved_dynamic_field_names": ["same_name", "same_name"]}, 422),
        ({"approved_dynamic_field_names": ["valid_name"], "top_k": 100}, 422),
    ],
)
def test_rag_request_rejects_malformed_or_unsupported_options(
    client: TestClient,
    payload: dict[str, object],
    expected_status: int,
) -> None:
    response = client.post(
        "/api/tickets/999/generate-rag-response",
        json=payload,
    )

    assert response.status_code == expected_status


def test_route_maps_database_persistence_failure_to_generic_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticket, _, _ = seed_ticket(client)

    async def fail(*args, **kwargs):
        raise TicketRAGOrchestrationError("persistence_failed")

    monkeypatch.setattr("app.api.routes.tickets.orchestrate_ticket_rag", fail)
    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")

    assert response.status_code == 500
    assert response.json()["detail"] == "RAG result could not be saved."


def test_incomplete_component_coverage_returns_explicit_gateway_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticket, _, _ = seed_ticket(client)

    async def fail(*args, **kwargs):
        raise TicketRAGOrchestrationError("incomplete_request_coverage")

    monkeypatch.setattr("app.api.routes.tickets.orchestrate_ticket_rag", fail)
    response = client.post(f"/api/tickets/{ticket.id}/generate-rag-response")
    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Local model could not establish complete request coverage. "
        "No draft was saved; retry or review manually."
    )
    assert client.get(f"/api/tickets/{ticket.id}").json()["generated_response"] == (
        "Previous draft must survive failures."
    )