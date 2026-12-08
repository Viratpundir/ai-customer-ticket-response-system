import asyncio
import json
import os
from collections.abc import Sequence
from hashlib import sha256
import struct
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.db.init_db import initialize_database
from app.db.session import create_database_engine, create_session_factory
from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import (
    CurrentDocumentEmbedding,
    DocumentEmbeddingVersion,
)
from app.models.dynamic_field import DynamicField
from app.models.knowledge_document import KnowledgeDocument
from app.models.rag import TicketRAGRun, TicketRAGSource
from app.models.ticket import Ticket
from app.models.ticket_field_value import TicketFieldValue
from app.schemas.rag import TicketRAGContextSource, TicketRAGRetrievedSource, TicketRAGRetrievalRead
from app.schemas.rag_prompt import TicketRAGPromptPackage
from app.services.document_embeddings import _configuration_fingerprint
from app.services.ollama_client import (
    OllamaGenerationTimeoutError,
    OllamaModelMissingError,
    OllamaUnavailableError,
)
from app.services.rag_orchestrator import (
    SAFE_INVESTIGATION_RESPONSE,
    TicketRAGNotFoundError,
    TicketRAGOrchestrationError,
    _generate_validated_response,
    orchestrate_ticket_rag,
)
from app.services.rag_request_coverage import request_components
from app.services.rag_prompt import InvalidRAGContextError, RAGPromptTooLargeError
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
    def __init__(
        self,
        response: str | None = None,
        error: Exception | None = None,
        responses: list[str] | None = None,
    ):
        self.response = response or json.dumps(
            {
                "customer_response": (
                    "I understand the VPN connection fails with NET-104. "
                    "The support guide recommends restarting the client."
                ),
                "source_references": ["S1"],
                "human_investigation_recommended": False,
                "insufficient_evidence": False,
            }
        )
        self.error = error
        self.responses = list(responses or [])
        self.prompts: list[str] = []
        self.options: list[dict[str, object]] = []

    async def generate(self, prompt: str, **kwargs: object):
        self.prompts.append(prompt)
        self.options.append(kwargs)
        if self.error is not None:
            raise self.error
        response = self.responses.pop(0) if self.responses else self.response
        return SimpleNamespace(response=response, duration_seconds=0.01)


@pytest.fixture
def orchestrator_env(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'rag_orchestrator_test.db'}",
        faiss_index_dir=tmp_path / "faiss",
        knowledge_storage_dir=tmp_path / "knowledge",
        rag_retrieval_min_similarity=0.5,
    )
    engine = create_database_engine(settings.database_url)
    initialize_database(engine)
    factory = create_session_factory(engine)
    yield factory, settings
    engine.dispose()


@pytest.mark.parametrize("defect", [
    "empty", "missing_mapping", "mismatched_id", "duplicate_ids",
    "duplicate_mappings", "excluded_mapping", "malformed_id",
])
def test_supported_component_preflight_rejects_invalid_sources_without_ollama(orchestrator_env, defect):
    _, settings = orchestrator_env
    source = TicketRAGContextSource(
        source_id="S1", chunk_id=1, document_id=1, document_filename="guide.md",
        chunk_index=0, rank=1, similarity_score=0.9, included_in_prompt=True,
    )
    prompt = TicketRAGPromptPackage(
        prompt="Verified component evidence", system_instructions="Use only evidence.",
        user_content="Recover my password.", allowed_source_ids=["S1"], source_mappings=[source],
        retrieval_assessment="results_available", evidence_assessment="available_for_review",
        relevance_assessed=True, similarity_threshold_met=True,
        max_prompt_chars=12000, prompt_char_count=27,
    )
    if defect == "empty":
        prompt.allowed_source_ids = []
        prompt.source_mappings = []
    elif defect == "missing_mapping":
        prompt.source_mappings = []
    elif defect == "mismatched_id":
        prompt.allowed_source_ids = ["S2"]
    elif defect == "duplicate_ids":
        prompt.allowed_source_ids = ["S1", "S1"]
    elif defect == "duplicate_mappings":
        prompt.source_mappings = [source, source]
    elif defect == "excluded_mapping":
        prompt.source_mappings = [source.model_copy(update={"included_in_prompt": False})]
    else:
        prompt.allowed_source_ids = ["INVALID"]
        prompt.source_mappings = [source.model_copy(update={"source_id": "INVALID"})]
    ollama = FakeOllamaClient()
    attempts = []
    with pytest.raises(InvalidRAGContextError):
        asyncio.run(_generate_validated_response(
            ollama, prompt, settings, attempts=attempts, request_id="R1",
            require_citations=True, expected_answer="Use the official recovery link.",
        ))
    assert ollama.prompts == []
    assert ollama.options == []
    assert attempts == []


def create_ticket(session, *, generated_response: str = "Previously generated draft") -> Ticket:
    ticket = Ticket(
        ticket_number="TKT-ORCHESTRATOR-TEST",
        customer_name="Private Customer",
        subject="VPN connection fails",
        description="The client returns NET-104 after reconnecting.",
        category="technical_issue",
        priority="high",
        predicted_solution="Restart the VPN client and collect the error details.",
        generated_response=generated_response,
        final_response="Already approved final response",
        status="in_progress",
    )
    session.add(ticket)
    session.commit()
    session.refresh(ticket)
    return ticket


def create_sources(session, texts: list[str]) -> list[tuple[KnowledgeDocument, DocumentChunk]]:
    rows = []
    for index, text in enumerate(texts, start=1):
        document = KnowledgeDocument(
            document_name=f"Support guide {index}",
            original_filename=f"support-guide-{index}.txt",
            storage_path=f"/private/storage/support-guide-{index}.txt",
            file_type="txt",
            file_size=100,
            sha256_hash=sha256(f"document-{index}".encode()).hexdigest(),
            processing_status="processed",
        )
        session.add(document)
        session.flush()
        chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            chunk_text=text,
            page_number=index,
            token_count=max(1, len(text.split())),
        )
        session.add(chunk)
        session.flush()
        rows.append((document, chunk))
    session.commit()
    return rows


def add_current_embedding(
    session,
    settings: Settings,
    provider: FakeEmbeddingProvider,
    chunk: DocumentChunk,
) -> None:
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


def make_retrieval(
    rows: list[tuple[KnowledgeDocument, DocumentChunk]],
    *,
    assessment: str = "results_available",
    relevance_assessed: bool = True,
    similarity_threshold_met: bool | None = True,
) -> TicketRAGRetrievalRead:
    return TicketRAGRetrievalRead(
        assessment=assessment,
        results=[
            TicketRAGRetrievedSource(
                chunk_id=chunk.id,
                document_id=document.id,
                document_filename=document.original_filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                chunk_text=chunk.chunk_text,
                rank=rank,
                similarity_score=0.88 - rank / 100,
                embedding_version_id=rank + 100,
                faiss_generation_id="generation-orchestration-test",
            )
            for rank, (document, chunk) in enumerate(rows, start=1)
        ],
        top_k=5,
        candidate_limit=50,
        faiss_generation_id="generation-orchestration-test",
        similarity_threshold=0.5,
        relevance_assessed=relevance_assessed,
        similarity_threshold_met=similarity_threshold_met,
        embedding_duration_ms=7,
        retrieval_duration_ms=11,
    )


def mock_retrieval(monkeypatch, result: TicketRAGRetrievalRead, *, component_results=None):
    captured: dict[str, object] = {}
    pending = iter([result, *(component_results or [])])

    def retrieve(session, query, provider, settings, **kwargs):
        captured["query"] = query
        captured["provider"] = provider
        return next(pending, result)

    monkeypatch.setattr("app.services.rag_orchestrator.retrieve_ticket_knowledge", retrieve)
    return captured


def execute(session, ticket_id: int, settings: Settings, ollama: FakeOllamaClient, **kwargs):
    return asyncio.run(
        orchestrate_ticket_rag(
            session,
            ticket_id,
            FakeEmbeddingProvider(),
            ollama,
            settings,
            **kwargs,
        )
    )


def test_demo_snapshot_labels_mode_and_excludes_unverified_ml_from_query(orchestrator_env, monkeypatch):
    factory, settings = orchestrator_env
    monkeypatch.setattr(settings, "rag_demo_mode_enabled", True)
    monkeypatch.setattr(settings, "rag_demo_profile", "synthetic-ten-v1")
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, [
            "The approved VPN procedure is to reopen the client.",
            "An irrelevant payment guide must not support this response.",
        ])
        retrieval = make_retrieval(rows[:1])
        retrieval.raw_candidates = make_retrieval(rows).results
        capture = mock_retrieval(monkeypatch, retrieval)
        result = execute(session, ticket.id, settings, FakeOllamaClient())
        assert result.execution_mode.mode == "synthetic_demo"
        assert result.generation_called is True
        assert result.citation_validation_status == "validated"
        assert ticket.predicted_solution not in capture["query"]
        run = session.get(TicketRAGRun, result.run_id)
        assert run.result_snapshot["execution_mode"]["profile"] == "synthetic-ten-v1"
        assert result.excluded_evidence[0].chunk_id == rows[1][1].id
        assert run.result_snapshot["excluded_evidence"][0]["chunk_id"] == rows[1][1].id
        assert ticket.final_response == "Already approved final response"
        assert settings.rag_retrieval_min_similarity == 0.5


@pytest.mark.parametrize("references", [["S99"], ["S2"], ["S1", "S1"], [], ["[S1]"]])
def test_demo_rejects_all_invalid_citation_forms(orchestrator_env, monkeypatch, references):
    factory, settings = orchestrator_env
    monkeypatch.setattr(settings, "rag_demo_mode_enabled", True)
    monkeypatch.setattr(settings, "rag_demo_profile", "synthetic-ten-v1")
    ollama = FakeOllamaClient(response=json.dumps({
        "customer_response": "Restart the approved VPN client.",
        "source_references": references,
        "human_investigation_recommended": False,
        "insufficient_evidence": False,
    }))
    with factory() as session:
        ticket = create_ticket(session)
        text = "The approved VPN procedure is to reopen the client."
        rows = create_sources(session, [text, text] if references == ["S2"] else [text])
        mock_retrieval(monkeypatch, make_retrieval(rows))
        with pytest.raises(TicketRAGOrchestrationError):
            execute(session, ticket.id, settings, ollama)
        session.refresh(ticket)
        assert ticket.generated_response == "Previously generated draft"
        assert ticket.final_response == "Already approved final response"


def test_demo_unrelated_query_ignores_misleading_ml_and_never_generates(orchestrator_env, monkeypatch):
    factory, settings = orchestrator_env
    monkeypatch.setattr(settings, "rag_demo_mode_enabled", True)
    monkeypatch.setattr(settings, "rag_demo_profile", "synthetic-ten-v1")
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        ticket.subject = "How do I grow tomatoes?"
        ticket.description = "I need gardening advice."
        ticket.predicted_solution = "Use the official password recovery option."
        session.commit()
        capture = mock_retrieval(monkeypatch, make_retrieval(
            [], assessment="no_indexed_knowledge", relevance_assessed=False,
            similarity_threshold_met=None,
        ))
        result = execute(session, ticket.id, settings, ollama)
        assert "password" not in capture["query"]
        assert ollama.prompts == []
        assert result.generation_called is False
        assert result.status == "insufficient_evidence"
        assert result.source_references == []


def _multipart_ticket(session, settings, monkeypatch):
    monkeypatch.setattr(settings, "rag_demo_mode_enabled", True)
    ticket = create_ticket(session)
    ticket.subject = "Password recovery"
    ticket.description = "How do I reset my password? Also confirm my refund arrival date."
    session.commit()
    return ticket


def _coverage(*rows):
    return json.dumps({"requests": [
        {"request_id": request_id, "status": status, "source_references": references}
        for request_id, status, references in rows
    ]})


def _component_answer(text, references, insufficient=False):
    return json.dumps({
        "customer_response": text, "source_references": references,
        "human_investigation_recommended": True, "insufficient_evidence": insufficient,
    })


def _component_evidence(text="", references=()):
    return json.dumps({"supporting_quote": text, "source_references": list(references)})


def _no_component_evidence():
    return make_retrieval(
        [], assessment="no_indexed_knowledge", relevance_assessed=False, similarity_threshold_met=None,
    )


def test_multipart_partial_preserves_original_and_explicitly_abstains(orchestrator_env, monkeypatch):
    factory, settings = orchestrator_env
    original = "Open the official sign-in page and select Forgot password."
    ollama = FakeOllamaClient(responses=[
        _component_evidence(original, ["S1"]),
        _component_answer(original, ["S1"]),
    ])
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        rows = create_sources(session, [original])
        retrieval = make_retrieval(rows)
        mock_retrieval(monkeypatch, retrieval, component_results=[retrieval, _no_component_evidence()])
        result = execute(session, ticket.id, settings, ollama)
        run = session.get(TicketRAGRun, result.run_id)
        assert result.original_generated_response == original
        assert result.component_drafts[0].generated_response == original
        assert original in result.generated_response
        assert "refund arrival date" in result.generated_response
        assert "cannot confirm" in result.generated_response
        assert result.request_coverage[1].source_references == []
        assert result.source_references == ["S1"]
        assert result.status == "completed" and not result.retrieval_sufficient
        assert result.human_investigation_recommended
        assert run.result_snapshot["original_generated_response"] == original
        assert run.result_snapshot["generated_response"] == result.generated_response
        assert run.result_snapshot["accepted_evidence"] == [part.model_dump() for part in result.accepted_evidence]
        assert ticket.final_response == "Already approved final response"
        assert "refund arrival date" not in ollama.prompts[-1]


@pytest.mark.parametrize("model_flag", [False, True])
@pytest.mark.parametrize("text", [
    "We cannot confirm approval or a processing date until the eligibility review is complete.",
    "Your request needs review before an eligibility decision.",
    "Please provide the order reference so support can investigate.",
])
def test_review_only_draft_cannot_disable_investigation_in_snapshot(
    orchestrator_env, monkeypatch, model_flag, text,
):
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(response=json.dumps({
        "customer_response": text, "source_references": ["S1"],
        "human_investigation_recommended": model_flag, "insufficient_evidence": False,
    }))
    with factory() as session:
        ticket = create_ticket(session)
        mock_retrieval(monkeypatch, make_retrieval(create_sources(session, ["Refund eligibility requires review."])))
        result = execute(session, ticket.id, settings, ollama)
        assert result.human_investigation_recommended is True
        run = session.get(TicketRAGRun, result.run_id)
        assert run.human_investigation_recommended is True
        assert run.result_snapshot["human_investigation_recommended"] is True
        with factory() as reloaded:
            persisted = reloaded.get(TicketRAGRun, result.run_id)
            assert persisted.human_investigation_recommended is True
            assert persisted.result_snapshot["human_investigation_recommended"] is True
        assert result.generated_response == text
        assert result.source_references == ["S1"]
        assert ticket.final_response == "Already approved final response"
        assert len(ollama.prompts) == 1


def test_multipart_both_supported_receive_independent_cited_drafts(orchestrator_env, monkeypatch):
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(responses=[
        _component_evidence("Select Forgot password on the official sign-in page.", ["S1"]),
        _component_answer("Select Forgot password on the official sign-in page.", ["S1"]),
        _component_evidence("Request a new reset link if the old link has expired.", ["S2"]),
        _component_answer("Request a new reset link if the old link has expired.", ["S2"]),
    ])
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        ticket.description = "How do I reset my password? What if the reset link expired?"
        rows = create_sources(session, [
            "Select Forgot password on the official sign-in page.",
            "Request a new reset link if the old link has expired.",
        ])
        mock_retrieval(monkeypatch, make_retrieval(rows), component_results=[
            make_retrieval(rows[:1]), make_retrieval(rows[1:]),
        ])
        result = execute(session, ticket.id, settings, ollama)
        assert [part.status for part in result.request_coverage] == ["supported", "supported"]
        assert len(result.component_drafts) == 2
        assert result.source_references == ["S1", "S2"]
        assert result.retrieval_sufficient
        assert "Select Forgot password" in result.generated_response
        assert "Request a new reset link" in result.generated_response
        assert "Unsupported request" not in result.generated_response
        assert len(ollama.prompts) == 4
        assert "expired" not in json.loads(ollama.prompts[0])["question"]
        assert result.request_coverage[1].retrieval.evidence_sufficient


@pytest.mark.parametrize("invalid_kind,expected_error", [
    ("missing", "missing_required_citations"),
    ("paraphrase", "malformed_model_output"),
    ("other_component", "invalid_citations"),
])
def test_component_correction_is_scoped_and_preserves_original_attempt(
    orchestrator_env, monkeypatch, invalid_kind, expected_error,
):
    factory, settings = orchestrator_env
    first = "Check your inbox and spam folder for the reset message."
    second = "Reset links may expire. Request a new reset message."
    invalid = _component_answer(
        "Contact support to request a reset message." if invalid_kind == "paraphrase" else second,
        [] if invalid_kind == "missing" else ["S1"] if invalid_kind == "other_component" else ["S2"],
    )
    valid = _component_answer(second, ["S2"])
    ollama = FakeOllamaClient(responses=[
        _component_evidence(first, ["S1"]), _component_answer(first, ["S1"]),
        _component_evidence(second, ["S2"]), invalid, valid,
    ])
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        ticket.description = "Which folders should I check? What if the reset link expired?"
        rows = create_sources(session, [first, second])
        mock_retrieval(monkeypatch, make_retrieval(rows), component_results=[
            make_retrieval(rows[:1]), make_retrieval(rows[1:]),
        ])
        result = execute(session, ticket.id, settings, ollama)
        assert result.source_references == ["S1", "S2"]
        assert result.component_drafts[1].generated_response == second
        assert result.original_generated_response == f"{first}\n\n{second}"
        assert result.human_investigation_recommended is True
        assert ticket.final_response == "Already approved final response"
        assert len(ollama.prompts) == 5
        assert "COMPONENT RESPONSE FORMAT CORRECTION" in ollama.prompts[-1]
        assert "An empty source_references array is allowed" not in ollama.prompts[-1]
        assert invalid not in ollama.prompts[-1]
        schema = ollama.options[-1]["response_schema"]
        assert isinstance(schema, dict)
        assert schema["properties"]["customer_response"]["const"] == second
        assert schema["properties"]["source_references"]["items"]["enum"] == ["S2"]
        assert schema["properties"]["source_references"]["minItems"] == 1
        failed, recovered = result.generation_attempts[-2:]
        assert failed.request_id == recovered.request_id == "R2"
        assert failed.attempt == 1 and recovered.attempt == 2
        assert failed.raw_response == invalid and failed.validation_error == expected_error
        assert not failed.validated
        assert recovered.raw_response == valid and recovered.validated
        assert json.loads(recovered.raw_response)["source_references"] == result.component_drafts[1].source_references
        run = session.get(TicketRAGRun, result.run_id)
        assert run.result_snapshot["generation_attempts"] == [
            attempt.model_dump() for attempt in result.generation_attempts
        ]


def test_unsupported_first_component_and_combined_query_cannot_block_supported_second(
    orchestrator_env, monkeypatch,
):
    factory, settings = orchestrator_env
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        ticket.description = "Can you confirm my refund arrival date? How do I reset my password?"
        rows = create_sources(session, ["Use the official password recovery option."])
        insufficient = _no_component_evidence()
        mock_retrieval(monkeypatch, insufficient, component_results=[insufficient, make_retrieval(rows)])
        ollama = FakeOllamaClient(responses=[
            _component_evidence("Use the official password recovery option.", ["S1"]),
            _component_answer("Use the official password recovery option.", ["S1"]),
        ])
        result = execute(session, ticket.id, settings, ollama)
        assert [part.status for part in result.request_coverage] == ["unsupported", "supported"]
        assert "Use the official password recovery option." in result.generated_response
        assert "cannot confirm" in result.generated_response
        assert result.source_references == ["S1"]
        assert result.status == "completed" and not result.retrieval_sufficient
        assert result.retrieval_assessment == "partial"
        assert len(ollama.prompts) == 2


def test_component_quote_cannot_borrow_a_different_accepted_sources_text(orchestrator_env, monkeypatch):
    factory, settings = orchestrator_env
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        rows = create_sources(session, ["Password recovery instructions.", "A different source's answer."])
        mock_retrieval(monkeypatch, make_retrieval(rows))
        ollama = FakeOllamaClient(response=_component_evidence("A different source's answer.", ["S1"]))
        with pytest.raises(TicketRAGOrchestrationError) as error:
            execute(session, ticket.id, settings, ollama)
        assert error.value.error_code == "incomplete_request_coverage"
        assert ticket.generated_response == "Previously generated draft"


def test_cited_component_cannot_add_steps_beyond_its_verified_passage(orchestrator_env, monkeypatch):
    factory, settings = orchestrator_env
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        quote = "Request a new reset link."
        mock_retrieval(monkeypatch, make_retrieval(create_sources(session, [quote])))
        added_step = _component_answer(f"{quote} Contact an external account vendor.", ["S1"])
        ollama = FakeOllamaClient(responses=[
            _component_evidence(quote, ["S1"]), added_step, added_step,
        ])
        with pytest.raises(TicketRAGOrchestrationError) as error:
            execute(session, ticket.id, settings, ollama)
        assert error.value.error_code == "malformed_model_output"
        assert len(ollama.prompts) == 3
        assert ticket.generated_response == "Previously generated draft"
        assert ticket.final_response == "Already approved final response"


@pytest.mark.parametrize("description", [
    "How do I reset my password and when will my refund arrive?",
    "How do I reset my password?\nConfirm my refund arrival date.",
    "How do I reset my password? Also confirm my refund arrival date.",
])
def test_explicit_multipart_boundaries_preserve_both_requests(orchestrator_env, monkeypatch, description):
    _, settings = orchestrator_env
    monkeypatch.setattr(settings, "rag_demo_mode_enabled", True)
    ticket = Ticket(description=description)
    parts = request_components(ticket, settings)
    assert len(parts) == 2
    assert "password" in parts[0].request_text
    assert "refund" in parts[1].request_text
    monkeypatch.setattr(settings, "rag_demo_mode_enabled", False)
    assert request_components(ticket, settings) == []


def test_component_boundaries_keep_context_and_reject_excess_requests(orchestrator_env, monkeypatch):
    _, settings = orchestrator_env
    monkeypatch.setattr(settings, "rag_demo_mode_enabled", True)
    assert request_components(Ticket(description="Can I request a refund? I paid yesterday."), settings) == []
    with pytest.raises(RAGPromptTooLargeError):
        request_components(Ticket(description="\n".join(f"Request {i}" for i in range(9))), settings)


def test_component_model_abstention_preserves_original_but_not_unsupported_claims(orchestrator_env, monkeypatch):
    factory, settings = orchestrator_env
    original = "I cannot confirm this outcome from the available information."
    ollama = FakeOllamaClient(responses=[
        _component_evidence("Password recovery instructions.", ["S1"]),
        _component_answer(original, [], insufficient=True),
    ])
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        retrieval = make_retrieval(create_sources(session, ["Password recovery instructions."]))
        mock_retrieval(monkeypatch, retrieval, component_results=[retrieval, _no_component_evidence()])
        result = execute(session, ticket.id, settings, ollama)
        assert result.status == "insufficient_evidence"
        assert all(part.status == "unsupported" for part in result.request_coverage)
        assert result.original_generated_response == original
        assert result.source_references == []
        assert result.generated_response.count("Unsupported request") == 2
        assert ticket.final_response == "Already approved final response"


@pytest.mark.parametrize("eligible", [True, False])
def test_multipart_without_supported_components_abstains_each_part(orchestrator_env, monkeypatch, eligible):
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(responses=[
        _component_evidence(), _component_evidence(),
    ])
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        rows = create_sources(session, ["Only unrelated VPN checks are available."]) if eligible else []
        retrieval = make_retrieval(rows) if eligible else make_retrieval(
            [], assessment="no_indexed_knowledge", relevance_assessed=False, similarity_threshold_met=None,
        )
        mock_retrieval(monkeypatch, retrieval)
        result = execute(session, ticket.id, settings, ollama)
        assert result.status == "insufficient_evidence"
        assert result.generated_response.count("Unsupported request") == 2
        assert result.source_references == []
        assert result.accepted_evidence == []
        assert result.original_generated_response is None
        assert result.generation_called is False
        assert len(ollama.prompts) == (2 if eligible else 0)


@pytest.mark.parametrize("plan", [
    _coverage(("R1", "supported", ["S1"])),
    _coverage(("R1", "supported", ["S1"]), ("R1", "unsupported", [])),
    _coverage(("R1", "supported", ["S99"]), ("R2", "unsupported", [])),
    _coverage(("R1", "supported", []), ("R2", "unsupported", [])),
    _coverage(("R1", "supported", ["S1"]), ("R2", "unsupported", ["S1"])),
    _coverage(("R1", "supported", ["S1"]), ("R3", "unsupported", [])),
    _component_evidence("Fabricated passage.", ["S1"]),
    _component_evidence("Password recovery instructions.", ["S99"]),
    _component_evidence("", ["S1"]),
    _component_evidence("Password recovery instructions.", []),
    _component_evidence("Password recovery instructions.", ["S1", "S1"]),
])
def test_incomplete_or_invalid_component_assessment_fails_closed(orchestrator_env, monkeypatch, plan):
    factory, settings = orchestrator_env
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        mock_retrieval(monkeypatch, make_retrieval(create_sources(session, ["Password recovery instructions."])))
        with pytest.raises(TicketRAGOrchestrationError) as error:
            execute(session, ticket.id, settings, FakeOllamaClient(response=plan))
        assert error.value.error_code == "incomplete_request_coverage"
        session.refresh(ticket)
        assert ticket.generated_response == "Previously generated draft"
        assert ticket.final_response == "Already approved final response"


@pytest.mark.parametrize("references", [[], ["S99"], ["S2"]])
def test_supported_component_still_requires_valid_model_citations(orchestrator_env, monkeypatch, references):
    factory, settings = orchestrator_env
    bad = _component_answer("Select Forgot password on the sign-in page.", references)
    ollama = FakeOllamaClient(responses=[
        _component_evidence("Password recovery instructions.", ["S1"]), bad, bad,
    ])
    with factory() as session:
        ticket = _multipart_ticket(session, settings, monkeypatch)
        mock_retrieval(monkeypatch, make_retrieval(create_sources(session, [
            "Password recovery instructions.", "Other accepted troubleshooting information.",
        ])))
        with pytest.raises(TicketRAGOrchestrationError) as error:
            execute(session, ticket.id, settings, ollama)
        assert error.value.error_code in {"missing_required_citations", "invalid_citations"}
        session.refresh(ticket)
        assert ticket.generated_response == "Previously generated draft"


def test_successful_orchestration_persists_draft_sources_and_durations(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    settings.rag_allowed_dynamic_field_names = ["device_model"]
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(
            session,
            ["Restart the VPN client and retry the connection."],
        )
        expected_chunk_id = rows[0][1].id
        field = DynamicField(
            field_name="device_model",
            field_label="Device model",
            field_type="text",
            is_active=True,
        )
        session.add(field)
        session.flush()
        session.add(
            TicketFieldValue(
                ticket_id=ticket.id,
                field_id=field.id,
                field_value="Router X",
            )
        )
        session.commit()
        retrieval = make_retrieval(rows)
        captured = mock_retrieval(monkeypatch, retrieval)

        result = execute(
            session,
            ticket.id,
            settings,
            ollama,
            approved_dynamic_field_names=["device_model", "unapproved_field"],
        )

        session.expire_all()
        persisted_ticket = session.get(Ticket, ticket.id)
        run = session.get(TicketRAGRun, result.run_id)
        persisted_sources = list(
            session.scalars(
                select(TicketRAGSource).where(
                    TicketRAGSource.rag_run_id == result.run_id
                )
            ).all()
        )

    assert "Subject: VPN connection fails" in captured["query"]
    assert "Device model: Router X" in captured["query"]
    assert "Router X" in ollama.prompts[0]
    assert "unapproved_field" not in ollama.prompts[0]
    assert result.status == "completed"
    assert result.source_references == ["S1"]
    assert result.human_investigation_recommended is False
    assert persisted_ticket.generated_response.startswith("I understand the VPN")
    assert persisted_ticket.final_response == "Already approved final response"
    assert persisted_ticket.status == "in_progress"
    assert run.status == "completed"
    assert run.retrieval_sufficient is True
    assert run.embedding_duration_ms == 7
    assert run.retrieval_duration_ms == 11
    assert run.generation_duration_ms >= 0
    assert run.total_duration_ms >= run.embedding_duration_ms
    assert len(persisted_sources) == 1
    assert persisted_sources[0].document_filename == "support-guide-1.txt"
    assert persisted_sources[0].page_number == 1
    assert persisted_sources[0].included_in_prompt is True
    assert result.sources[0].chunk_id == expected_chunk_id
    assert result.source_attributions[0].source_id == "S1"
    assert result.source_attributions[0].source_record_id == persisted_sources[0].id


def test_missing_citation_for_procedure_fails_and_preserves_ticket(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(
        response=json.dumps(
            {
                "customer_response": "Restart the VPN client and retry the connection.",
                "source_references": [],
                "human_investigation_recommended": False,
                "insufficient_evidence": False,
            }
        )
    )
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Restart the VPN client and retry the connection."])
        mock_retrieval(monkeypatch, make_retrieval(rows))

        with pytest.raises(TicketRAGOrchestrationError) as raised:
            execute(session, ticket.id, settings, ollama)
        session.expire_all()
        persisted_ticket = session.get(Ticket, ticket.id)
        run = session.scalar(select(TicketRAGRun).where(TicketRAGRun.ticket_id == ticket.id))
        sources = list(
            session.scalars(
                select(TicketRAGSource).where(TicketRAGSource.rag_run_id == run.id)
            ).all()
        )

    assert raised.value.error_code == "missing_required_citations"
    assert persisted_ticket.generated_response == "Previously generated draft"
    assert persisted_ticket.final_response == "Already approved final response"
    assert persisted_ticket.status == "in_progress"
    assert run.status == "failed"
    assert run.error_code == "missing_required_citations"
    assert sources == []
    assert len(ollama.prompts) == 2
    assert "RESPONSE FORMAT CORRECTION" in ollama.prompts[1]
    attempts = run.result_snapshot["generation_attempts"]
    assert len(attempts) == 2
    assert all(attempt["raw_response"] == ollama.response for attempt in attempts)
    assert all(attempt["validation_error"] == "missing_required_citations" for attempt in attempts)
    assert all(not attempt["validated"] for attempt in attempts)


def test_one_corrective_generation_can_recover_valid_citations(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    invalid_output = json.dumps(
        {
            "customer_response": "Restart the VPN client and retry the connection.",
            "source_references": [],
            "human_investigation_recommended": False,
            "insufficient_evidence": False,
        }
    )
    valid_output = json.dumps(
        {
            "customer_response": "Restart the VPN client and retry the connection.",
            "source_references": ["S1"],
            "human_investigation_recommended": False,
            "insufficient_evidence": False,
        }
    )
    ollama = FakeOllamaClient(responses=[invalid_output, valid_output])
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Restart the VPN client and retry the connection."])
        mock_retrieval(monkeypatch, make_retrieval(rows))

        result = execute(session, ticket.id, settings, ollama)
        source = session.scalar(
            select(TicketRAGSource).where(TicketRAGSource.rag_run_id == result.run_id)
        )

    assert result.status == "completed"
    assert result.source_references == ["S1"]
    assert len(ollama.prompts) == 2
    assert "RESPONSE FORMAT CORRECTION" in ollama.prompts[1]
    assert invalid_output not in ollama.prompts[1]
    assert source is not None and source.included_in_prompt is True
    assert result.generation_attempts[0].raw_response == invalid_output
    assert result.generation_attempts[0].validation_error == "missing_required_citations"
    assert result.generation_attempts[1].raw_response == valid_output
    assert result.generation_attempts[1].validated


def test_clarification_only_response_may_omit_citations(orchestrator_env, monkeypatch) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(
        response=json.dumps(
            {
                "customer_response": (
                    "I'm happy to help you with your VPN issue. Could you share "
                    "the exact error message and client version?"
                ),
                "source_references": [],
                "human_investigation_recommended": True,
                "insufficient_evidence": False,
            }
        )
    )
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Verified VPN procedure."])
        mock_retrieval(monkeypatch, make_retrieval(rows))

        result = execute(session, ticket.id, settings, ollama)

    assert result.status == "completed"
    assert result.generated_response == (
        "I'm happy to help you with your VPN issue. Could you share "
        "the exact error message and client version?"
    )
    assert result.source_references == []


def test_safe_investigation_recommendation_may_omit_citations(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(
        response=json.dumps(
            {
                "customer_response": (
                    "This needs further investigation by the support team."
                ),
                "source_references": [],
                "human_investigation_recommended": True,
                "insufficient_evidence": False,
            }
        )
    )
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["A company-specific procedure is available."])
        mock_retrieval(monkeypatch, make_retrieval(rows))

        result = execute(session, ticket.id, settings, ollama)

    assert result.status == "completed"
    assert result.source_references == []
    assert result.human_investigation_recommended is True


def test_no_eligible_evidence_uses_safe_draft_without_calling_ollama(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        mock_retrieval(
            monkeypatch,
            make_retrieval([], assessment="no_indexed_knowledge", relevance_assessed=False,
                           similarity_threshold_met=None),
        )

        result = execute(session, ticket.id, settings, ollama)
        session.expire_all()
        persisted = session.get(Ticket, ticket.id)
        run = session.get(TicketRAGRun, result.run_id)

    assert ollama.prompts == []
    assert result.status == "insufficient_evidence"
    assert result.insufficient_evidence is True
    assert result.human_investigation_recommended is True
    assert result.generated_response == SAFE_INVESTIGATION_RESPONSE
    assert persisted.generated_response == SAFE_INVESTIGATION_RESPONSE
    assert run.retrieval_sufficient is False
    assert run.status == "insufficient_evidence"


def test_unassessed_results_are_not_promoted_and_are_not_sent_to_ollama(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Potential procedure with no calibrated relevance score."])
        mock_retrieval(
            monkeypatch,
            make_retrieval(
                rows,
                relevance_assessed=False,
                similarity_threshold_met=None,
            ),
        )

        result = execute(session, ticket.id, settings, ollama)
        source = session.scalar(
            select(TicketRAGSource).where(TicketRAGSource.rag_run_id == result.run_id)
        )

    assert ollama.prompts == []
    assert result.evidence_assessment == "unassessed"
    assert result.insufficient_evidence is True
    assert source.included_in_prompt is False


def test_explicitly_insufficient_retrieval_does_not_call_ollama(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Low similarity candidate."])
        mock_retrieval(
            monkeypatch,
            make_retrieval(
                rows,
                assessment="insufficient_evidence",
                relevance_assessed=True,
                similarity_threshold_met=False,
            ),
        )

        result = execute(session, ticket.id, settings, ollama)

    assert ollama.prompts == []
    assert result.status == "insufficient_evidence"
    assert result.retrieval_assessment == "insufficient_evidence"


def test_partial_accepted_evidence_uses_safe_draft_without_ollama(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    settings.rag_retrieval_min_accepted_sources = 2
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["One accepted source, below policy minimum."])
        mock_retrieval(
            monkeypatch,
            make_retrieval(
                rows,
                assessment="partial",
                relevance_assessed=True,
                similarity_threshold_met=True,
            ),
        )

        result = execute(session, ticket.id, settings, ollama)
        source = session.scalar(
            select(TicketRAGSource).where(TicketRAGSource.rag_run_id == result.run_id)
        )

    assert ollama.prompts == []
    assert result.retrieval_assessment == "partial"
    assert result.evidence_assessment == "partial_evidence"
    assert result.insufficient_evidence is True
    assert source.included_in_prompt is False


@pytest.mark.parametrize(
    ("references", "expected_code", "duplicate_rows"),
    [
        (["S99"], "invalid_citations", False),
        (["S1", "S1"], "invalid_citations", False),
        (["S2"], "invalid_citations", True),
    ],
    ids=["invented", "duplicate", "excluded-source"],
)
def test_invalid_or_excluded_citations_fail_without_overwriting_draft(
    orchestrator_env,
    monkeypatch,
    references: list[str],
    expected_code: str,
    duplicate_rows: bool,
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(
        response=json.dumps(
            {
                "customer_response": "A support specialist will review this issue.",
                "source_references": references,
                "human_investigation_recommended": True,
                "insufficient_evidence": False,
            }
        )
    )
    with factory() as session:
        ticket = create_ticket(session)
        texts = ["Repeated guide excerpt is long enough to deduplicate safely."]
        if duplicate_rows:
            texts.append(texts[0])
        rows = create_sources(session, texts)
        mock_retrieval(monkeypatch, make_retrieval(rows))

        with pytest.raises(TicketRAGOrchestrationError) as error:
            execute(session, ticket.id, settings, ollama)
        session.expire_all()
        persisted_ticket = session.get(Ticket, ticket.id)
        run = session.scalar(select(TicketRAGRun).where(TicketRAGRun.ticket_id == ticket.id))
        sources = list(
            session.scalars(
                select(TicketRAGSource).where(TicketRAGSource.rag_run_id == run.id)
            ).all()
        )

    assert error.value.error_code == expected_code
    assert persisted_ticket.generated_response == "Previously generated draft"
    assert persisted_ticket.final_response == "Already approved final response"
    assert persisted_ticket.status == "in_progress"
    assert run.status == "failed"
    assert run.error_code == expected_code
    assert sources == []


@pytest.mark.parametrize(
    "raw_response",
    [
        "not json",
        json.dumps({"customer_response": "", "source_references": []}),
        json.dumps(
            {
                "customer_response": "The answer is in invented-guide.pdf on page 99.",
                "source_references": [],
                "human_investigation_recommended": False,
                "insufficient_evidence": False,
            }
        ),
        json.dumps(
            {
                "customer_response": "Please see [S2].",
                "source_references": ["S1"],
                "human_investigation_recommended": False,
                "insufficient_evidence": False,
            }
        ),
        json.dumps(
            {
                "customer_response": "We are investigating.",
                "source_references": [],
                "human_investigation_recommended": "false",
                "insufficient_evidence": False,
            }
        ),
        json.dumps(
            {
                "customer_response": "A support specialist will review this issue.",
                "source_references": "S1",
                "human_investigation_recommended": True,
                "insufficient_evidence": False,
            }
        ),
        json.dumps(
            {
                "customer_response": "A support specialist will review this issue.",
                "source_references": ["S1"],
                "human_investigation_recommended": True,
                "insufficient_evidence": False,
                "source_metadata": {"filename": "invented.pdf", "page_number": 4},
            }
        ),
    ],
    ids=[
        "invalid-json",
        "empty-response",
        "invented-document-page",
        "inline-citation",
        "non-boolean",
        "malformed-source-references",
        "unsupported-source-metadata",
    ],
)
def test_malformed_model_responses_are_rejected(
    orchestrator_env, monkeypatch, raw_response: str
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(response=raw_response)
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Restart the client and retry."])
        mock_retrieval(monkeypatch, make_retrieval(rows))

        with pytest.raises(TicketRAGOrchestrationError):
            execute(session, ticket.id, settings, ollama)
        session.expire_all()
        persisted = session.get(Ticket, ticket.id)

    assert persisted.generated_response == "Previously generated draft"
    assert persisted.final_response == "Already approved final response"
    assert persisted.status == "in_progress"
    assert len(ollama.prompts) == 2


def test_generated_response_respects_configured_output_limit(
    orchestrator_env, monkeypatch
) -> None:
    factory, settings = orchestrator_env
    settings.ollama_max_output_tokens = 2
    ollama = FakeOllamaClient(
        response=json.dumps(
            {
                "customer_response": "This response exceeds eight characters.",
                "source_references": [],
                "human_investigation_recommended": False,
                "insufficient_evidence": False,
            }
        )
    )
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Restart the client and retry."])
        mock_retrieval(monkeypatch, make_retrieval(rows))

        with pytest.raises(TicketRAGOrchestrationError) as raised:
            execute(session, ticket.id, settings, ollama)
        session.expire_all()
        persisted = session.get(Ticket, ticket.id)

    assert raised.value.error_code == "malformed_model_output"
    assert persisted.generated_response == "Previously generated draft"


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (OllamaUnavailableError("private detail"), "ollama_unavailable"),
        (OllamaModelMissingError("private detail"), "ollama_model_missing"),
        (OllamaGenerationTimeoutError("private detail"), "ollama_timeout"),
    ],
)
def test_ollama_failures_are_recorded_without_replacing_draft(
    orchestrator_env, monkeypatch, error: Exception, expected_code: str
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient(error=error)
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Restart the client and retry."])
        mock_retrieval(monkeypatch, make_retrieval(rows))

        with pytest.raises(TicketRAGOrchestrationError) as raised:
            execute(session, ticket.id, settings, ollama)
        session.expire_all()
        persisted = session.get(Ticket, ticket.id)
        run = session.scalar(select(TicketRAGRun).where(TicketRAGRun.ticket_id == ticket.id))

    assert raised.value.error_code == expected_code
    assert persisted.generated_response == "Previously generated draft"
    assert persisted.final_response == "Already approved final response"
    assert persisted.status == "in_progress"
    assert run.error_code == expected_code
    assert "private detail" not in (run.error_code or "")


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (TicketRetrievalEmbeddingError("private model path"), "embedding_failed"),
        (TicketRetrievalIndexUnavailableError("private index path"), "faiss_unavailable"),
    ],
)
def test_embedding_and_faiss_failures_are_recorded_safely(
    orchestrator_env, monkeypatch, error: Exception, expected_code: str
) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient()

    def fail_retrieval(*args, **kwargs):
        raise error

    monkeypatch.setattr("app.services.rag_orchestrator.retrieve_ticket_knowledge", fail_retrieval)
    with factory() as session:
        ticket = create_ticket(session)

        with pytest.raises(TicketRAGOrchestrationError) as raised:
            execute(session, ticket.id, settings, ollama)
        run = session.scalar(select(TicketRAGRun).where(TicketRAGRun.ticket_id == ticket.id))

    assert raised.value.error_code == expected_code
    assert run.status == "failed"
    assert run.error_code == expected_code
    assert "private" not in (run.error_code or "")
    assert ollama.prompts == []


def test_missing_ticket_does_not_create_run(orchestrator_env) -> None:
    factory, settings = orchestrator_env
    with factory() as session:
        with pytest.raises(TicketRAGNotFoundError):
            execute(session, 999, settings, FakeOllamaClient())
        assert session.scalar(select(TicketRAGRun.id)) is None


def test_final_transaction_rollback_preserves_previous_draft(orchestrator_env, monkeypatch) -> None:
    factory, settings = orchestrator_env
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Restart the client and retry."])
        mock_retrieval(monkeypatch, make_retrieval(rows))
        original_commit = session.commit
        commits = 0

        def fail_final_commit() -> None:
            nonlocal commits
            commits += 1
            if commits == 3:
                raise RuntimeError("database failure details")
            original_commit()

        monkeypatch.setattr(session, "commit", fail_final_commit)
        with pytest.raises(TicketRAGOrchestrationError) as raised:
            execute(session, ticket.id, settings, ollama)
        session.expire_all()
        persisted = session.get(Ticket, ticket.id)
        run = session.scalar(select(TicketRAGRun).where(TicketRAGRun.ticket_id == ticket.id))
        sources = list(
            session.scalars(
                select(TicketRAGSource).where(TicketRAGSource.rag_run_id == run.id)
            ).all()
        )

    assert raised.value.error_code == "rag_execution_failed"
    assert persisted.generated_response == "Previously generated draft"
    assert persisted.final_response == "Already approved final response"
    assert persisted.status == "in_progress"
    assert run.status == "failed"
    assert run.error_code == "rag_execution_failed"
    assert sources == []


def test_complete_pipeline_uses_real_deterministic_faiss_index(orchestrator_env) -> None:
    factory, settings = orchestrator_env
    provider = FakeEmbeddingProvider()
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(session, ["Restart the VPN client and retry the connection."])
        add_current_embedding(session, settings, provider, rows[0][1])
        rebuild = rebuild_local_index(
            session,
            index_directory=settings.faiss_index_dir,
            dimension=384,
            batch_size=settings.faiss_index_batch_size,
        )
        result = asyncio.run(
            orchestrate_ticket_rag(session, ticket.id, provider, ollama, settings)
        )

    assert rebuild["vector_count"] == 1
    assert result.status == "completed"
    assert result.source_references == ["S1"]
    assert ollama.prompts


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_real_retrieval_gate_blocks_unassessed_or_rejected_evidence(
    orchestrator_env, threshold: float | None
) -> None:
    factory, settings = orchestrator_env
    settings.rag_retrieval_min_similarity = threshold

    class UnrelatedQueryProvider(FakeEmbeddingProvider):
        def embed_chunks(self, texts, *, batch_size, window_overlap_tokens):
            return [[-1.0] + [0.0] * 383 for _ in texts]

    provider = UnrelatedQueryProvider()
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        ticket.subject = "How do I grow tomatoes on the International Space Station?"
        ticket.description = "I need gardening advice."
        session.commit()
        rows = create_sources(session, ["Never invent a company refund deadline."])
        add_current_embedding(session, settings, provider, rows[0][1])
        rebuild_local_index(
            session, index_directory=settings.faiss_index_dir, dimension=384, batch_size=4
        )
        result = asyncio.run(
            orchestrate_ticket_rag(session, ticket.id, provider, ollama, settings)
        )

    assert ollama.prompts == []
    assert result.status == "insufficient_evidence"
    assert result.retrieval_sufficient is False
    assert result.human_investigation_recommended is True
    assert result.source_references == []
    assert all(not source.included_in_prompt for source in result.sources)
    assert result.generated_response == SAFE_INVESTIGATION_RESPONSE


def test_real_retrieval_only_passes_and_cites_accepted_evidence(orchestrator_env) -> None:
    factory, settings = orchestrator_env
    provider = FakeEmbeddingProvider()
    ollama = FakeOllamaClient()
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(
            session,
            ["Restart the VPN client and retry the connection.", "REJECTED_POLICY_SENTINEL"],
        )
        for _, chunk in rows:
            add_current_embedding(session, settings, provider, chunk)
        pointer = session.get(CurrentDocumentEmbedding, rows[1][1].id)
        rejected_embedding = session.get(DocumentEmbeddingVersion, pointer.embedding_id)
        rejected_embedding.vector_data = struct.pack("<384f", -1.0, *([0.0] * 383))
        session.commit()
        rebuild_local_index(
            session, index_directory=settings.faiss_index_dir, dimension=384, batch_size=4
        )
        result = asyncio.run(
            orchestrate_ticket_rag(session, ticket.id, provider, ollama, settings)
        )

    assert result.status == "completed"
    assert result.source_references == ["S1"]
    assert len(result.sources) == 1
    assert result.sources[0].chunk_id == rows[0][1].id
    assert result.sources[0].included_in_prompt is True
    assert ollama.prompts
    assert all("REJECTED_POLICY_SENTINEL" not in prompt for prompt in ollama.prompts)


@pytest.mark.skipif(
    os.getenv("RUN_LOCAL_OLLAMA_RAG_TEST") != "1",
    reason="Set RUN_LOCAL_OLLAMA_RAG_TEST=1 to call the configured local Ollama model.",
)
@pytest.mark.parametrize("omitted_source_count", [0, 1], ids=["S1", "S2-after-omission"])
def test_optional_real_local_ollama_orchestration(
    orchestrator_env, monkeypatch, omitted_source_count: int
) -> None:
    from app.services.ollama_client import OllamaClient

    factory, settings = orchestrator_env
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        connection_timeout_seconds=settings.ollama_connection_timeout_seconds,
        generation_timeout_seconds=settings.ollama_generation_timeout_seconds,
        max_prompt_chars=settings.ollama_max_prompt_chars,
        max_output_tokens=settings.ollama_max_output_tokens,
        temperature=settings.ollama_temperature,
        top_p=settings.ollama_top_p,
        keep_alive=settings.ollama_keep_alive,
        num_ctx=settings.ollama_num_ctx,
        max_concurrency=1,
    )
    raw_responses: list[str] = []
    real_generate = ollama.generate

    async def record_generation(prompt: str, **kwargs):
        generation = await real_generate(prompt, **kwargs)
        raw_responses.append(generation.response)
        return generation

    monkeypatch.setattr(ollama, "generate", record_generation)
    with factory() as session:
        ticket = create_ticket(session)
        rows = create_sources(
            session,
            [""] * omitted_source_count + ["Restart the VPN client and retry the connection."],
        )
        mock_retrieval(monkeypatch, make_retrieval(rows))
        expected_source_id = f"S{omitted_source_count + 1}"

        try:
            result = execute(session, ticket.id, settings, ollama)
        except TicketRAGOrchestrationError as error:
            pytest.fail(f"{error.error_code}; actual Ollama responses: {raw_responses}")
        session.expire_all()
        persisted_ticket = session.get(Ticket, ticket.id)

        assert result.status == "completed", raw_responses
        assert result.source_references == [expected_source_id], raw_responses
        assert "restart" in result.generated_response.casefold(), raw_responses
        assert json.loads(raw_responses[-1])["source_references"] == [expected_source_id]
        included_sources = [source for source in result.sources if source.included_in_prompt]
        assert len(included_sources) == 1
        assert included_sources[0].chunk_id == rows[-1][1].id
        included_attributions = [
            source for source in result.source_attributions if source.included_in_prompt
        ]
        assert len(included_attributions) == 1
        assert included_attributions[0].source_id == expected_source_id
        assert included_attributions[0].source_record_id == included_sources[0].id
        assert persisted_ticket.generated_response == result.generated_response
        assert persisted_ticket.final_response == "Already approved final response"
        assert persisted_ticket.status == "in_progress"