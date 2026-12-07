from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.main import create_app
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.models.rag import TicketRAGRun, TicketRAGSource
from app.models.ticket import Ticket
from app.schemas.rag import TicketRAGRunCreate, TicketRAGRunRead, TicketRAGSourceCreate


def test_snapshot_migration_is_additive_idempotent_and_preserves_legacy_rows(tmp_path):
    from sqlalchemy import text
    from app.db.session import create_database_engine
    from scripts.migrate_rag_snapshots import migrate_rag_snapshots

    engine = create_database_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE ticket_rag_runs (id INTEGER PRIMARY KEY, status TEXT)"))
            connection.execute(text("INSERT INTO ticket_rag_runs VALUES (7, 'completed')"))
        assert migrate_rag_snapshots(engine) is True
        assert migrate_rag_snapshots(engine) is False
        with engine.connect() as connection:
            assert tuple(connection.execute(text("SELECT id, status, result_snapshot FROM ticket_rag_runs")).one()) == (7, "completed", None)
    finally:
        engine.dispose()


@pytest.fixture
def session_factory(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'rag_test.db'}")
    app = create_app(settings)
    with TestClient(app) as client:
        yield app.state.session_factory


def create_ticket(session) -> Ticket:
    ticket = Ticket(
        ticket_number="TKT-RAG-TEST",
        customer_name="Morgan Patel",
        subject="Cannot reset password",
        description="The reset link is not working.",
        category="account_access",
        priority="high",
        status="open",
    )
    session.add(ticket)
    session.commit()
    session.refresh(ticket)
    return ticket


def create_document_and_chunk(session):
    document = KnowledgeDocument(
        document_name="Account Guide",
        original_filename="account-guide.txt",
        storage_path="/private/generated-account-guide.txt",
        file_type="txt",
        file_size=128,
        sha256_hash="c" * 64,
        processing_status="processed",
    )
    session.add(document)
    session.flush()
    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=0,
        chunk_text="Reset the password through the approved account recovery flow.",
        page_number=3,
        token_count=11,
    )
    session.add(chunk)
    session.commit()
    session.refresh(document)
    session.refresh(chunk)
    return document, chunk


def create_run(session, ticket):
    run = TicketRAGRun(
        ticket_id=ticket.id,
        query_hash="a" * 64,
        embedding_config_fingerprint="b" * 64,
        faiss_generation_id="generation-1",
        ollama_model="llama3.2:3b",
        top_k=5,
        retrieval_threshold=0.5,
        retrieval_sufficient=True,
        human_investigation_recommended=False,
        status="completed",
    )
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def test_rag_run_creation(session_factory):
    with session_factory() as session:
        ticket = create_ticket(session)
        run = create_run(session, ticket)
        assert run.id > 0
        assert run.ticket_id == ticket.id
        assert run.status == "completed"


def test_rag_source_creation(session_factory):
    with session_factory() as session:
        ticket = create_ticket(session)
        document, chunk = create_document_and_chunk(session)
        run = create_run(session, ticket)
        source = TicketRAGSource(
            rag_run_id=run.id,
            chunk_id=chunk.id,
            document_id=document.id,
            document_filename="account-guide.txt",
            page_number=3,
            chunk_index=0,
            rank=1,
            similarity_score=0.82,
        )
        session.add(source)
        session.commit()
        session.refresh(source)
        assert source.rag_run.id == run.id


def test_multiple_runs_and_sources(session_factory):
    with session_factory() as session:
        ticket = create_ticket(session)
        first = create_run(session, ticket)
        second = TicketRAGRun(
            ticket_id=ticket.id,
            query_hash="d" * 64,
            embedding_config_fingerprint="e" * 64,
            top_k=3,
            status="pending",
        )
        session.add(second)
        session.commit()
        _, chunk = create_document_and_chunk(session)
        source1 = TicketRAGSource(rag_run_id=first.id, chunk_id=chunk.id, document_id=chunk.document_id, document_filename="guide.txt", page_number=3, chunk_index=0, rank=1, similarity_score=0.8)
        session.add(source1)
        session.commit()
        runs = session.scalars(select(TicketRAGRun).where(TicketRAGRun.ticket_id == ticket.id)).all()
        assert len(runs) == 2


def test_duplicate_chunk_and_rank_constraints(session_factory):
    with session_factory() as session:
        ticket = create_ticket(session)
        document, chunk = create_document_and_chunk(session)
        run = create_run(session, ticket)
        source = TicketRAGSource(rag_run_id=run.id, chunk_id=chunk.id, document_id=document.id, document_filename="guide.txt", page_number=3, chunk_index=0, rank=1, similarity_score=0.8)
        session.add(source)
        session.commit()
        duplicate_chunk = TicketRAGSource(rag_run_id=run.id, chunk_id=chunk.id, document_id=document.id, document_filename="guide.txt", page_number=3, chunk_index=0, rank=2, similarity_score=0.7)
        session.add(duplicate_chunk)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        second_chunk = DocumentChunk(document_id=document.id, chunk_index=1, chunk_text="second", page_number=4, token_count=1)
        session.add(second_chunk)
        session.commit()
        duplicate_rank = TicketRAGSource(rag_run_id=run.id, chunk_id=second_chunk.id, document_id=document.id, document_filename="guide.txt", page_number=4, chunk_index=1, rank=1, similarity_score=0.6)
        session.add(duplicate_rank)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


@pytest.mark.parametrize("status", ["pending", "retrieving", "generating", "completed", "insufficient_evidence", "failed"])
def test_valid_status_values(session_factory, status):
    with session_factory() as session:
        ticket = create_ticket(session)
        run = TicketRAGRun(ticket_id=ticket.id, query_hash="f" * 64, embedding_config_fingerprint="a" * 64, top_k=5, status=status)
        session.add(run)
        session.commit()
        assert run.status == status


def test_invalid_status_value(session_factory):
    with session_factory() as session:
        ticket = create_ticket(session)
        run = TicketRAGRun(ticket_id=ticket.id, query_hash="f" * 64, embedding_config_fingerprint="a" * 64, top_k=5, status="unknown")
        session.add(run)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_foreign_keys_and_historical_metadata(session_factory):
    with session_factory() as session:
        missing_run = TicketRAGSource(rag_run_id=999, chunk_id=None, document_id=None, document_filename="historical.txt", page_number=2, chunk_index=0, rank=1, similarity_score=0.5)
        session.add(missing_run)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        ticket = create_ticket(session)
        document, chunk = create_document_and_chunk(session)
        run = create_run(session, ticket)
        source = TicketRAGSource(rag_run_id=run.id, chunk_id=chunk.id, document_id=document.id, document_filename="account-guide.txt", page_number=3, chunk_index=0, rank=1, similarity_score=0.75)
        session.add(source)
        session.commit()
        source_id = source.id

        session.execute(delete(DocumentChunk).where(DocumentChunk.id == chunk.id))
        session.commit()
        session.expire_all()
        preserved = session.get(TicketRAGSource, source_id)
        assert preserved is not None
        assert preserved.document_filename == "account-guide.txt"
        assert preserved.page_number == 3
        assert preserved.chunk_index == 0
        assert preserved.chunk_id is None
        assert preserved.document_id == document.id


def test_nullable_fields_and_pydantic_validation(session_factory):
    with session_factory() as session:
        ticket = create_ticket(session)
        run = TicketRAGRun(ticket_id=ticket.id, query_hash="f" * 64, embedding_config_fingerprint="a" * 64, top_k=5, faiss_generation_id=None, ollama_model=None, retrieval_threshold=None, error_code=None, completed_at=None)
        session.add(run)
        session.commit()
        assert run.completed_at is None

    run_create = TicketRAGRunCreate(ticket_id=1, query_hash="a" * 64, embedding_config_fingerprint="b" * 64, top_k=5)
    source_create = TicketRAGSourceCreate(rag_run_id=1, chunk_id=7, document_id=3, document_filename="guide.txt", chunk_index=1, rank=1, similarity_score=0.75)
    assert run_create.ticket_id == 1
    assert source_create.document_filename == "guide.txt"

    with pytest.raises(ValidationError):
        TicketRAGRunCreate(ticket_id=1, query_hash="short", embedding_config_fingerprint="b" * 64)
    with pytest.raises(ValidationError):
        TicketRAGSourceCreate(rag_run_id=1, document_filename="guide.txt", chunk_index=0, rank=1, similarity_score=1.1)


def test_rag_run_read_schema() -> None:
    payload = {
        "id": 1,
        "ticket_id": 2,
        "query_hash": "a" * 64,
        "embedding_config_fingerprint": "b" * 64,
        "faiss_generation_id": "generation-1",
        "ollama_model": "llama3.2:3b",
        "top_k": 5,
        "retrieval_threshold": 0.5,
        "retrieval_sufficient": True,
        "human_investigation_recommended": False,
        "status": "completed",
        "error_code": None,
        "embedding_duration_ms": 10,
        "retrieval_duration_ms": 20,
        "generation_duration_ms": 30,
        "total_duration_ms": 60,
        "created_at": "2026-12-06T12:00:00Z",
        "completed_at": "2026-12-06T12:00:01Z",
        "sources": [],
    }
    run = TicketRAGRunRead.model_validate(payload)
    assert run.status == "completed"
