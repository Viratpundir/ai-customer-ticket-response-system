from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.ticket import utc_now


class TicketRAGRun(Base):
    __tablename__ = "ticket_rag_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'retrieving', 'generating', 'completed', "
            "'insufficient_evidence', 'failed')",
            name="ck_ticket_rag_runs_status",
        ),
        CheckConstraint("top_k > 0", name="ck_ticket_rag_runs_top_k"),
        CheckConstraint(
            "retrieval_threshold IS NULL OR (retrieval_threshold >= -1 "
            "AND retrieval_threshold <= 1)",
            name="ck_ticket_rag_runs_retrieval_threshold",
        ),
        CheckConstraint(
            "embedding_duration_ms >= 0 AND retrieval_duration_ms >= 0 "
            "AND generation_duration_ms >= 0 AND total_duration_ms >= 0",
            name="ck_ticket_rag_runs_durations",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    ticket_id: Mapped[int] = mapped_column(
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    query_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    embedding_config_fingerprint: Mapped[str] = mapped_column(
        String(64), nullable=False
    )
    faiss_generation_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    ollama_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    retrieval_threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    retrieval_sufficient: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    human_investigation_recommended: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    result_snapshot: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    embedding_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    retrieval_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    generation_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    ticket: Mapped["Ticket"] = relationship("Ticket")
    sources: Mapped[list["TicketRAGSource"]] = relationship(
        "TicketRAGSource",
        back_populates="rag_run",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="TicketRAGSource.rank.asc()",
    )


class TicketRAGSource(Base):
    __tablename__ = "ticket_rag_sources"
    __table_args__ = (
        UniqueConstraint(
            "rag_run_id", "chunk_id", name="uq_ticket_rag_source_run_chunk"
        ),
        UniqueConstraint(
            "rag_run_id", "rank", name="uq_ticket_rag_source_run_rank"
        ),
        CheckConstraint("rank > 0", name="ck_ticket_rag_sources_rank"),
        CheckConstraint(
            "similarity_score >= -1 AND similarity_score <= 1",
            name="ck_ticket_rag_sources_similarity",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    rag_run_id: Mapped[int] = mapped_column(
        ForeignKey("ticket_rag_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_id: Mapped[int | None] = mapped_column(
        ForeignKey("document_chunks.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    document_id: Mapped[int | None] = mapped_column(
        ForeignKey("knowledge_documents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    document_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    included_in_prompt: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    rag_run: Mapped[TicketRAGRun] = relationship(
        "TicketRAGRun", back_populates="sources"
    )
