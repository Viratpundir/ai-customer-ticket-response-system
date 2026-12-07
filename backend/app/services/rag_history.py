from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.rag import TicketRAGRun
from app.schemas.rag_api import (
    TicketRAGGenerationResponse,
    TicketRAGHistoryRead,
    TicketRAGHistoryRun,
    TicketRAGRunPublicRead,
)
from app.schemas.rag_orchestrator import TicketRAGOrchestrationRead


def public_rag_response(result: TicketRAGOrchestrationRead) -> TicketRAGGenerationResponse:
    payload = result.model_dump()
    return TicketRAGGenerationResponse.model_validate({
        **payload,
        "rag_run": TicketRAGRunPublicRead.model_validate({"id": result.run_id, **payload}),
    })


def latest_ticket_rag(session: Session, ticket_id: int) -> TicketRAGHistoryRead:
    query = select(TicketRAGRun).where(
        TicketRAGRun.ticket_id == ticket_id
    ).order_by(TicketRAGRun.id.desc())
    latest = session.scalars(query.limit(1)).first()
    latest_draft = session.scalars(query.where(
        TicketRAGRun.status.in_(("completed", "insufficient_evidence")),
        TicketRAGRun.completed_at.is_not(None),
    ).limit(1)).first()
    response = None
    if latest_draft is not None and latest_draft.result_snapshot is not None:
        result = TicketRAGOrchestrationRead.model_validate(latest_draft.result_snapshot)
        if result.run_id != latest_draft.id or result.ticket_id != ticket_id:
            raise ValueError("Persisted RAG snapshot does not match its run.")
        response = public_rag_response(result)
    return TicketRAGHistoryRead(
        latest_run=TicketRAGHistoryRun.model_validate(latest) if latest else None,
        latest_draft_run=TicketRAGHistoryRun.model_validate(latest_draft) if latest_draft else None,
        response=response,
    )
