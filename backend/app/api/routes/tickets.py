from typing import Annotated, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.ticket import Ticket
from app.schemas.dynamic_field import (
    TicketFieldValuesRead,
    TicketFieldValuesUpdate,
)
from app.schemas.ticket import (
    CategoryPrediction,
    FinalResponseSubmit,
    MLSolutionPredictionRead,
    PriorityPrediction,
    ResponseDraft,
    SolutionSuggestion,
    TicketCreate,
    TicketListResponse,
    TicketRead,
    TicketPriority,
    TicketStatus,
    TicketUpdate,
    SuggestionSelection,
)
from app.schemas.rag_api import (
    TicketRAGGenerationRequest,
    TicketRAGGenerationResponse,
    TicketRAGHistoryRead,
)
from app.services.rag_history import latest_ticket_rag, public_rag_response
from app.services.rag_orchestrator import (
    TicketRAGNotFoundError,
    TicketRAGOrchestrationError,
    orchestrate_ticket_rag,
)
from app.services.tickets import create_ticket as create_ticket_service
from app.services.tickets import FinalResponseConflict
from app.services.tickets import delete_ticket as delete_ticket_service
from app.services.tickets import list_tickets as list_tickets_service
from app.services.tickets import submit_final_response as submit_final_response_service
from app.services.tickets import update_ticket as update_ticket_service
from app.services.ticket_intelligence import classify_ticket as classify_ticket_service
from app.services.ticket_intelligence import generate_ticket_response
from app.services.ticket_intelligence import generate_ticket_solution
from app.services.ticket_intelligence import predict_ticket_priority
from app.services.ticket_field_values import InvalidTicketFieldValuesError, TicketFieldUpdateConflict
from app.services.ticket_field_values import get_ticket_field_values
from app.services.ticket_field_values import update_ticket_field_values
from app.services.suggestion_provenance import SuggestionConflict, select_suggestion

router = APIRouter(prefix="/tickets", tags=["tickets"])


@router.post("", response_model=TicketRead, status_code=status.HTTP_201_CREATED)
def create_ticket(
    ticket_data: TicketCreate, session: Session = Depends(get_db)
) -> Ticket:
    try:
        return create_ticket_service(session, ticket_data)
    except InvalidTicketFieldValuesError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=error.errors,
        ) from error


@router.get("", response_model=TicketListResponse)
def get_tickets(
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
    search: Annotated[str | None, Query(max_length=200)] = None,
    ticket_status: Annotated[TicketStatus | None, Query(alias="status")] = None,
    priority: TicketPriority | None = None,
    sort: Literal["newest", "oldest", "priority_high", "priority_low"] = "newest",
    session: Session = Depends(get_db),
) -> TicketListResponse:
    tickets, total = list_tickets_service(session, skip=skip, limit=limit, search=search.strip() if search else None, status=ticket_status, priority=priority, sort=sort)
    return TicketListResponse(tickets=tickets, total=total, skip=skip, limit=limit)


@router.get("/{ticket_id}", response_model=TicketRead)
def get_ticket(ticket_id: int, session: Session = Depends(get_db)) -> Ticket:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return ticket


@router.patch("/{ticket_id}", response_model=TicketRead)
def update_ticket(
    ticket_id: int,
    ticket_data: TicketUpdate,
    session: Session = Depends(get_db),
) -> Ticket:
    ticket = update_ticket_service(session, ticket_id, ticket_data)
    if ticket is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return ticket


@router.delete("/{ticket_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_ticket(ticket_id: int, session: Session = Depends(get_db)) -> Response:
    deleted = delete_ticket_service(session, ticket_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{ticket_id}/fields", response_model=TicketFieldValuesRead)
def get_ticket_fields(
    ticket_id: int, session: Session = Depends(get_db)
) -> TicketFieldValuesRead:
    field_values = get_ticket_field_values(session, ticket_id)
    if field_values is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return field_values


@router.patch("/{ticket_id}/fields", response_model=TicketFieldValuesRead)
def patch_ticket_fields(
    ticket_id: int,
    values_data: TicketFieldValuesUpdate,
    session: Session = Depends(get_db),
) -> TicketFieldValuesRead:
    try:
        field_values = update_ticket_field_values(
            session, ticket_id, values_data.custom_fields
        )
    except InvalidTicketFieldValuesError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=error.errors,
        ) from error
    except TicketFieldUpdateConflict as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    if field_values is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return field_values


@router.post("/{ticket_id}/final-response", response_model=TicketRead)
def submit_final_response(
    ticket_id: int,
    response_data: FinalResponseSubmit,
    session: Session = Depends(get_db),
) -> Ticket:
    try:
        ticket = submit_final_response_service(session, ticket_id, response_data)
    except FinalResponseConflict as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    if ticket is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return ticket


@router.post("/{ticket_id}/classify", response_model=CategoryPrediction)
def classify_ticket_category(
    ticket_id: int, session: Session = Depends(get_db)
) -> CategoryPrediction:
    prediction = classify_ticket_service(session, ticket_id)
    if prediction is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return prediction


@router.post("/{ticket_id}/predict-priority", response_model=PriorityPrediction)
def predict_ticket_priority_endpoint(
    ticket_id: int, session: Session = Depends(get_db)
) -> PriorityPrediction:
    prediction = predict_ticket_priority(session, ticket_id)
    if prediction is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return prediction


@router.post("/{ticket_id}/generate-solution", response_model=SolutionSuggestion)
def generate_ticket_solution_endpoint(
    ticket_id: int, session: Session = Depends(get_db)
) -> SolutionSuggestion:
    try:
        suggestion = generate_ticket_solution(session, ticket_id)
    except SuggestionConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if suggestion is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return suggestion


@router.post("/{ticket_id}/active-suggestion", response_model=TicketRead)
def select_ticket_suggestion(
    ticket_id: int, selection: SuggestionSelection, session: Session = Depends(get_db),
) -> Ticket:
    try:
        ticket = select_suggestion(session, ticket_id, selection)
    except SuggestionConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket


@router.post("/{ticket_id}/predict-solution", response_model=MLSolutionPredictionRead)
def predict_ml_solution_endpoint(
    ticket_id: int, request: Request, session: Session = Depends(get_db)
) -> MLSolutionPredictionRead:
    try:
        from app.services.solution_prediction import SolutionInputChanged, predict_ticket_solution
        from app.services.solution_model import SolutionModelUnavailable

        prediction = predict_ticket_solution(session, ticket_id, request.app.state.settings.solution_model_path)
    except ImportError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Local solution model dependencies are unavailable.") from error
    except SolutionModelUnavailable as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Local solution model is unavailable.") from error
    except SolutionInputChanged as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Ticket changed during prediction; review it and retry.") from error
    if prediction is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return prediction


@router.get("/{ticket_id}/solution-prediction", response_model=MLSolutionPredictionRead)
def get_ml_solution_prediction_endpoint(ticket_id: int, session: Session = Depends(get_db)) -> MLSolutionPredictionRead:
    try:
        from app.services.solution_prediction import latest_solution_prediction
        prediction = latest_solution_prediction(session, ticket_id)
    except ImportError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Local solution model dependencies are unavailable.") from error
    if prediction is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Solution prediction not found")
    return prediction


@router.post("/{ticket_id}/generate-response", response_model=ResponseDraft)
def generate_ticket_response_endpoint(
    ticket_id: int, session: Session = Depends(get_db)
) -> ResponseDraft:
    try:
        draft = generate_ticket_response(session, ticket_id)
    except SuggestionConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if draft is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return draft


def _rag_orchestration_http_error(error: TicketRAGOrchestrationError) -> JSONResponse:
    error_details = {
        "embedding_failed": (status.HTTP_503_SERVICE_UNAVAILABLE, "Embedding provider is unavailable."),
        "embedding_config_mismatch": (status.HTTP_503_SERVICE_UNAVAILABLE, "Embedding configuration is incompatible with the knowledge index."),
        "faiss_unavailable": (status.HTTP_503_SERVICE_UNAVAILABLE, "Knowledge index is unavailable."),
        "ollama_unavailable": (status.HTTP_503_SERVICE_UNAVAILABLE, "Local generation service is unavailable."),
        "ollama_timeout": (status.HTTP_504_GATEWAY_TIMEOUT, "Local generation timed out."),
        "ollama_model_missing": (status.HTTP_409_CONFLICT, "Configured local model is not installed."),
        "ollama_malformed_response": (status.HTTP_502_BAD_GATEWAY, "Local generation returned an invalid response."),
        "ollama_failed": (status.HTTP_502_BAD_GATEWAY, "Local generation failed."),
        "malformed_model_output": (status.HTTP_502_BAD_GATEWAY, "Generated response did not meet the required format."),
        "incomplete_request_coverage": (status.HTTP_502_BAD_GATEWAY, "Local model could not establish complete request coverage. No draft was saved; retry or review manually."),
        "missing_required_citations": (status.HTTP_502_BAD_GATEWAY, "Generated response omitted required source references."),
        "invalid_citations": (status.HTTP_502_BAD_GATEWAY, "Generated response contained invalid source references."),
        "invalid_context": (status.HTTP_502_BAD_GATEWAY, "Retrieved evidence could not be validated."),
        "prompt_too_large": (status.HTTP_422_UNPROCESSABLE_ENTITY, "Ticket and evidence exceed the supported prompt size."),
        "demo_corpus_mismatch": (status.HTTP_503_SERVICE_UNAVAILABLE, "Demo corpus changed or is unavailable. Reprepare and verify the isolated evaluated corpus."),
        "persistence_failed": (status.HTTP_500_INTERNAL_SERVER_ERROR, "RAG result could not be saved."),
        "audit_persistence_failed": (
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "RAG audit could not be saved. Generation attempts are not confirmed preserved; the previous draft remains unchanged.",
        ),
    }
    status_code, detail = error_details.get(
        error.error_code,
        (status.HTTP_500_INTERNAL_SERVER_ERROR, "RAG generation failed."),
    )
    content: dict[str, object] = {"detail": detail, "error_code": error.error_code}
    if error.audit_persisted is not None:
        content["audit_persisted"] = error.audit_persisted
    if error.original_error_code is not None:
        content["original_error_code"] = error.original_error_code
    return JSONResponse(status_code=status_code, content=content)


@router.get("/{ticket_id}/rag-response", response_model=TicketRAGHistoryRead)
def get_ticket_rag_response(
    ticket_id: int, session: Session = Depends(get_db),
) -> TicketRAGHistoryRead:
    if session.get(Ticket, ticket_id) is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    return latest_ticket_rag(session, ticket_id)


@router.post(
    "/{ticket_id}/generate-rag-response",
    response_model=TicketRAGGenerationResponse,
)
async def generate_ticket_rag_response_endpoint(
    ticket_id: int,
    request: Request,
    request_data: TicketRAGGenerationRequest | None = Body(default=None),
    session: Session = Depends(get_db),
) -> TicketRAGGenerationResponse | JSONResponse:
    try:
        result = await orchestrate_ticket_rag(
            session,
            ticket_id,
            request.app.state.embedding_provider,
            request.app.state.ollama_client,
            request.app.state.settings,
            approved_dynamic_field_names=(
                request_data.approved_dynamic_field_names if request_data else []
            ),
        )
        return public_rag_response(result)
    except TicketRAGNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found.",
        ) from error
    except TicketRAGOrchestrationError as error:
        return _rag_orchestration_http_error(error)
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="RAG result could not be saved.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="RAG request could not be processed.",
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="RAG generation failed.",
        ) from error