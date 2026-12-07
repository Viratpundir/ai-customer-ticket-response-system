import hashlib
import json
from datetime import timedelta, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session, object_session

from app.models.solution_prediction import SolutionPredictionRun
from app.models.ticket import Ticket, utc_now
from app.schemas.ticket import (
    MLSolutionPredictionRead,
    ResponseSuggestionUse,
    SolutionProvenance,
    SuggestionSelection,
    TicketRead,
)
from app.services.solution_inputs import normalize_ticket


class SuggestionConflict(Exception):
    pass


def ml_input_hash(subject: str, description: str) -> str:
    return hashlib.sha256(normalize_ticket(subject, description).encode("utf-8")).hexdigest()


def rule_input_hash(subject: str, description: str, category: str) -> str:
    payload = json.dumps([subject, description, category], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def response_hash(response: str) -> str:
    return hashlib.sha256(response.encode("utf-8")).hexdigest()


def provenance_for(ticket: Ticket) -> SolutionProvenance:
    return SolutionProvenance.model_validate(ticket.solution_provenance) if ticket.solution_provenance is not None else SolutionProvenance()


def read_ml_prediction(run: SolutionPredictionRun, ticket: Ticket) -> MLSolutionPredictionRead:
    matches = run.input_hash == ml_input_hash(ticket.subject, ticket.description)
    active = provenance_for(ticket).active
    referenced = ticket.solution_provenance is None or (
        active.source == "local_ml" and active.prediction_run_id == run.id
    )
    return MLSolutionPredictionRead(
        id=run.id, ticket_id=run.ticket_id, predicted_solution=run.predicted_solution,
        model_name=run.model_name, model_version=run.model_version,
        prediction_method=run.prediction_method, dataset_version=run.dataset_version,
        dataset_sha256=run.dataset_sha256, similarity=run.similarity,
        similarity_threshold=run.similarity_threshold, abstained=run.abstained,
        matched_example_ids=run.matched_example_ids, created_at=run.created_at,
        matches_current_input=matches,
        is_current_suggestion=referenced and run.is_current and not run.abstained and matches and run.predicted_solution == ticket.predicted_solution,
    )


def active_ml_prediction(ticket: Ticket) -> MLSolutionPredictionRead | None:
    active = provenance_for(ticket).active
    if active.source != "local_ml":
        return None
    session = object_session(ticket)
    run = session.get(SolutionPredictionRun, active.prediction_run_id) if session else None
    if run is None or run.ticket_id != ticket.id or run.abstained or run.predicted_solution != ticket.predicted_solution:
        raise ValueError("Active ML reference does not match this ticket's saved prediction.")
    return read_ml_prediction(run, ticket)


def last_ml_suggestion(ticket: Ticket) -> MLSolutionPredictionRead | None:
    session = object_session(ticket)
    if session is None:
        return None
    run = session.scalar(
        select(SolutionPredictionRun)
        .where(SolutionPredictionRun.ticket_id == ticket.id, SolutionPredictionRun.abstained.is_(False))
        .order_by(SolutionPredictionRun.created_at.desc(), SolutionPredictionRun.id.desc()).limit(1)
    )
    return read_ml_prediction(run, ticket) if run is not None else None


def response_suggestion_use(
    ticket: Ticket, provenance: SolutionProvenance, response: str, *, template: bool = False,
) -> ResponseSuggestionUse:
    return ResponseSuggestionUse(
        suggestion=provenance.active,
        suggestion_text=ticket.predicted_solution,
        rule_suggestion=provenance.last_rule_suggestion if provenance.active.source == "rule_based" else None,
        response_sha256=response_hash(response), recorded_at=utc_now(),
        relationship="template_input" if template else "active_at_approval",
    )


def provenance_condition(ticket: Ticket):
    return Ticket.solution_provenance.is_(None) if ticket.solution_provenance is None else Ticket.solution_provenance == ticket.solution_provenance


def persist_suggestion(
    session: Session, ticket: Ticket, provenance: SolutionProvenance,
    text: str, *, extra_values: dict[str, Any] | None = None,
) -> None:
    previous = ticket.updated_at
    if previous.tzinfo is None:
        previous = previous.replace(tzinfo=timezone.utc)
    previous_solution = Ticket.predicted_solution.is_(None) if ticket.predicted_solution is None else Ticket.predicted_solution == ticket.predicted_solution
    result = session.execute(
        update(Ticket).where(
            Ticket.id == ticket.id, Ticket.updated_at == ticket.updated_at,
            Ticket.subject == ticket.subject, Ticket.description == ticket.description,
            previous_solution, provenance_condition(ticket),
        ).values(
            **(extra_values or {}), predicted_solution=text,
            solution_provenance=provenance.model_dump(mode="json"),
            updated_at=max(utc_now(), previous + timedelta(microseconds=1)),
        ).execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        raise SuggestionConflict("Ticket changed while its suggestion was being saved; refresh and retry.")
    session.execute(
        update(SolutionPredictionRun)
        .where(SolutionPredictionRun.ticket_id == ticket.id, SolutionPredictionRun.is_current.is_(True))
        .values(is_current=False)
    )


def select_suggestion(session: Session, ticket_id: int, selection: SuggestionSelection) -> Ticket | None:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        return None
    try:
        if selection.expected_review_token != TicketRead.model_validate(ticket).review_token:
            raise SuggestionConflict("Ticket changed since it was displayed; refresh and retry.")
        provenance = provenance_for(ticket)
        active = selection.suggestion
        run = None
        if active.source == "local_ml":
            run = session.get(SolutionPredictionRun, active.prediction_run_id)
            if run is None or run.ticket_id != ticket_id or run.abstained or run.predicted_solution is None:
                raise SuggestionConflict("Select an accepted ML prediction belonging to this ticket.")
            if run.input_hash != ml_input_hash(ticket.subject, ticket.description):
                raise SuggestionConflict("This ML suggestion uses older ticket input; predict again.")
            text = run.predicted_solution
        else:
            rule = provenance.last_rule_suggestion
            if rule is None or rule.result_id != active.rule_result_id:
                raise SuggestionConflict("The rule suggestion is no longer available; generate it again.")
            if rule.input_hash != rule_input_hash(ticket.subject, ticket.description, ticket.category):
                raise SuggestionConflict("This rule suggestion uses older ticket input; generate it again.")
            text = rule.text
        if provenance.active == active and ticket.predicted_solution == text:
            return ticket
        provenance.active = active
        persist_suggestion(session, ticket, provenance, text)
        if run is not None:
            run.is_current = True
        session.commit()
        session.refresh(ticket)
    except Exception:
        session.rollback()
        raise
    return ticket
