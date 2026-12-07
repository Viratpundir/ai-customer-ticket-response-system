import hashlib
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.solution_prediction import SolutionPredictionRun
from app.models.ticket import Ticket, utc_now
from app.schemas.ticket import MLSolutionPredictionRead
from app.services.solution_model import (
    MODEL_NAME,
    MODEL_VERSION,
    LocalSolutionModel,
    SolutionModelUnavailable,
    load_model,
    normalize_ticket,
)

PREDICTION_METHOD = "tfidf_word_character_cosine_nearest_neighbor"


class SolutionInputChanged(Exception):
    pass


@lru_cache(maxsize=2)
def _cached_model(path: str, modified_ns: int, size: int) -> LocalSolutionModel:
    return load_model(Path(path))


def get_solution_model(path: Path) -> LocalSolutionModel:
    try:
        resolved = path.expanduser().resolve()
        stat = resolved.stat()
        return _cached_model(str(resolved), stat.st_mtime_ns, stat.st_size)
    except OSError as error:
        raise SolutionModelUnavailable("Local solution model is unavailable.") from error


def _input_hash(subject: str, description: str) -> str:
    return hashlib.sha256(normalize_ticket(subject, description).encode("utf-8")).hexdigest()


def _read_prediction(run: SolutionPredictionRun, ticket: Ticket) -> MLSolutionPredictionRead:
    return MLSolutionPredictionRead(
        id=run.id,
        ticket_id=run.ticket_id,
        predicted_solution=run.predicted_solution,
        model_name=run.model_name,
        model_version=run.model_version,
        prediction_method=run.prediction_method,
        dataset_version=run.dataset_version,
        dataset_sha256=run.dataset_sha256,
        similarity=run.similarity,
        similarity_threshold=run.similarity_threshold,
        abstained=run.abstained,
        matched_example_ids=run.matched_example_ids,
        created_at=run.created_at,
        matches_current_input=run.input_hash == _input_hash(ticket.subject, ticket.description),
        is_current_suggestion=run.is_current and not run.abstained and run.predicted_solution == ticket.predicted_solution and run.input_hash == _input_hash(ticket.subject, ticket.description),
    )


def latest_solution_prediction(session: Session, ticket_id: int) -> MLSolutionPredictionRead | None:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        return None
    run = session.scalar(
        select(SolutionPredictionRun)
        .where(SolutionPredictionRun.ticket_id == ticket_id)
        .order_by(SolutionPredictionRun.created_at.desc(), SolutionPredictionRun.id.desc())
        .limit(1)
    )
    return _read_prediction(run, ticket) if run is not None else None


def predict_ticket_solution(session: Session, ticket_id: int, model_path: Path) -> MLSolutionPredictionRead | None:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        return None
    subject, description, previous_solution = ticket.subject, ticket.description, ticket.predicted_solution
    model = get_solution_model(model_path)
    prediction = model.predict(subject, description)
    run = SolutionPredictionRun(
        ticket_id=ticket_id,
        input_hash=_input_hash(subject, description),
        predicted_solution=prediction.predicted_solution,
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        prediction_method=PREDICTION_METHOD,
        dataset_version=model.dataset_version,
        dataset_sha256=model.dataset_sha256,
        similarity=prediction.similarity,
        similarity_threshold=model.threshold,
        abstained=prediction.abstained,
        is_current=not prediction.abstained,
        matched_example_ids=prediction.matched_example_ids,
    )
    try:
        if not prediction.abstained:
            previous_condition = Ticket.predicted_solution.is_(None) if previous_solution is None else Ticket.predicted_solution == previous_solution
            updated = session.execute(
                update(Ticket)
                .where(Ticket.id == ticket_id, Ticket.subject == subject, Ticket.description == description, previous_condition)
                .values(predicted_solution=prediction.predicted_solution, updated_at=utc_now())
                .execution_options(synchronize_session=False)
            )
            if updated.rowcount != 1:
                raise SolutionInputChanged("Ticket changed during prediction.")
            session.execute(
                update(SolutionPredictionRun)
                .where(SolutionPredictionRun.ticket_id == ticket_id, SolutionPredictionRun.is_current.is_(True))
                .values(is_current=False)
            )
        session.add(run)
        session.commit()
        session.refresh(run)
        session.refresh(ticket)
    except Exception:
        session.rollback()
        raise
    return _read_prediction(run, ticket)