from functools import lru_cache
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.solution_prediction import SolutionPredictionRun
from app.models.ticket import Ticket
from app.schemas.ticket import MLSolutionPredictionRead, MLSuggestionReference
from app.services.suggestion_provenance import (
    SuggestionConflict,
    ml_input_hash as _input_hash,
    persist_suggestion,
    provenance_for,
    read_ml_prediction as _read_prediction,
)
from app.services.solution_model import (
    MODEL_NAME,
    LocalSolutionModel,
    SolutionModelUnavailable,
    load_model,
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
    subject, description = ticket.subject, ticket.description
    model = get_solution_model(model_path)
    prediction = model.predict(subject, description)
    run = SolutionPredictionRun(
        ticket_id=ticket_id,
        input_hash=_input_hash(subject, description),
        predicted_solution=prediction.predicted_solution,
        model_name=MODEL_NAME,
        model_version=model.model_version,
        prediction_method=PREDICTION_METHOD,
        dataset_version=model.dataset_version,
        dataset_sha256=model.dataset_sha256,
        similarity=prediction.similarity,
        similarity_threshold=model.threshold,
        abstained=prediction.abstained,
        is_current=False,
        matched_example_ids=prediction.matched_example_ids,
    )
    try:
        session.add(run)
        session.flush()
        if not prediction.abstained:
            if prediction.predicted_solution is None:
                raise ValueError("An accepted prediction must contain a solution.")
            provenance = provenance_for(ticket)
            provenance.active = MLSuggestionReference(prediction_run_id=run.id)
            try:
                persist_suggestion(session, ticket, provenance, prediction.predicted_solution)
            except SuggestionConflict as error:
                raise SolutionInputChanged(str(error)) from error
            run.is_current = True
        session.commit()
        session.refresh(run)
        session.refresh(ticket)
    except Exception:
        session.rollback()
        raise
    return _read_prediction(run, ticket)