from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter(prefix="/ml/solution", tags=["local solution model"])


class SolutionModelHealth(BaseModel):
    available: bool
    model_name: str | None = None
    model_version: str | None = None
    dataset_version: str | None = None
    prediction_method: str | None = None
    error_message: str | None = None


@router.get("/health", response_model=SolutionModelHealth)
def solution_model_health(request: Request) -> SolutionModelHealth:
    try:
        from app.services.solution_model import MODEL_NAME, MODEL_VERSION, SolutionModelUnavailable
        from app.services.solution_prediction import PREDICTION_METHOD, get_solution_model

        model = get_solution_model(request.app.state.settings.solution_model_path)
        return SolutionModelHealth(
            available=True,
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            dataset_version=model.dataset_version,
            prediction_method=PREDICTION_METHOD,
        )
    except ImportError:
        return SolutionModelHealth(available=False, error_message="Local solution model dependencies are unavailable.")
    except SolutionModelUnavailable:
        return SolutionModelHealth(available=False, error_message="Local solution model is unavailable.")