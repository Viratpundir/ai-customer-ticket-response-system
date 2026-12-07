import importlib.util

from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


class EmbeddingRuntimeHealth(BaseModel):
    model_name: str
    model_directory_present: bool
    dependencies_detected: bool
    model_loaded: bool
    expected_dimension: int


@router.get("/embeddings/health", response_model=EmbeddingRuntimeHealth)
def embedding_runtime_health(request: Request) -> EmbeddingRuntimeHealth:
    settings = request.app.state.settings
    provider = request.app.state.embedding_provider
    return EmbeddingRuntimeHealth(
        model_name=settings.embedding_model_name,
        model_directory_present=settings.embedding_model_path.expanduser().is_dir(),
        dependencies_detected=all(importlib.util.find_spec(name) is not None for name in ("torch", "sentence_transformers")),
        model_loaded=getattr(provider, "_model", None) is not None,
        expected_dimension=settings.embedding_expected_dimension,
    )