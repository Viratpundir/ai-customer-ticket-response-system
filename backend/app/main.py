from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.health import router as health_router
from app.api.routes.fields import router as fields_router
from app.api.routes.knowledge import router as knowledge_router
from app.api.routes.tickets import router as tickets_router
from app.api.routes.vector_search import router as vector_search_router
from app.api.routes.ollama import router as ollama_router
from app.api.routes.solution_model import router as solution_model_router
from app.api.routes.rag_policy import router as rag_policy_router
from app.core.config import Settings, get_settings
from app.core.logging_config import configure_logging
from app.db.init_db import initialize_database
from app.db.session import create_database_engine, create_session_factory
from app.services.embedding_provider import LocalSentenceTransformerProvider
from app.services.ollama_client import OllamaClient
from app.services.rag_demo import RAGDemoError, validate_demo_runtime

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or get_settings()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_database_engine(app_settings.database_url)
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        try:
            initialize_database(engine)
            if app_settings.rag_demo_mode_enabled:
                with app.state.session_factory() as session:
                    validate_demo_runtime(session, app_settings, app.state.embedding_provider)
                models = await app.state.ollama_client.list_models()
                if not any(model.name == app_settings.ollama_model for model in models):
                    raise RAGDemoError("Demo requires the installed local Ollama model llama3.2:3b; no download or fallback was attempted.")
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.embedding_provider = LocalSentenceTransformerProvider(
        model_name=app_settings.embedding_model_name,
        model_revision=app_settings.embedding_model_revision,
        model_path=app_settings.embedding_model_path,
        expected_dimension=app_settings.embedding_expected_dimension,
        device=app_settings.embedding_device,
    )
    app.state.ollama_client = OllamaClient(
        base_url=app_settings.ollama_base_url,
        model=app_settings.ollama_model,
        connection_timeout_seconds=app_settings.ollama_connection_timeout_seconds,
        generation_timeout_seconds=app_settings.ollama_generation_timeout_seconds,
        max_prompt_chars=app_settings.ollama_max_prompt_chars,
        max_output_tokens=app_settings.ollama_max_output_tokens,
        temperature=app_settings.ollama_temperature,
        top_p=app_settings.ollama_top_p,
        keep_alive=app_settings.ollama_keep_alive,
        num_ctx=app_settings.ollama_num_ctx,
        max_concurrency=1,
    )
    app.include_router(health_router, prefix=app_settings.api_prefix)
    app.include_router(fields_router, prefix=app_settings.api_prefix)
    app.include_router(knowledge_router, prefix=app_settings.api_prefix)
    app.include_router(vector_search_router, prefix=app_settings.api_prefix)
    app.include_router(ollama_router, prefix=app_settings.api_prefix)
    app.include_router(solution_model_router, prefix=app_settings.api_prefix)
    app.include_router(rag_policy_router, prefix=app_settings.api_prefix)
    app.include_router(tickets_router, prefix=app_settings.api_prefix)

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(
        request: Request, exception: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error while processing %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected error occurred."},
        )

    return app


app = create_app()