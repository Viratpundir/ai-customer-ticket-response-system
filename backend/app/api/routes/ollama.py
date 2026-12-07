from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.ollama import (
    OllamaGenerateRead,
    OllamaGenerateRequest,
    OllamaHealthRead,
    OllamaModelsRead,
)
from app.services.ollama_client import (
    OllamaConnectionTimeoutError,
    OllamaGenerationTimeoutError,
    OllamaMalformedResponseError,
    OllamaModelMissingError,
    OllamaServerError,
    OllamaUnavailableError,
)

router = APIRouter(prefix="/llm", tags=["local llm"])


def _ollama_exception(error: Exception) -> HTTPException:
    if isinstance(error, OllamaConnectionTimeoutError):
        return HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail="Ollama connection timed out.")
    if isinstance(error, OllamaGenerationTimeoutError):
        return HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail="Ollama generation timed out.")
    if isinstance(error, OllamaModelMissingError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Configured Ollama model is not installed.")
    if isinstance(error, OllamaUnavailableError):
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Ollama is unavailable.")
    if isinstance(error, OllamaMalformedResponseError):
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Ollama returned a malformed response.")
    if isinstance(error, OllamaServerError):
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Ollama server generation failed.")
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Ollama generation failed.")


@router.get("/health", response_model=OllamaHealthRead)
async def ollama_health(request: Request) -> OllamaHealthRead:
    client = request.app.state.ollama_client
    try:
        available, version, _ = await client.health()
        model_installed = await client.verify_model()
        return OllamaHealthRead(
            available=available,
            ollama_version=version,
            configured_model=client.model,
            model_installed=model_installed,
            error_message=None,
        )
    except Exception as error:
        if isinstance(error, (OllamaConnectionTimeoutError, OllamaUnavailableError, OllamaServerError, OllamaMalformedResponseError)):
            raise _ollama_exception(error) from error
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Ollama health check failed.") from error


@router.get("/models", response_model=OllamaModelsRead)
async def ollama_models(request: Request) -> OllamaModelsRead:
    client = request.app.state.ollama_client
    try:
        models = await client.list_models()
        return OllamaModelsRead(
            models=[
                {
                    "name": model.name,
                    "size": model.size,
                    "parameter_size": model.parameter_size,
                    "quantization_level": model.quantization_level,
                    "context_length": model.context_length,
                }
                for model in models
            ]
        )
    except Exception as error:
        if isinstance(error, (OllamaConnectionTimeoutError, OllamaUnavailableError, OllamaServerError, OllamaMalformedResponseError)):
            raise _ollama_exception(error) from error
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Ollama model listing failed.") from error


@router.post("/generate", response_model=OllamaGenerateRead)
async def ollama_generate(
    request: Request,
    generate_request: OllamaGenerateRequest,
) -> OllamaGenerateRead:
    client = request.app.state.ollama_client
    try:
        options = generate_request.options
        generation = await client.generate(
            generate_request.prompt,
            temperature=options.temperature if options else None,
            top_p=options.top_p if options else None,
            max_output_tokens=options.max_output_tokens if options else None,
            num_ctx=options.num_ctx if options else None,
        )
        return OllamaGenerateRead(
            response=generation.response,
            model=generation.model,
            duration_seconds=generation.duration_seconds,
            prompt_eval_count=generation.prompt_eval_count,
            eval_count=generation.eval_count,
            done=generation.done,
        )
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error
    except Exception as error:
        if isinstance(error, (OllamaConnectionTimeoutError, OllamaGenerationTimeoutError, OllamaModelMissingError, OllamaUnavailableError, OllamaMalformedResponseError, OllamaServerError)):
            raise _ollama_exception(error) from error
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Ollama generation failed.") from error
