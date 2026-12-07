from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class OllamaGenerateOptions(BaseModel):
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_output_tokens: int | None = Field(default=None, ge=1, le=4096)
    num_ctx: int | None = Field(default=None, ge=128, le=131072)

    model_config = ConfigDict(extra="forbid")


class OllamaGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    options: OllamaGenerateOptions | None = None

    model_config = ConfigDict(extra="forbid")


class OllamaModelMetadata(BaseModel):
    name: str
    size: int | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    context_length: int | None = None


class OllamaHealthRead(BaseModel):
    available: bool
    ollama_version: str | None = None
    configured_model: str
    model_installed: bool
    error_message: str | None = None


class OllamaModelsRead(BaseModel):
    models: list[OllamaModelMetadata]


class OllamaGenerateRead(BaseModel):
    response: str
    model: str
    duration_seconds: float
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    done: bool
