from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas.dynamic_field import FieldName


class Settings(BaseSettings):
    app_name: str = "AI Customer Ticket Response System"
    environment: str = "development"
    database_url: str = "sqlite:///./data/tickets.db"
    api_prefix: str = "/api"
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ]
    )
    knowledge_storage_dir: Path = Path("./data/knowledge")
    max_upload_size_mb: int = Field(default=10, ge=1)
    document_chunk_size_tokens: int = Field(default=500, ge=1)
    document_chunk_overlap_tokens: int = Field(default=80, ge=0)
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_revision: str = "local"
    embedding_model_path: Path = Path("./models/all-MiniLM-L6-v2")
    embedding_device: str = "cpu"
    embedding_expected_dimension: int = Field(default=384, ge=1)
    embedding_batch_size: int = Field(default=4, ge=1, le=64)
    embedding_window_overlap_tokens: int = Field(default=32, ge=0)
    solution_model_path: Path = Path("./models/solution_predictor/v1.json")
    faiss_index_dir: Path = Path("./data/faiss")
    faiss_search_default_top_k: int = Field(default=10, ge=1, le=100)
    faiss_search_max_top_k: int = Field(default=100, ge=1, le=100)
    faiss_index_batch_size: int = Field(default=128, ge=1, le=1000)
    rag_retrieval_default_top_k: int = Field(default=5, ge=1, le=10)
    rag_retrieval_max_top_k: int = Field(default=10, ge=1, le=10)
    rag_retrieval_min_accepted_sources: int = Field(default=1, ge=1, le=10)
    rag_retrieval_candidate_limit: int = Field(default=50, ge=10, le=100)
    rag_retrieval_min_similarity: float | None = Field(default=None, ge=-1, le=1)
    rag_context_max_chars: int = Field(default=6000, ge=1, le=30000)
    rag_allowed_dynamic_field_names: list[FieldName] = Field(default_factory=list, max_length=100)
    ticket_retrieval_query_max_chars: int = Field(default=2000, ge=1, le=10000)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_connection_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    ollama_generation_timeout_seconds: float = Field(default=90.0, gt=0, le=600)
    ollama_max_prompt_chars: int = Field(default=12000, ge=1, le=100000)
    ollama_max_output_tokens: int = Field(default=800, ge=1, le=4096)
    ollama_temperature: float = Field(default=0.2, ge=0, le=2)
    ollama_top_p: float = Field(default=0.9, gt=0, le=1)
    ollama_keep_alive: str = "5m"
    ollama_num_ctx: int = Field(default=4096, ge=128, le=131072)

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> Self:
        for origin in self.cors_allowed_origins:
            if not origin.startswith(("http://127.0.0.1:", "http://localhost:")):
                raise ValueError("CORS origins must be local loopback HTTP addresses.")
        if self.document_chunk_overlap_tokens >= self.document_chunk_size_tokens:
            raise ValueError("Document chunk overlap must be smaller than chunk size.")
        if self.embedding_device != "cpu":
            raise ValueError("This phase supports CPU embedding inference only.")
        if self.embedding_window_overlap_tokens >= 256:
            raise ValueError("Embedding window overlap must be smaller than the model input window.")
        if self.faiss_search_default_top_k > self.faiss_search_max_top_k:
            raise ValueError("FAISS default top-K cannot exceed the maximum top-K.")
        if self.rag_retrieval_default_top_k > self.rag_retrieval_max_top_k:
            raise ValueError("RAG default top-K cannot exceed the RAG maximum top-K.")
        if self.rag_retrieval_min_accepted_sources > self.rag_retrieval_max_top_k:
            raise ValueError("Minimum accepted sources cannot exceed the RAG maximum top-K.")
        if self.rag_retrieval_candidate_limit < self.rag_retrieval_max_top_k:
            raise ValueError("RAG candidate limit cannot be smaller than maximum top-K.")
        if not self.ollama_base_url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("Ollama base URL must be a local loopback HTTP address.")
        if not self.ollama_model.strip():
            raise ValueError("Ollama model must not be empty.")
        if not self.ollama_keep_alive.strip():
            raise ValueError("Ollama keep_alive must not be empty.")
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()