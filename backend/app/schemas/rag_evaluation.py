from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

EvaluationSourceKey = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=3,
        max_length=120,
        pattern=r"^[a-z][a-z0-9_]*:[0-9]+$",
    ),
]
EvaluationScenario = Literal[
    "standard",
    "hard_negative",
    "no_evidence",
    "multi_relevant",
    "conflicting_evidence",
]


class RAGEvaluationChunk(BaseModel):
    source_key: EvaluationSourceKey
    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    text: str = Field(min_length=1, max_length=10000)

    model_config = ConfigDict(extra="forbid")


class RAGEvaluationDocument(BaseModel):
    document_key: str = Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9_]*$")
    filename: str = Field(min_length=1, max_length=255)
    file_type: Literal["txt", "md"]
    chunks: list[RAGEvaluationChunk] = Field(min_length=1, max_length=100)

    @field_validator("filename")
    @classmethod
    def require_filename_not_path(cls, value: str) -> str:
        if "/" in value or "\\" in value or value in {".", ".."}:
            raise ValueError("Evaluation document filename must be a basename.")
        return value

    @model_validator(mode="after")
    def validate_chunk_keys(self) -> "RAGEvaluationDocument":
        if len({chunk.source_key for chunk in self.chunks}) != len(self.chunks):
            raise ValueError("Evaluation source keys must be unique.")
        expected_prefix = f"{self.document_key}:"
        if any(not chunk.source_key.startswith(expected_prefix) for chunk in self.chunks):
            raise ValueError("Evaluation source keys must use their document key.")
        if len({chunk.chunk_index for chunk in self.chunks}) != len(self.chunks):
            raise ValueError("Chunk indexes must be unique within a document.")
        return self

    model_config = ConfigDict(extra="forbid")


class RAGEvaluationCase(BaseModel):
    case_id: str = Field(min_length=1, max_length=100, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    category: str = Field(min_length=1, max_length=80)
    query: str = Field(min_length=1, max_length=2000)
    expected_source_keys: list[EvaluationSourceKey] = Field(default_factory=list, max_length=100)
    scenario_tags: list[EvaluationScenario] = Field(default_factory=list, max_length=5)

    @field_validator("expected_source_keys")
    @classmethod
    def require_unique_expected_sources(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Expected source keys must be unique per case.")
        return values

    model_config = ConfigDict(extra="forbid")


class RAGEvaluationDataset(BaseModel):
    dataset_version: str = Field(min_length=1, max_length=40)
    dataset_kind: Literal["synthetic", "production_curated"]
    description: str = Field(min_length=1, max_length=500)
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5], min_length=1, max_length=10)
    minimum_cases_for_recommendation: int = Field(default=30, ge=1)
    minimum_no_evidence_cases_for_recommendation: int = Field(default=10, ge=1)
    minimum_relevant_judgments_for_recommendation: int = Field(default=30, ge=1)
    documents: list[RAGEvaluationDocument] = Field(min_length=1, max_length=100)
    cases: list[RAGEvaluationCase] = Field(min_length=1, max_length=500)

    @field_validator("k_values")
    @classmethod
    def require_unique_positive_k_values(cls, values: list[int]) -> list[int]:
        if any(value < 1 or value > 10 for value in values):
            raise ValueError("Evaluation K values must be between 1 and 10.")
        if len(values) != len(set(values)):
            raise ValueError("Evaluation K values must be unique.")
        return sorted(values)

    @model_validator(mode="after")
    def validate_dataset_references(self) -> "RAGEvaluationDataset":
        if len({document.document_key for document in self.documents}) != len(self.documents):
            raise ValueError("Evaluation document keys must be unique.")
        if len({document.filename for document in self.documents}) != len(self.documents):
            raise ValueError("Evaluation filenames must be unique.")
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("Evaluation case IDs must be unique.")
        known_sources = {
            chunk.source_key for document in self.documents for chunk in document.chunks
        }
        if any(
            source_key not in known_sources
            for case in self.cases
            for source_key in case.expected_source_keys
        ):
            raise ValueError("An evaluation case references an unknown source key.")
        return self

    model_config = ConfigDict(extra="forbid")


class RAGEvaluationHit(BaseModel):
    source_key: EvaluationSourceKey
    similarity_score: float = Field(ge=-1.01, le=1.01)

    @field_validator("similarity_score")
    @classmethod
    def require_finite_score(cls, value: float) -> float:
        import math

        if not math.isfinite(value):
            raise ValueError("Similarity score must be finite.")
        return value

    model_config = ConfigDict(extra="forbid")


class RAGMetricsAtK(BaseModel):
    k: int = Field(ge=1)
    precision_at_k: float = Field(ge=0, le=1)
    recall_at_k: float | None = Field(default=None, ge=0, le=1)
    recall_defined_query_count: int = Field(ge=0)
    hit_rate_at_k: float = Field(ge=0, le=1)
    hit_rate_answerable_at_k: float | None = Field(default=None, ge=0, le=1)
    mean_reciprocal_rank_at_k: float = Field(ge=0, le=1)
    no_evidence_false_positive_rate: float | None = Field(default=None, ge=0, le=1)
    no_evidence_query_count: int = Field(ge=0)


class RAGEvaluationCaseResult(BaseModel):
    case_id: str
    category: str
    scenario_tags: list[EvaluationScenario] = Field(default_factory=list)
    has_relevant_sources: bool
    expected_source_keys: list[EvaluationSourceKey]
    retrieved: list[RAGEvaluationHit]


class RAGThresholdComparison(BaseModel):
    threshold: float = Field(ge=-1, le=1)
    relevant_evidence_accepted: int = Field(ge=0)
    irrelevant_evidence_accepted: int = Field(ge=0)
    relevant_evidence_rejected: int = Field(ge=0)
    no_evidence_queries_incorrectly_accepted: int = Field(ge=0)
    no_evidence_query_count: int = Field(ge=0)
    false_positive_rate: float | None = Field(default=None, ge=0, le=1)
    false_positive_evidence_rate: float = Field(ge=0, le=1)
    evidence_coverage: float | None = Field(default=None, ge=0, le=1)


class RAGEvaluationReport(BaseModel):
    report_version: str = "rag-evaluation-report-v1"
    status: Literal["completed", "unavailable"]
    dataset_version: str
    dataset_kind: Literal["synthetic", "production_curated"]
    dataset_sha256: str
    dataset_case_count: int = Field(ge=0)
    dataset_composition: dict[str, object]
    no_evidence_case_count: int = Field(ge=0)
    relevant_judgment_count: int = Field(ge=0)
    evaluation_configuration: dict[str, object]
    embedding_configuration: dict[str, object]
    faiss_generation_id: str | None = None
    metrics_by_k: list[RAGMetricsAtK] = Field(default_factory=list)
    per_case_results: list[RAGEvaluationCaseResult] = Field(default_factory=list)
    threshold_comparisons: list[RAGThresholdComparison] = Field(default_factory=list)
    recommended_threshold: float | None = Field(default=None, ge=-1, le=1)
    recommendation_status: str
    recommendation_reason: str
    known_limitations: list[str] = Field(default_factory=list)
    failure_code: str | None = None

    model_config = ConfigDict(extra="forbid")