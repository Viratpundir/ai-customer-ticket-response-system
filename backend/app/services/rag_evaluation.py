from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.init_db import initialize_database
from app.db.session import create_database_engine, create_session_factory
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.schemas.rag_evaluation import (
    RAGEvaluationCase,
    RAGEvaluationCaseResult,
    RAGEvaluationDataset,
    RAGEvaluationHit,
    RAGEvaluationReport,
    RAGMetricsAtK,
    RAGThresholdComparison,
)
from app.services.document_embeddings import (
    _configuration_fingerprint,
    embed_document_chunks,
)
from app.services.embedding_provider import (
    EmbeddingModelUnavailableError,
    EmbeddingProvider,
    LocalSentenceTransformerProvider,
)
from app.services.rag_context import MAX_CONTEXT_CHUNKS_PER_DOCUMENT
from app.services.ticket_retrieval import (
    TicketRetrievalEmbeddingError,
    TicketRetrievalIndexUnavailableError,
    retrieve_ticket_knowledge,
)
from app.services.vector_index import (
    DISTANCE_METRIC,
    INDEX_FORMAT,
    VectorIndexUnavailableError,
    rebuild_local_index,
)


class RAGEvaluationDataError(Exception):
    pass


class RAGEvaluationUnavailableError(Exception):
    def __init__(self, failure_code: str) -> None:
        self.failure_code = failure_code
        super().__init__("Local retrieval evaluation could not be completed.")


def load_evaluation_dataset(path: Path) -> RAGEvaluationDataset:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return RAGEvaluationDataset.model_validate(payload)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise RAGEvaluationDataError("Evaluation dataset is invalid or unreadable.") from error


def _dataset_digest(dataset: RAGEvaluationDataset) -> str:
    canonical = json.dumps(
        dataset.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _dataset_composition(dataset: RAGEvaluationDataset) -> dict[str, object]:
    category_counts: dict[str, int] = {}
    scenario_counts: dict[str, int] = {}
    for case in dataset.cases:
        category_counts[case.category] = category_counts.get(case.category, 0) + 1
        for scenario in case.scenario_tags:
            scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
    return {
        "document_count": len(dataset.documents),
        "chunk_count": sum(len(document.chunks) for document in dataset.documents),
        "category_counts": dict(sorted(category_counts.items())),
        "scenario_counts": dict(sorted(scenario_counts.items())),
    }


def _recommendation_policy(dataset: RAGEvaluationDataset) -> dict[str, object]:
    return {
        "required_dataset_kind": "production_curated",
        "minimum_cases": dataset.minimum_cases_for_recommendation,
        "minimum_no_evidence_cases": dataset.minimum_no_evidence_cases_for_recommendation,
        "minimum_relevant_judgments": dataset.minimum_relevant_judgments_for_recommendation,
        "selection_rule": (
            "Among measured thresholds with zero false-positive no-evidence queries, "
            "select maximum evidence coverage; break ties with the lowest threshold."
        ),
        "production_setting_is_never_changed_by_evaluation": True,
    }


def _validate_ranked_results(
    dataset: RAGEvaluationDataset,
    ranked_results: Mapping[str, Sequence[RAGEvaluationHit]],
) -> dict[str, list[RAGEvaluationHit]]:
    expected_cases = {case.case_id for case in dataset.cases}
    if set(ranked_results) != expected_cases:
        raise RAGEvaluationDataError(
            "Ranked results must contain exactly one entry for every evaluation case."
        )
    known_sources = {
        chunk.source_key for document in dataset.documents for chunk in document.chunks
    }
    normalized: dict[str, list[RAGEvaluationHit]] = {}
    for case in dataset.cases:
        unique_hits: list[RAGEvaluationHit] = []
        seen_sources: set[str] = set()
        for raw_hit in ranked_results[case.case_id]:
            try:
                hit = (
                    raw_hit
                    if isinstance(raw_hit, RAGEvaluationHit)
                    else RAGEvaluationHit.model_validate(raw_hit)
                )
            except ValueError as error:
                raise RAGEvaluationDataError("Retrieved evaluation result is invalid.") from error
            if hit.source_key not in known_sources:
                raise RAGEvaluationDataError("Retrieved result references an unknown source key.")
            if hit.source_key in seen_sources:
                continue
            seen_sources.add(hit.source_key)
            unique_hits.append(hit)
        normalized[case.case_id] = unique_hits
    return normalized


def calculate_retrieval_metrics(
    cases: Sequence[RAGEvaluationCase],
    results: Mapping[str, Sequence[RAGEvaluationHit]],
    k_values: Sequence[int],
) -> list[RAGMetricsAtK]:
    output: list[RAGMetricsAtK] = []
    no_evidence_cases = [case for case in cases if not case.expected_source_keys]
    answerable_cases = [case for case in cases if case.expected_source_keys]

    for k in k_values:
        precisions: list[float] = []
        recalls: list[float] = []
        reciprocal_ranks: list[float] = []
        hits_all = 0
        hits_answerable = 0
        no_evidence_false_positives = 0

        for case in cases:
            retrieved = list(results[case.case_id][:k])
            expected = set(case.expected_source_keys)
            relevant_positions = [
                position
                for position, hit in enumerate(retrieved, start=1)
                if hit.source_key in expected
            ]
            relevant_count = len(relevant_positions)
            precisions.append(relevant_count / k)
            if expected:
                recalls.append(relevant_count / len(expected))
                if relevant_count:
                    hits_answerable += 1
            if relevant_count:
                hits_all += 1
                reciprocal_ranks.append(1.0 / relevant_positions[0])
            else:
                reciprocal_ranks.append(0.0)
            if not expected and retrieved:
                no_evidence_false_positives += 1

        output.append(
            RAGMetricsAtK(
                k=k,
                precision_at_k=round(sum(precisions) / len(cases), 6),
                recall_at_k=round(sum(recalls) / len(recalls), 6) if recalls else None,
                recall_defined_query_count=len(recalls),
                hit_rate_at_k=round(hits_all / len(cases), 6),
                hit_rate_answerable_at_k=(
                    round(hits_answerable / len(answerable_cases), 6)
                    if answerable_cases
                    else None
                ),
                mean_reciprocal_rank_at_k=round(
                    sum(reciprocal_ranks) / len(cases), 6
                ),
                no_evidence_false_positive_rate=(
                    round(no_evidence_false_positives / len(no_evidence_cases), 6)
                    if no_evidence_cases
                    else None
                ),
                no_evidence_query_count=len(no_evidence_cases),
            )
        )
    return output


def _threshold_candidates(results: Mapping[str, Sequence[RAGEvaluationHit]]) -> list[float]:
    observed = sorted(
        {round(hit.similarity_score, 6) for hits in results.values() for hit in hits}
    )
    candidates = {-1.0, 1.0, *observed}
    candidates.update(
        round((lower + upper) / 2, 6)
        for lower, upper in zip(observed, observed[1:])
    )
    return sorted(candidates)


def compare_similarity_thresholds(
    dataset: RAGEvaluationDataset,
    results: Mapping[str, Sequence[RAGEvaluationHit]],
) -> list[RAGThresholdComparison]:
    no_evidence_cases = [case for case in dataset.cases if not case.expected_source_keys]
    total_relevant = sum(len(case.expected_source_keys) for case in dataset.cases)
    output: list[RAGThresholdComparison] = []

    for threshold in _threshold_candidates(results):
        relevant_accepted = 0
        irrelevant_accepted = 0
        false_positive_queries = 0
        for case in dataset.cases:
            expected = set(case.expected_source_keys)
            accepted = [
                hit
                for hit in results[case.case_id]
                if hit.similarity_score >= threshold
            ]
            relevant_accepted += sum(hit.source_key in expected for hit in accepted)
            irrelevant_accepted += sum(hit.source_key not in expected for hit in accepted)
            if not expected and accepted:
                false_positive_queries += 1

        accepted_total = relevant_accepted + irrelevant_accepted
        output.append(
            RAGThresholdComparison(
                threshold=threshold,
                relevant_evidence_accepted=relevant_accepted,
                irrelevant_evidence_accepted=irrelevant_accepted,
                relevant_evidence_rejected=total_relevant - relevant_accepted,
                no_evidence_queries_incorrectly_accepted=false_positive_queries,
                no_evidence_query_count=len(no_evidence_cases),
                false_positive_rate=(
                    round(false_positive_queries / len(no_evidence_cases), 6)
                    if no_evidence_cases
                    else None
                ),
                false_positive_evidence_rate=(
                    round(irrelevant_accepted / accepted_total, 6)
                    if accepted_total
                    else 0.0
                ),
                evidence_coverage=(
                    round(relevant_accepted / total_relevant, 6)
                    if total_relevant
                    else None
                ),
            )
        )
    return output


def _recommend_threshold(
    dataset: RAGEvaluationDataset,
    comparisons: Sequence[RAGThresholdComparison],
) -> tuple[float | None, str, str]:
    no_evidence_count = sum(not case.expected_source_keys for case in dataset.cases)
    relevant_judgments = sum(len(case.expected_source_keys) for case in dataset.cases)
    policy_met = (
        dataset.dataset_kind == "production_curated"
        and len(dataset.cases) >= dataset.minimum_cases_for_recommendation
        and no_evidence_count >= dataset.minimum_no_evidence_cases_for_recommendation
        and relevant_judgments >= dataset.minimum_relevant_judgments_for_recommendation
    )
    if not policy_met:
        return (
            None,
            "provisional",
            "No production threshold recommendation: dataset is synthetic or below the declared minimum case, no-evidence, or relevance-judgment counts.",
        )

    zero_false_positive = [
        row
        for row in comparisons
        if row.false_positive_rate == 0.0 and row.evidence_coverage is not None
    ]
    if not zero_false_positive:
        return (
            None,
            "not_recommended",
            "No tested threshold achieved zero false-positive acceptance on no-evidence queries.",
        )
    best_coverage = max(row.evidence_coverage for row in zero_false_positive)
    selected = min(
        (row for row in zero_false_positive if row.evidence_coverage == best_coverage),
        key=lambda row: row.threshold,
    )
    return (
        selected.threshold,
        "candidate_for_review",
        "Selected the lowest observed-score boundary with zero no-evidence false positives and maximum evidence coverage; human review is required before production use.",
    )


def build_rag_evaluation_report(
    dataset: RAGEvaluationDataset,
    ranked_results: Mapping[str, Sequence[RAGEvaluationHit]],
    *,
    evaluation_configuration: Mapping[str, object],
    embedding_configuration: Mapping[str, object],
    faiss_generation_id: str | None,
) -> RAGEvaluationReport:
    normalized_results = _validate_ranked_results(dataset, ranked_results)
    metrics = calculate_retrieval_metrics(dataset.cases, normalized_results, dataset.k_values)
    threshold_rows = compare_similarity_thresholds(dataset, normalized_results)
    recommended_threshold, recommendation_status, recommendation_reason = (
        _recommend_threshold(dataset, threshold_rows)
    )
    per_case = [
        RAGEvaluationCaseResult(
            case_id=case.case_id,
            category=case.category,
            scenario_tags=case.scenario_tags,
            has_relevant_sources=bool(case.expected_source_keys),
            expected_source_keys=case.expected_source_keys,
            retrieved=list(normalized_results[case.case_id]),
        )
        for case in dataset.cases
    ]
    limitations = [
        "Scores are cosine similarities, not probabilities or measures of answer correctness.",
        "The evaluation is retrieval-only and does not evaluate prompt quality or generated responses.",
        "Synthetic or small datasets cannot establish production retrieval quality.",
        "Conflicting evidence cases label both conflicting chunks as relevant; this does not assess factual resolution.",
    ]
    if dataset.dataset_kind == "synthetic":
        limitations.append("This dataset is synthetic and is not representative of live customer traffic.")
    return RAGEvaluationReport(
        status="completed",
        dataset_version=dataset.dataset_version,
        dataset_kind=dataset.dataset_kind,
        dataset_sha256=_dataset_digest(dataset),
        dataset_case_count=len(dataset.cases),
        dataset_composition=_dataset_composition(dataset),
        no_evidence_case_count=sum(not case.expected_source_keys for case in dataset.cases),
        relevant_judgment_count=sum(len(case.expected_source_keys) for case in dataset.cases),
        evaluation_configuration={
            **dict(evaluation_configuration),
            "metric_definitions": {
                "precision_at_k": "macro mean; denominator is fixed K; missing ranks count as non-relevant",
                "recall_at_k": "macro mean over answerable queries only; null when no query has relevant labels",
                "hit_rate_at_k": "fraction of all queries with at least one relevant result; no-evidence queries contribute zero",
                "mean_reciprocal_rank_at_k": "mean reciprocal rank of first relevant result over all queries; no hit contributes zero",
                "no_evidence_false_positive_rate": "fraction of no-evidence queries with at least one returned result at K",
            },
            "threshold_recommendation_policy": _recommendation_policy(dataset),
        },
        embedding_configuration=dict(embedding_configuration),
        faiss_generation_id=faiss_generation_id,
        metrics_by_k=metrics,
        per_case_results=per_case,
        threshold_comparisons=threshold_rows,
        recommended_threshold=recommended_threshold,
        recommendation_status=recommendation_status,
        recommendation_reason=recommendation_reason,
        known_limitations=limitations,
    )


def unavailable_rag_evaluation_report(
    dataset: RAGEvaluationDataset,
    settings: Settings,
    *,
    failure_code: str,
) -> RAGEvaluationReport:
    return RAGEvaluationReport(
        status="unavailable",
        dataset_version=dataset.dataset_version,
        dataset_kind=dataset.dataset_kind,
        dataset_sha256=_dataset_digest(dataset),
        dataset_case_count=len(dataset.cases),
        dataset_composition=_dataset_composition(dataset),
        no_evidence_case_count=sum(not case.expected_source_keys for case in dataset.cases),
        relevant_judgment_count=sum(len(case.expected_source_keys) for case in dataset.cases),
        evaluation_configuration={
            "k_values": dataset.k_values,
            "retrieval_top_k": max(dataset.k_values),
            "minimum_accepted_sources": settings.rag_retrieval_min_accepted_sources,
            "embedding_batch_size": settings.embedding_batch_size,
            "embedding_window_overlap_tokens": settings.embedding_window_overlap_tokens,
            "index_rebuild_batch_size": settings.faiss_index_batch_size,
            "dimension": settings.embedding_expected_dimension,
            "production_default_similarity_threshold": settings.rag_retrieval_min_similarity,
            "threshold_application": "per retrieved result, inclusive score >= candidate threshold",
            "threshold_candidate_method": "observed score boundaries and adjacent midpoints",
            "threshold_recommendation_policy": _recommendation_policy(dataset),
            "distance_metric": DISTANCE_METRIC,
            "index_format": INDEX_FORMAT,
        },
        embedding_configuration={
            "model_name": settings.embedding_model_name,
            "model_revision": settings.embedding_model_revision,
            "dimension": settings.embedding_expected_dimension,
            "device": settings.embedding_device,
        },
        faiss_generation_id=None,
        recommendation_status="provisional",
        recommendation_reason=(
            "No measured retrieval scores are available; no threshold recommendation is possible."
        ),
        known_limitations=[
            "The configured local embedding artifact was unavailable; evaluation did not run.",
            "No synthetic substitute scores were generated or used for calibration.",
            "The dataset is synthetic and is not representative of live customer traffic.",
        ],
        failure_code=failure_code,
    )


def run_isolated_rag_evaluation(
    dataset: RAGEvaluationDataset,
    settings: Settings,
    provider: EmbeddingProvider,
) -> RAGEvaluationReport:
    """Embed and retrieve only synthetic evaluation documents in temporary storage."""
    top_k = max(dataset.k_values)
    if top_k > settings.rag_retrieval_max_top_k:
        raise RAGEvaluationDataError("Dataset K values exceed the configured retrieval maximum.")

    with tempfile.TemporaryDirectory(prefix="rag-evaluation-") as temporary_directory:
        temporary_root = Path(temporary_directory)
        isolated_settings = settings.model_copy(
            update={
                "database_url": f"sqlite:///{temporary_root / 'evaluation.db'}",
                "faiss_index_dir": temporary_root / "faiss",
                "knowledge_storage_dir": temporary_root / "knowledge",
                "rag_retrieval_min_similarity": None,
            }
        )
        engine = create_database_engine(isolated_settings.database_url)
        try:
            initialize_database(engine)
            factory = create_session_factory(engine)
            with factory() as session:
                documents: dict[str, KnowledgeDocument] = {}
                source_key_by_location: dict[tuple[int, int], str] = {}
                for evaluation_document in dataset.documents:
                    content = "\n\n".join(chunk.text for chunk in evaluation_document.chunks)
                    document = KnowledgeDocument(
                        document_name=evaluation_document.filename,
                        original_filename=evaluation_document.filename,
                        storage_path=str(temporary_root / "knowledge" / evaluation_document.filename),
                        file_type=evaluation_document.file_type,
                        file_size=max(1, len(content.encode("utf-8"))),
                        sha256_hash=sha256(content.encode("utf-8")).hexdigest(),
                        processing_status="processed",
                    )
                    session.add(document)
                    session.flush()
                    documents[evaluation_document.document_key] = document
                    for evaluation_chunk in evaluation_document.chunks:
                        chunk = DocumentChunk(
                            document_id=document.id,
                            chunk_index=evaluation_chunk.chunk_index,
                            chunk_text=evaluation_chunk.text,
                            page_number=evaluation_chunk.page_number,
                            token_count=max(1, len(evaluation_chunk.text.split())),
                        )
                        session.add(chunk)
                        session.flush()
                        source_key_by_location[(document.id, chunk.chunk_index)] = (
                            evaluation_chunk.source_key
                        )
                session.commit()

                for document in documents.values():
                    embedding_run = embed_document_chunks(
                        session,
                        document.id,
                        provider,
                        expected_dimension=isolated_settings.embedding_expected_dimension,
                        batch_size=isolated_settings.embedding_batch_size,
                        window_overlap_tokens=isolated_settings.embedding_window_overlap_tokens,
                    )
                    if embedding_run is None or embedding_run.status != "completed":
                        raise RAGEvaluationUnavailableError("embedding_failed")

                rebuild = rebuild_local_index(
                    session,
                    index_directory=isolated_settings.faiss_index_dir,
                    dimension=isolated_settings.embedding_expected_dimension,
                    batch_size=isolated_settings.faiss_index_batch_size,
                )

                ranked_results: dict[str, list[RAGEvaluationHit]] = {}
                for case in dataset.cases:
                    retrieval = retrieve_ticket_knowledge(
                        session,
                        case.query,
                        provider,
                        isolated_settings,
                        top_k=top_k,
                    )
                    case_hits: list[RAGEvaluationHit] = []
                    for result in retrieval.results:
                        source_key = source_key_by_location.get(
                            (result.document_id, result.chunk_index)
                        )
                        if source_key is None:
                            raise RAGEvaluationDataError(
                                "Retrieved evaluation chunk has no dataset source key."
                            )
                        case_hits.append(
                            RAGEvaluationHit(
                                source_key=source_key,
                                similarity_score=result.similarity_score,
                            )
                        )
                    ranked_results[case.case_id] = case_hits

                fingerprint = _configuration_fingerprint(
                    provider,
                    batch_size=isolated_settings.embedding_batch_size,
                    window_overlap_tokens=isolated_settings.embedding_window_overlap_tokens,
                )
                embedding_configuration = {
                    "model_name": provider.model_name,
                    "model_revision": provider.model_revision,
                    "artifact_fingerprint": provider.artifact_fingerprint,
                    "config_fingerprint": fingerprint,
                    "dimension": provider.dimension,
                    "max_input_tokens": provider.max_input_tokens,
                    "device": settings.embedding_device,
                }
                evaluation_configuration = {
                    "k_values": dataset.k_values,
                    "retrieval_top_k": top_k,
                    "minimum_accepted_sources": isolated_settings.rag_retrieval_min_accepted_sources,
                    "candidate_limit": isolated_settings.rag_retrieval_candidate_limit,
                    "embedding_batch_size": isolated_settings.embedding_batch_size,
                    "embedding_window_overlap_tokens": isolated_settings.embedding_window_overlap_tokens,
                    "index_rebuild_batch_size": isolated_settings.faiss_index_batch_size,
                    "production_default_similarity_threshold": settings.rag_retrieval_min_similarity,
                    "evaluation_threshold": None,
                    "threshold_application": "per retrieved result, inclusive score >= candidate threshold",
                    "threshold_candidate_method": "observed score boundaries and adjacent midpoints",
                    "distance_metric": DISTANCE_METRIC,
                    "index_format": INDEX_FORMAT,
                    "max_chunks_per_document": MAX_CONTEXT_CHUNKS_PER_DOCUMENT,
                }
                return build_rag_evaluation_report(
                    dataset,
                    ranked_results,
                    evaluation_configuration=evaluation_configuration,
                    embedding_configuration=embedding_configuration,
                    faiss_generation_id=rebuild["generation_id"],
                )
        except RAGEvaluationUnavailableError:
            raise
        except (EmbeddingModelUnavailableError, TicketRetrievalEmbeddingError) as error:
            raise RAGEvaluationUnavailableError("embedding_unavailable") from error
        except (TicketRetrievalIndexUnavailableError, VectorIndexUnavailableError) as error:
            raise RAGEvaluationUnavailableError("faiss_unavailable") from error
        finally:
            engine.dispose()


def render_rag_evaluation_markdown(report: RAGEvaluationReport) -> str:
    lines = [
        "# Local RAG Retrieval Evaluation",
        "",
        f"- Status: `{report.status}`",
        f"- Dataset: `{report.dataset_version}` (`{report.dataset_kind}`)",
        f"- Dataset SHA-256: `{report.dataset_sha256}`",
        f"- Cases: {report.dataset_case_count}",
        f"- No-evidence cases: {report.no_evidence_case_count}",
        f"- Relevant source judgments: {report.relevant_judgment_count}",
        f"- Documents/chunks: {report.dataset_composition.get('document_count')} / {report.dataset_composition.get('chunk_count')}",
        f"- FAISS generation: `{report.faiss_generation_id or 'unavailable'}`",
        "",
        "## Configuration",
        "",
        f"- Embedding model: `{report.embedding_configuration.get('model_name', 'unavailable')}`",
        f"- Embedding revision: `{report.embedding_configuration.get('model_revision', 'unavailable')}`",
        f"- Embedding dimension: `{report.embedding_configuration.get('dimension', 'unavailable')}`",
        f"- Distance metric: `{report.evaluation_configuration.get('distance_metric', 'unavailable')}`",
        f"- Production default threshold: `{report.evaluation_configuration.get('production_default_similarity_threshold')}`",
        "- Evaluation did not change production settings or the active index.",
            f"- Threshold recommendation policy: `{report.evaluation_configuration.get('threshold_recommendation_policy')}`",
        "",
        "## Metrics by K",
        "",
        "Precision uses K as a fixed denominator; missing results count as non-relevant. Recall is averaged over answerable queries only and is `n/a` when there are no relevant labels. Hit rate and MRR include no-evidence queries, which contribute zero. No-evidence false-positive rate is the fraction of no-evidence queries with at least one result.",
        "",
        "| K | Precision@K | Recall@K (answerable only) | Hit Rate@K | Hit Rate@K (answerable) | MRR@K | No-evidence FP rate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if report.metrics_by_k:
        for metric in report.metrics_by_k:
            lines.append(
                "| {k} | {precision:.3f} | {recall} | {hit:.3f} | {answerable} | {mrr:.3f} | {false_positive} |".format(
                    k=metric.k,
                    precision=metric.precision_at_k,
                    recall=(f"{metric.recall_at_k:.3f}" if metric.recall_at_k is not None else "n/a"),
                    hit=metric.hit_rate_at_k,
                    answerable=(f"{metric.hit_rate_answerable_at_k:.3f}" if metric.hit_rate_answerable_at_k is not None else "n/a"),
                    mrr=metric.mean_reciprocal_rank_at_k,
                    false_positive=(f"{metric.no_evidence_false_positive_rate:.3f}" if metric.no_evidence_false_positive_rate is not None else "n/a"),
                )
            )
    else:
        lines.append("| n/a | No measurements: evaluation was unavailable. | n/a | n/a | n/a | n/a | n/a |")

    lines.extend(
        [
            "",
            "## Threshold Sweep",
            "",
            "Threshold candidates are derived from measured score boundaries and adjacent midpoints. A result is accepted when `similarity_score >= threshold`. This per-result sweep is for analysis only; the production retrieval service's default threshold remains unchanged.",
            "",
            "| Threshold | Relevant accepted | Irrelevant accepted | Relevant rejected | No-evidence queries incorrectly accepted | False-positive rate | Evidence coverage |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if report.threshold_comparisons:
        for comparison in report.threshold_comparisons:
            lines.append(
                "| {threshold:.6f} | {relevant} | {irrelevant} | {rejected} | {noevidence} | {fpr} | {coverage} |".format(
                    threshold=comparison.threshold,
                    relevant=comparison.relevant_evidence_accepted,
                    irrelevant=comparison.irrelevant_evidence_accepted,
                    rejected=comparison.relevant_evidence_rejected,
                    noevidence=comparison.no_evidence_queries_incorrectly_accepted,
                    fpr=(f"{comparison.false_positive_rate:.3f}" if comparison.false_positive_rate is not None else "n/a"),
                    coverage=(f"{comparison.evidence_coverage:.3f}" if comparison.evidence_coverage is not None else "n/a"),
                )
            )
    else:
        lines.append("| n/a | No measured thresholds; local embedding evaluation was unavailable. | n/a | n/a | n/a | n/a | n/a |")

    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"- Status: `{report.recommendation_status}`",
            f"- Recommended threshold: `{report.recommended_threshold}`",
            f"- Reason: {report.recommendation_reason}",
            "",
            "## Reproduction",
            "",
            "From the `backend` directory, with the local embedding model already installed at `EMBEDDING_MODEL_PATH`:",
            "",
            "```powershell",
            "python -m scripts.evaluate_rag_retrieval",
            "```",
            "",
            "The evaluator builds a temporary SQLite database and temporary FAISS generation from the synthetic dataset. It does not call Ollama, download weights, or access the configured application database/index.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {limitation}" for limitation in report.known_limitations)
    if report.failure_code:
        lines.extend(["", f"Evaluation failure code: `{report.failure_code}` (no exception details or paths are included)."])
    return "\n".join(lines) + "\n"


def write_rag_evaluation_reports(
    report: RAGEvaluationReport,
    *,
    json_path: Path,
    markdown_path: Path,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(render_rag_evaluation_markdown(report), encoding="utf-8")