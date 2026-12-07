import json
from collections.abc import Sequence
from hashlib import sha256
import math
from pathlib import Path
import re

import pytest
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.init_db import initialize_database
from app.db.session import create_database_engine, create_session_factory
from app.models.knowledge_document import KnowledgeDocument
from app.models.ticket import Ticket
from app.schemas.rag_evaluation import (
    RAGEvaluationDataset,
    RAGEvaluationHit,
)
from app.services.rag_evaluation import (
    RAGEvaluationDataError,
    build_rag_evaluation_report,
    compare_similarity_thresholds,
    load_evaluation_dataset,
    render_rag_evaluation_markdown,
    run_isolated_rag_evaluation,
    write_rag_evaluation_reports,
)


def small_dataset() -> RAGEvaluationDataset:
    return RAGEvaluationDataset.model_validate(
        {
            "dataset_version": "test-v1",
            "dataset_kind": "synthetic",
            "description": "Synthetic metric test cases.",
            "k_values": [1, 3, 5],
            "documents": [
                {
                    "document_key": "guide",
                    "filename": "guide.md",
                    "file_type": "md",
                    "chunks": [
                        {"source_key": "guide:0", "chunk_index": 0, "text": "relevant source one"},
                        {"source_key": "guide:1", "chunk_index": 1, "text": "relevant source two"},
                    ],
                },
                {
                    "document_key": "decoy",
                    "filename": "decoy.txt",
                    "file_type": "txt",
                    "chunks": [
                        {"source_key": "decoy:0", "chunk_index": 0, "text": "similar but incorrect source"}
                    ],
                },
            ],
            "cases": [
                {
                    "case_id": "answerable",
                    "category": "technical_issue",
                    "query": "Need a supported troubleshooting step.",
                    "expected_source_keys": ["guide:0", "guide:1"],
                },
                {
                    "case_id": "no-evidence",
                    "category": "general_inquiry",
                    "query": "Question outside the knowledge base.",
                    "expected_source_keys": [],
                },
            ],
        }
    )


def report_for(ranked_results):
    dataset = small_dataset()
    return build_rag_evaluation_report(
        dataset,
        ranked_results,
        evaluation_configuration={"retrieval_top_k": 5},
        embedding_configuration={"model_name": "test/deterministic"},
        faiss_generation_id="generation-test",
    )


def test_precision_recall_hit_rate_mrr_and_no_evidence_definitions() -> None:
    report = report_for(
        {
            "answerable": [
                RAGEvaluationHit(source_key="guide:0", similarity_score=0.9),
                RAGEvaluationHit(source_key="decoy:0", similarity_score=0.8),
                RAGEvaluationHit(source_key="guide:1", similarity_score=0.7),
            ],
            "no-evidence": [
                RAGEvaluationHit(source_key="decoy:0", similarity_score=0.4)
            ],
        }
    )

    at_one, at_three = report.metrics_by_k[:2]
    assert at_one.precision_at_k == 0.5
    assert at_one.recall_at_k == 0.5
    assert at_one.recall_defined_query_count == 1
    assert at_one.hit_rate_at_k == 0.5
    assert at_one.mean_reciprocal_rank_at_k == 0.5
    assert at_one.no_evidence_false_positive_rate == 1.0
    assert at_three.precision_at_k == pytest.approx(1 / 3)
    assert at_three.recall_at_k == 1.0
    assert at_three.hit_rate_at_k == 0.5
    assert report.no_evidence_case_count == 1


def test_no_relevant_queries_have_undefined_recall_but_zero_hit_and_mrr() -> None:
    dataset = small_dataset().model_copy(
        update={
            "cases": [
                small_dataset().cases[1].model_copy(deep=True),
            ]
        }
    )
    report = build_rag_evaluation_report(
        dataset,
        {"no-evidence": [RAGEvaluationHit(source_key="decoy:0", similarity_score=0.6)]},
        evaluation_configuration={},
        embedding_configuration={},
        faiss_generation_id=None,
    )

    assert report.metrics_by_k[0].recall_at_k is None
    assert report.metrics_by_k[0].recall_defined_query_count == 0
    assert report.metrics_by_k[0].hit_rate_at_k == 0.0
    assert report.metrics_by_k[0].mean_reciprocal_rank_at_k == 0.0


def test_duplicate_retrieved_chunks_are_counted_once_in_original_rank_order() -> None:
    report = report_for(
        {
            "answerable": [
                RAGEvaluationHit(source_key="guide:0", similarity_score=0.9),
                RAGEvaluationHit(source_key="guide:0", similarity_score=0.89),
                RAGEvaluationHit(source_key="guide:1", similarity_score=0.7),
            ],
            "no-evidence": [],
        }
    )

    answerable = next(case for case in report.per_case_results if case.case_id == "answerable")
    assert [hit.source_key for hit in answerable.retrieved] == ["guide:0", "guide:1"]
    at_one = next(metric for metric in report.metrics_by_k if metric.k == 1)
    assert at_one.precision_at_k == 0.5
    assert at_one.recall_at_k == 0.5


def test_multiple_relevant_chunks_contribute_to_recall_at_k() -> None:
    report = report_for(
        {
            "answerable": [
                RAGEvaluationHit(source_key="decoy:0", similarity_score=0.95),
                RAGEvaluationHit(source_key="guide:0", similarity_score=0.9),
                RAGEvaluationHit(source_key="guide:1", similarity_score=0.8),
            ],
            "no-evidence": [],
        }
    )

    at_one = next(metric for metric in report.metrics_by_k if metric.k == 1)
    at_three = next(metric for metric in report.metrics_by_k if metric.k == 3)
    assert at_one.recall_at_k == 0.0
    assert at_three.recall_at_k == 1.0


def test_similarity_threshold_is_inclusive_and_reports_false_positives() -> None:
    report = report_for(
        {
            "answerable": [RAGEvaluationHit(source_key="guide:0", similarity_score=0.7)],
            "no-evidence": [RAGEvaluationHit(source_key="decoy:0", similarity_score=0.4)],
        }
    )
    comparisons = compare_similarity_thresholds(
        small_dataset(),
        {
            "answerable": [RAGEvaluationHit(source_key="guide:0", similarity_score=0.7)],
            "no-evidence": [RAGEvaluationHit(source_key="decoy:0", similarity_score=0.4)],
        },
    )
    at_boundary = next(row for row in comparisons if row.threshold == 0.4)
    between = next(row for row in comparisons if row.threshold == 0.55)

    assert at_boundary.irrelevant_evidence_accepted == 1
    assert at_boundary.no_evidence_queries_incorrectly_accepted == 1
    assert at_boundary.false_positive_rate == 1.0
    assert between.relevant_evidence_accepted == 1
    assert between.relevant_evidence_rejected == 1
    assert between.no_evidence_queries_incorrectly_accepted == 0
    assert between.evidence_coverage == 0.5
    assert report.recommended_threshold is None
    assert report.recommendation_status == "provisional"


def test_incomplete_or_unknown_ranked_results_are_rejected() -> None:
    dataset = small_dataset()
    with pytest.raises(RAGEvaluationDataError, match="exactly one entry"):
        build_rag_evaluation_report(
            dataset,
            {"answerable": []},
            evaluation_configuration={},
            embedding_configuration={},
            faiss_generation_id=None,
        )

    with pytest.raises(RAGEvaluationDataError, match="unknown source key"):
        report_for(
            {
                "answerable": [
                    RAGEvaluationHit(source_key="guide:0", similarity_score=0.9),
                    RAGEvaluationHit(source_key="guide:1", similarity_score=0.8),
                ],
                "no-evidence": [
                    RAGEvaluationHit(source_key="unknown:0", similarity_score=0.4)
                ],
            }
        )


def test_invalid_dataset_labels_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown source key"):
        RAGEvaluationDataset.model_validate(
            {
                "dataset_version": "bad-v1",
                "dataset_kind": "synthetic",
                "description": "invalid label fixture",
                "documents": [
                    {
                        "document_key": "doc",
                        "filename": "doc.md",
                        "file_type": "md",
                        "chunks": [
                            {"source_key": "doc:0", "chunk_index": 0, "text": "text"}
                        ],
                    }
                ],
                "cases": [
                    {
                        "case_id": "bad-case",
                        "category": "technical_issue",
                        "query": "query",
                        "expected_source_keys": ["missing:0"],
                    }
                ],
            }
        )


def test_report_serialization_is_deterministic_and_omits_paths_and_queries(tmp_path) -> None:
    ranked_results = {
        "answerable": [RAGEvaluationHit(source_key="guide:0", similarity_score=0.7)],
        "no-evidence": [RAGEvaluationHit(source_key="decoy:0", similarity_score=0.4)],
    }
    first = report_for(ranked_results)
    second = report_for(ranked_results)

    assert first.model_dump_json() == second.model_dump_json()
    json_path = tmp_path / "report.json"
    markdown_path = tmp_path / "report.md"
    write_rag_evaluation_reports(first, json_path=json_path, markdown_path=markdown_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")

    assert payload["dataset_version"] == "test-v1"
    assert payload["threshold_comparisons"]
    assert payload["evaluation_configuration"]["metric_definitions"]["recall_at_k"].startswith(
        "macro mean over answerable queries"
    )
    assert payload["evaluation_configuration"]["threshold_recommendation_policy"][
        "required_dataset_kind"
    ] == "production_curated"
    assert "No-evidence false-positive rate" not in markdown or "false-positive" in markdown.lower()
    assert "Threshold Sweep" in markdown
    assert "private/storage" not in markdown
    assert "Question outside the knowledge base" not in markdown


class DeterministicEmbeddingProvider:
    model_name = "test/token-hash-384"
    model_revision = "deterministic-v1"
    artifact_fingerprint = sha256(b"deterministic-eval-provider-v1").hexdigest()
    dimension = 384
    max_input_tokens = 256

    def embed_chunks(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        window_overlap_tokens: int,
    ) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in re.findall(r"[a-z0-9]+", text.casefold()):
                digest = sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimension
                vector[index] += 1.0 if digest[4] & 1 else -1.0
            magnitude = math.sqrt(sum(component * component for component in vector))
            vectors.append(
                [component / magnitude for component in vector]
                if magnitude
                else [1.0] + [0.0] * (self.dimension - 1)
            )
        return vectors


def test_isolated_evaluation_uses_temporary_db_and_real_faiss(tmp_path) -> None:
    dataset_path = Path(__file__).parents[1] / "evaluation" / "rag_retrieval_v1.json"
    dataset = load_evaluation_dataset(dataset_path)
    original_database = tmp_path / "untouched.db"
    settings = Settings(
        database_url=f"sqlite:///{original_database}",
        faiss_index_dir=tmp_path / "production-faiss-untouched",
        knowledge_storage_dir=tmp_path / "production-knowledge-untouched",
        rag_retrieval_min_similarity=None,
    )
    original_engine = create_database_engine(settings.database_url)
    initialize_database(original_engine)
    original_factory = create_session_factory(original_engine)
    with original_factory() as session:
        session.add(
            Ticket(
                ticket_number="TKT-SENTINEL-EVAL",
                customer_name="Synthetic Sentinel",
                subject="Must remain unchanged",
                description="Evaluation must not use this record.",
                category="general_inquiry",
                priority="low",
                status="open",
            )
        )
        session.commit()

    report = run_isolated_rag_evaluation(
        dataset,
        settings,
        DeterministicEmbeddingProvider(),
    )

    with original_factory() as session:
        assert session.scalar(select(func.count()).select_from(Ticket)) == 1
        assert session.scalar(select(func.count()).select_from(KnowledgeDocument)) == 0
    original_engine.dispose()
    assert report.status == "completed"
    assert report.faiss_generation_id
    assert report.metrics_by_k and {item.k for item in report.metrics_by_k} == {1, 3, 5}
    assert report.recommended_threshold is None
    assert report.recommendation_status == "provisional"