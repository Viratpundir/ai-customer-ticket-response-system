import argparse
from pathlib import Path
import sys

from app.core.config import get_settings
from app.schemas.rag_evaluation import RAGEvaluationDataset
from app.services.embedding_provider import LocalSentenceTransformerProvider
from app.services.rag_evaluation import (
    RAGEvaluationDataError,
    RAGEvaluationUnavailableError,
    load_evaluation_dataset,
    run_isolated_rag_evaluation,
    unavailable_rag_evaluation_report,
    write_rag_evaluation_reports,
)


def _arguments() -> argparse.Namespace:
    backend_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Evaluate local RAG retrieval using a synthetic dataset and temporary storage."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=backend_root / "evaluation" / "rag_retrieval_v1.json",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=backend_root / "evaluation" / "reports" / "rag_retrieval_v1_report.json",
    )
    parser.add_argument(
        "--markdown-report",
        type=Path,
        default=backend_root / "evaluation" / "reports" / "rag_retrieval_v1_report.md",
    )
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    try:
        dataset: RAGEvaluationDataset = load_evaluation_dataset(args.dataset)
    except RAGEvaluationDataError:
        print("Evaluation dataset is invalid or unreadable.", file=sys.stderr)
        return 2

    settings = get_settings()
    provider = LocalSentenceTransformerProvider(
        model_name=settings.embedding_model_name,
        model_revision=settings.embedding_model_revision,
        model_path=settings.embedding_model_path,
        expected_dimension=settings.embedding_expected_dimension,
        device=settings.embedding_device,
    )
    try:
        report = run_isolated_rag_evaluation(dataset, settings, provider)
    except RAGEvaluationUnavailableError as error:
        report = unavailable_rag_evaluation_report(
            dataset,
            settings,
            failure_code=error.failure_code,
        )
    except Exception:
        report = unavailable_rag_evaluation_report(
            dataset,
            settings,
            failure_code="evaluation_failed",
        )

    write_rag_evaluation_reports(
        report,
        json_path=args.json_report,
        markdown_path=args.markdown_report,
    )
    print(
        f"RAG evaluation status: {report.status}; "
        f"recommendation: {report.recommendation_status}."
    )
    print(f"JSON report: {args.json_report}")
    print(f"Markdown report: {args.markdown_report}")
    return 0 if report.status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())