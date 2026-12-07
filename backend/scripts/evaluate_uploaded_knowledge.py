import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from app.schemas.rag_evaluation import (
    RAGEvaluationCase,
    RAGEvaluationDataset,
    RAGEvaluationDocument,
    RAGEvaluationHit,
)
from app.services.rag_evaluation import build_rag_evaluation_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only retrieval evaluation against the running local knowledge API."
    )
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/api")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "evaluation"
        / "uploaded_knowledge_relevance_v1.json",
    )
    parser.add_argument("--json-report", type=Path, required=True)
    args = parser.parse_args()
    if not args.api_base.startswith(("http://127.0.0.1:", "http://localhost:")):
        parser.error("Evaluation must use a local loopback API.")

    def api(path: str, payload: dict[str, object] | None = None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            args.api_base.rstrip("/") + path,
            data=body,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
        )
        with urlopen(request, timeout=120) as response:
            return json.load(response)

    specification = json.loads(args.dataset.read_text(encoding="utf-8"))
    configuration = api("/knowledge/search/config")
    status = api("/knowledge/index/status")
    if not status["available"] or not status["compatible"]:
        raise RuntimeError("An available, compatible index is required.")
    documents = []
    source_keys: dict[int, str] = {}
    for document in api("/knowledge/documents"):
        if document["processing_status"] != "processed":
            raise RuntimeError("All evaluation documents must be processed.")
        key = Path(document["original_filename"]).stem
        chunks = api(f"/knowledge/documents/{document['id']}/chunks")["chunks"]
        documents.append(
            RAGEvaluationDocument(
                document_key=key,
                filename=document["original_filename"],
                file_type=document["file_type"],
                chunks=[
                    {
                        "source_key": f"{key}:{chunk['chunk_index']}",
                        "chunk_index": chunk["chunk_index"],
                        "page_number": chunk["page_number"],
                        "text": chunk["chunk_text"],
                    }
                    for chunk in chunks
                ],
            )
        )
        source_keys.update(
            {chunk["id"]: f"{key}:{chunk['chunk_index']}" for chunk in chunks}
        )
    dataset = RAGEvaluationDataset(
        dataset_version=specification["dataset_version"],
        dataset_kind="synthetic",
        description=specification["description"],
        documents=documents,
        cases=[RAGEvaluationCase.model_validate(case) for case in specification["cases"]],
    )
    ranked_results = {}
    for case in dataset.cases:
        response = api(
            "/knowledge/search/text",
            {"query": case.query, "top_k": configuration["max_top_k"]},
        )
        if "raw_candidates" in response:
            candidates = response["raw_candidates"]
        elif configuration["similarity_threshold"] is None:
            candidates = response["results"]
        else:
            raise RuntimeError("Raw candidates are required to evaluate a filtered API.")
        ranked_results[case.case_id] = [
            RAGEvaluationHit(
                source_key=source_keys[hit["chunk_id"]],
                similarity_score=hit["similarity_score"],
            )
            for hit in candidates
        ]
    final_status = api("/knowledge/index/status")
    if final_status != status:
        raise RuntimeError("Index changed during evaluation; discard these measurements.")
    report = build_rag_evaluation_report(
        dataset,
        ranked_results,
        evaluation_configuration={
            "api_configuration": configuration,
            "candidate_top_k": configuration["max_top_k"],
            "labels": "Diagnostic topic-level labels; unsupported precise policy requests require abstention.",
        },
        embedding_configuration=api("/embeddings/health"),
        faiss_generation_id=status["generation_id"],
    )
    args.json_report.parent.mkdir(parents=True, exist_ok=True)
    args.json_report.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(f"Cases: {len(dataset.cases)}; recommendation: {report.recommendation_status}")
    print(report.recommendation_reason)
    for case in report.per_case_results:
        top = case.retrieved[0] if case.retrieved else None
        print(
            f"{case.case_id}: "
            f"{top.source_key if top else 'none'} "
            f"{top.similarity_score if top else 'n/a'}"
        )
    print(f"Report: {args.json_report}")


if __name__ == "__main__":
    main()
