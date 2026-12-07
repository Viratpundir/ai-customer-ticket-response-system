from hashlib import sha256
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.schemas.rag import RAGExecutionMode
from app.services.document_text import DocumentTextError, chunk_pages, extract_document_text, normalize_text
from app.services.embedding_provider import EmbeddingProvider
from app.services.knowledge_documents import UnsafeStoragePathError, managed_document_path
from app.services.vector_index import get_index_status

DEMO_THRESHOLD = 0.622269
DEMO_EMBEDDING_ARTIFACT = "cb80bcc290cd60371d7422a68674a053497289544f3ac87c673d7b20bedea2f8"
_SAMPLES = Path(__file__).resolve().parents[3] / "sample_knowledge"
DEMO_DOCUMENTS = {
    "evaluated_baseline/account_escalation.md": "041f62dbe4773f3bebe8a95f606ceb906d5df3475138f915824dfce3572300da",
    "evaluated_baseline/billing_and_payments.md": "fe3a770324f2e2c0e7189e6318937a2be4139b56eef17b2a008cc51a9f6b55e8",
    "evaluated_baseline/password_recovery.md": "d90ca4d9e8167643814ac5ba850934b2bca6c440522049aabd262bc0b6184e89",
    "evaluated_baseline/refund_policy.md": "14ecfcfbd04879e7d06c57a228603c9842e021aea0a46f90be8bab83083aa59d",
    "evaluated_baseline/vpn_troubleshooting.md": "f7a0bfbeb0d82a4deff6dcfcaf164b7e09d694abefd4282d9cea9d4b69cbedf2",
    "mfa_device_recovery.md": "058a87748a8ec29434924caef7f49962960b9d46bc343ca262c2a45da57be632",
    "vpn_diagnostic_comparison.md": "c1a91a10955ad4bb9c73e9e832ac3849768fb16d4e60af364a01e07bbb9d7538",
    "payment_reconciliation_evidence.md": "1889b41ca7c76335e59d072cd706fce2dc71fe8c1f438950fa5429306db5e145",
    "cancellation_state_review.md": "c5b936508d584a8e90dd5f381a313ae2c5a3154cc2ffe7279aa456e022883e42",
    "escalation_ownership_handoff.md": "777693ad18ddf7e1ab42fa2bf72b1287017aeeb9b8e7aae3ffe097321ea2715a",
}
DEMO_CORPUS_SHA256 = sha256(
    json.dumps(DEMO_DOCUMENTS, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


class RAGDemoError(RuntimeError):
    pass


def execution_mode(settings: Settings) -> RAGExecutionMode:
    if not settings.rag_demo_mode_enabled:
        return RAGExecutionMode(mode="standard", ollama_model=settings.ollama_model)
    return RAGExecutionMode(
        mode="synthetic_demo", profile=settings.rag_demo_profile,
        ollama_model=settings.ollama_model, corpus_sha256=DEMO_CORPUS_SHA256,
        notice="Synthetic demonstration only. Uncalibrated outside the evaluated corpus; human review required.",
    )


def retrieval_threshold(settings: Settings) -> float | None:
    return DEMO_THRESHOLD if settings.rag_demo_mode_enabled else settings.rag_retrieval_min_similarity


def _validate_demo_corpus(session: Session, settings: Settings) -> None:
    if not settings.rag_demo_mode_enabled:
        return
    expected_names = {Path(name).name for name in DEMO_DOCUMENTS}
    documents = session.scalars(select(KnowledgeDocument)).all()
    if len(documents) != 10 or {doc.original_filename for doc in documents} != expected_names:
        raise RAGDemoError("Demo requires exactly the ten evaluated synthetic guides; corpus mismatch.")
    by_name = {doc.original_filename: doc for doc in documents}
    for relative, expected_hash in DEMO_DOCUMENTS.items():
        path = _SAMPLES / relative
        if sha256(normalize_text(path.read_text(encoding="utf-8-sig")).encode()).hexdigest() != expected_hash:
            raise RAGDemoError("Maintained demo guide changed; re-evaluation is required.")
        document = by_name[path.name]
        stored = managed_document_path(settings.knowledge_storage_dir, document.storage_path)
        if (
            document.processing_status != "processed"
            or sha256(stored.read_bytes()).hexdigest() != document.sha256_hash
            or sha256(normalize_text(stored.read_text(encoding="utf-8-sig")).encode()).hexdigest() != expected_hash
        ):
            raise RAGDemoError("Demo document is unavailable, unprocessed or differs from the evaluated guide.")
        expected = chunk_pages(extract_document_text(path, "md"), chunk_size_tokens=500, overlap_tokens=80)
        actual = session.scalars(select(DocumentChunk).where(
            DocumentChunk.document_id == document.id
        ).order_by(DocumentChunk.chunk_index)).all()
        if [(c.chunk_index, c.chunk_text, c.page_number) for c in actual] != [
            (c.chunk_index, c.chunk_text, c.page_number) for c in expected
        ]:
            raise RAGDemoError("Demo chunks differ from the evaluated corpus; processing/re-evaluation required.")


def validate_demo_corpus(session: Session, settings: Settings) -> None:
    try:
        _validate_demo_corpus(session, settings)
    except (OSError, UnicodeError, UnsafeStoragePathError, DocumentTextError) as error:
        raise RAGDemoError("Demo corpus files are missing, changed or outside isolated storage; reprepare the evaluated corpus.") from error


def validate_demo_runtime(session: Session, settings: Settings, provider: EmbeddingProvider) -> None:
    validate_demo_corpus(session, settings)
    if provider.dimension != 384 or provider.artifact_fingerprint != DEMO_EMBEDDING_ARTIFACT:
        raise RAGDemoError("Demo embedding artifact differs from the evaluated local MiniLM model; re-evaluation required.")
    index = get_index_status(settings.faiss_index_dir, 384)
    if not index["available"] or not index["compatible"] or index["vector_count"] != 15:
        raise RAGDemoError("Demo requires its own compatible evaluated FAISS CPU index with 15 vectors.")
