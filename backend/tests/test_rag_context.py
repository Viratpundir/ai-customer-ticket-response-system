from copy import deepcopy

import pytest

from app.core.config import Settings
from app.schemas.rag import (
    TicketRAGRetrievedSource,
    TicketRAGRetrievalRead,
)
from app.services.rag_context import build_rag_context


def make_source(
    rank: int,
    *,
    document_id: int | None = None,
    chunk_index: int | None = None,
    filename: str | None = None,
    text: str | None = None,
    score: float | None = None,
) -> TicketRAGRetrievedSource:
    return TicketRAGRetrievedSource(
        chunk_id=rank + 100,
        document_id=document_id if document_id is not None else rank,
        document_filename=filename or f"guide-{rank}.md",
        page_number=rank,
        chunk_index=chunk_index if chunk_index is not None else rank - 1,
        chunk_text=text or f"Evidence excerpt number {rank} with technical detail.",
        rank=rank,
        similarity_score=score if score is not None else 0.9 - rank / 100,
        embedding_version_id=rank + 200,
        faiss_generation_id="generation-abc",
    )


def make_retrieval(
    sources: list[TicketRAGRetrievedSource],
    *,
    assessment: str = "results_available",
    relevance_assessed: bool = True,
    similarity_threshold_met: bool | None = True,
) -> TicketRAGRetrievalRead:
    return TicketRAGRetrievalRead(
        assessment=assessment,
        results=sources,
        top_k=5,
        candidate_limit=50,
        faiss_generation_id="generation-abc",
        relevance_assessed=relevance_assessed,
        similarity_threshold_met=similarity_threshold_met,
    )


def make_settings(max_chars: int = 6000) -> Settings:
    return Settings(rag_context_max_chars=max_chars)


def test_context_preserves_order_and_assigns_stable_source_identifiers() -> None:
    retrieval = make_retrieval([make_source(1), make_source(2), make_source(3)])

    context = build_rag_context(retrieval, make_settings())

    assert [excerpt.source_id for excerpt in context.excerpts] == ["S1", "S2", "S3"]
    assert [source.rank for source in context.sources] == [1, 2, 3]
    assert context.context_text.index("[S1]") < context.context_text.index("[S2]")
    assert context.context_text.index("[S2]") < context.context_text.index("[S3]")
    assert all(source.included_in_prompt for source in context.sources)


def test_context_source_mapping_matches_database_source_fields() -> None:
    retrieval = make_retrieval(
        [
            make_source(
                1,
                document_id=41,
                chunk_index=7,
                filename="operator-guide.pdf",
                score=0.876543,
            )
        ]
    )

    context = build_rag_context(retrieval, make_settings())
    source = context.sources[0]

    assert source.source_id == "S1"
    assert source.chunk_id == 101
    assert source.document_id == 41
    assert source.document_filename == "operator-guide.pdf"
    assert source.page_number == 1
    assert source.chunk_index == 7
    assert source.rank == 1
    assert source.similarity_score == pytest.approx(0.876543)
    assert source.included_in_prompt is True


def test_context_maximum_character_limit_and_truncation_metadata() -> None:
    long_text = "Network timeout troubleshooting detail. " * 100
    retrieval = make_retrieval([make_source(1, text=long_text), make_source(2)])
    settings = make_settings(220)

    context = build_rag_context(retrieval, settings)

    assert context.total_context_length == len(context.context_text)
    assert context.total_context_length <= 220
    assert context.truncation_occurred is True
    assert context.truncated_source_ids == ["S1"]
    assert context.excerpts[0].truncated is True
    assert context.sources[0].included_in_prompt is True
    assert "[S1]" in context.context_text
    assert [source.source_id for source in context.sources] == ["S1", "S2"]
    assert context.sources[1].included_in_prompt is False
    assert context.omitted_source_ids == ["S2"]


def test_context_limits_chunks_and_preserves_mapping_for_excluded_results() -> None:
    retrieval = make_retrieval([make_source(rank) for rank in range(1, 9)])

    context = build_rag_context(retrieval, make_settings())

    assert len(context.excerpts) == 6
    assert len(context.sources) == 8
    assert [source.source_id for source in context.sources] == [
        f"S{rank}" for rank in range(1, 9)
    ]
    assert all(source.included_in_prompt for source in context.sources[:6])
    assert all(not source.included_in_prompt for source in context.sources[6:])
    assert context.omitted_source_ids == ["S7", "S8"]


def test_context_limits_two_chunks_per_document_without_reordering() -> None:
    retrieval = make_retrieval(
        [
            make_source(1, document_id=5, chunk_index=0),
            make_source(2, document_id=5, chunk_index=1),
            make_source(3, document_id=5, chunk_index=2),
            make_source(4, document_id=6, chunk_index=0),
        ]
    )

    context = build_rag_context(retrieval, make_settings())

    assert [excerpt.source_id for excerpt in context.excerpts] == ["S1", "S2", "S4"]
    assert context.sources[2].included_in_prompt is False
    assert context.sources[3].included_in_prompt is True
    assert context.omitted_source_ids == ["S3"]


def test_unicode_truncation_keeps_valid_utf8_and_respects_character_limit() -> None:
    unicode_text = ("Café reconnects 🧑‍💻 network. " * 50)
    context = build_rag_context(
        make_retrieval([make_source(1, text=unicode_text)]), make_settings(180)
    )

    encoded = context.context_text.encode("utf-8")

    assert encoded.decode("utf-8") == context.context_text
    assert len(context.context_text) <= 180
    assert context.excerpts[0].truncated is True
    assert "🧑" in context.context_text


def test_empty_retrieval_is_reported_without_inventing_evidence() -> None:
    retrieval = make_retrieval(
        [], assessment="no_indexed_knowledge", relevance_assessed=False,
        similarity_threshold_met=None,
    )

    context = build_rag_context(retrieval, make_settings())

    assert context.context_text == ""
    assert context.excerpts == []
    assert context.sources == []
    assert context.retrieval_assessment == "no_indexed_knowledge"
    assert context.evidence_assessment == "no_retrieved_chunks"
    assert context.relevance_assessed is False


def test_all_filtered_excerpts_are_reported_as_unusable() -> None:
    retrieval = make_retrieval(
        [make_source(1, text=r"C:\Users\private\local-secret.txt")]
    )

    context = build_rag_context(retrieval, make_settings())

    assert context.context_text == ""
    assert context.evidence_assessment == "no_usable_excerpts"
    assert context.sources[0].included_in_prompt is False
    assert context.omitted_source_ids == ["S1"]


def test_insufficient_evidence_is_inherited_and_never_upgraded() -> None:
    retrieval = make_retrieval(
        [make_source(1)],
        assessment="insufficient_evidence",
        relevance_assessed=True,
        similarity_threshold_met=False,
    )

    context = build_rag_context(retrieval, make_settings())

    assert context.retrieval_assessment == "insufficient_evidence"
    assert context.evidence_assessment == "insufficient_evidence"
    assert context.similarity_threshold_met is False


def test_partial_evidence_assessment_is_preserved() -> None:
    retrieval = make_retrieval(
        [make_source(1)],
        assessment="partial",
        relevance_assessed=True,
        similarity_threshold_met=True,
    )

    context = build_rag_context(retrieval, make_settings())

    assert context.retrieval_assessment == "partial"
    assert context.evidence_assessment == "partial_evidence"


def test_context_uses_accepted_results_not_raw_rejected_candidates() -> None:
    accepted = make_source(1, text="Accepted retrieval evidence.")
    rejected = make_source(2, text="Below-threshold evidence must not enter context.")
    retrieval = make_retrieval([accepted])
    retrieval.raw_candidates = [accepted, rejected]

    context = build_rag_context(retrieval, make_settings())

    assert [source.chunk_id for source in context.sources] == [accepted.chunk_id]
    assert "Below-threshold" not in context.context_text


def test_unassessed_retrieval_remains_unassessed_after_context_creation() -> None:
    retrieval = make_retrieval(
        [make_source(1)], relevance_assessed=False, similarity_threshold_met=None
    )

    context = build_rag_context(retrieval, make_settings())

    assert context.evidence_assessment == "unassessed"
    assert context.relevance_assessed is False
    assert context.similarity_threshold_met is None


def test_duplicate_excerpts_are_deduplicated_with_explicit_source_mapping() -> None:
    text = "The client reports DNS lookup timeout after reconnect."
    retrieval = make_retrieval(
        [make_source(1, text=text), make_source(2, text=f"  {text}  ")]
    )

    context = build_rag_context(retrieval, make_settings())

    assert len(context.excerpts) == 1
    assert context.sources[0].included_in_prompt is True
    assert context.sources[1].included_in_prompt is False
    assert context.sources[1].duplicate_of == "S1"
    assert context.omitted_source_ids == ["S2"]


def test_overlapping_excerpts_trim_repeated_boundary_and_keep_both_sources() -> None:
    retrieval = make_retrieval(
        [
            make_source(
                1,
                document_id=2,
                chunk_index=0,
                text="alpha beta gamma delta epsilon zeta eta",
            ),
            make_source(
                2,
                document_id=2,
                chunk_index=1,
                text="delta epsilon zeta eta theta iota kappa",
            ),
        ]
    )

    context = build_rag_context(retrieval, make_settings())

    assert context.excerpts[1].overlap_trimmed is True
    assert context.excerpts[1].text == "theta iota kappa"
    assert context.sources[1].included_in_prompt is True


def test_context_truncation_preserves_source_record_and_identifier() -> None:
    retrieval = make_retrieval([make_source(1, text="Useful evidence. " * 100)])

    context = build_rag_context(retrieval, make_settings(170))

    source = context.sources[0]
    assert source.source_id == "S1"
    assert source.included_in_prompt is True
    assert context.excerpts[0].source_id == source.source_id
    assert f"[{source.source_id}]" in context.context_text
    assert source.chunk_id == 101
    assert context.truncated_source_ids == ["S1"]


def test_context_uses_safe_filename_and_excludes_storage_paths() -> None:
    retrieval = make_retrieval(
        [make_source(1, filename=r"C:\private\knowledge\guide.pdf")]
    )

    context = build_rag_context(retrieval, make_settings())

    assert context.sources[0].document_filename == "guide.pdf"
    assert "C:\\private" not in context.context_text
    assert "/private/knowledge" not in context.context_text
    assert not hasattr(context.sources[0], "storage_path")


def test_detectable_secrets_in_retrieved_text_are_redacted() -> None:
    retrieval = make_retrieval(
        [
            make_source(
                1,
                text=(
                    "Login fails. Password: open-sesame; verification code 123456. "
                    "Bearer eyJhbGciOi.test-token"
                ),
            )
        ]
    )

    context = build_rag_context(retrieval, make_settings())

    assert "open-sesame" not in context.context_text
    assert "123456" not in context.context_text
    assert "test-token" not in context.context_text
    assert "[REDACTED]" in context.context_text


def test_context_construction_does_not_mutate_retrieval_results() -> None:
    retrieval = make_retrieval([make_source(1)])
    before = deepcopy(retrieval.model_dump())

    context = build_rag_context(retrieval, make_settings())

    assert context.sources
    assert retrieval.model_dump() == before