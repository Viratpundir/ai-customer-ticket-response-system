import re

from app.core.config import Settings
from app.schemas.rag import (
    TicketRAGEvidenceExcerpt,
    TicketRAGContextPackage,
    TicketRAGContextSource,
    TicketRAGRetrievalRead,
)
from app.services.ticket_retrieval_query import _clean_text

MAX_CONTEXT_CHUNKS = 6
MAX_CONTEXT_CHUNKS_PER_DOCUMENT = 2
_SPACE_PATTERN = re.compile(r"\s+")


def _safe_filename(filename: str) -> str:
    normalized = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    normalized = "".join(character for character in normalized if character.isprintable())
    normalized = normalized[:255].strip()
    return "" if normalized in {".", ".."} else normalized


def _normalize_excerpt(text: str) -> str:
    return _SPACE_PATTERN.sub(" ", _clean_text(text)).strip()


def _is_duplicate_excerpt(current_text: str, previous_text: str) -> bool:
    current = current_text.casefold()
    previous = previous_text.casefold()
    if current == previous:
        return True
    shorter, longer = sorted((current, previous), key=len)
    return len(shorter) >= 80 and len(shorter) / len(longer) >= 0.8 and shorter in longer


def _find_boundary_overlap(
    earlier_text: str, later_text: str
) -> int:
    earlier_words = earlier_text.split()
    later_words = later_text.split()
    for overlap_size in range(min(len(earlier_words), len(later_words)), 3, -1):
        if [word.casefold() for word in earlier_words[-overlap_size:]] == [
            word.casefold() for word in later_words[:overlap_size]
        ]:
            return overlap_size
    return 0


def _remove_overlap(
    current_text: str,
    previous_text: str,
    *,
    current_chunk_index: int,
    previous_chunk_index: int,
) -> tuple[str, bool]:
    current_words = current_text.split()
    previous_words = previous_text.split()
    if current_chunk_index > previous_chunk_index:
        overlap_size = _find_boundary_overlap(previous_text, current_text)
        if overlap_size:
            return " ".join(current_words[overlap_size:]), True
    elif current_chunk_index < previous_chunk_index:
        overlap_size = _find_boundary_overlap(current_text, previous_text)
        if overlap_size:
            return " ".join(current_words[:-overlap_size]), True
    return current_text, False


def _render_header(source: TicketRAGContextSource) -> str:
    parts = [f"[{source.source_id}] {source.document_filename}"]
    if source.page_number is not None:
        parts.append(f"page {source.page_number}")
    parts.extend(
        (
            f"chunk {source.chunk_index}",
            f"rank {source.rank}",
            f"similarity {source.similarity_score:.6f}",
        )
    )
    return " | ".join(parts)


def _context_assessment(
    retrieval_result: TicketRAGRetrievalRead,
    *,
    has_excerpts: bool,
) -> str:
    if retrieval_result.assessment == "insufficient_evidence":
        return "insufficient_evidence"
    if retrieval_result.assessment == "partial":
        return "partial_evidence"
    if not retrieval_result.results:
        return "no_retrieved_chunks"
    if not has_excerpts:
        return "no_usable_excerpts"
    if (
        not retrieval_result.relevance_assessed
        or retrieval_result.similarity_threshold_met is not True
    ):
        return "unassessed"
    return "available_for_review"


def build_rag_context(
    retrieval_result: TicketRAGRetrievalRead,
    settings: Settings,
) -> TicketRAGContextPackage:
    """Build a bounded evidence package from validated retrieval results.

    This function only formats and attributes existing results. It does not
    retrieve, persist, construct prompts, or assess factual consistency.
    """
    max_context_chars = settings.rag_context_max_chars
    candidate_limit = settings.rag_retrieval_candidate_limit
    candidates = retrieval_result.results[:candidate_limit]
    candidate_limit_reached = len(retrieval_result.results) > candidate_limit

    context_text = ""
    sources: list[TicketRAGContextSource] = []
    excerpts: list[TicketRAGEvidenceExcerpt] = []
    truncated_source_ids: list[str] = []
    omitted_source_ids: list[str] = []
    included_by_document: dict[int, int] = {}
    included_texts: list[tuple[TicketRAGContextSource, str]] = []
    context_truncated = False

    for source_number, result in enumerate(candidates, start=1):
        source_id = f"S{source_number}"
        filename = _safe_filename(result.document_filename)
        text = _normalize_excerpt(result.chunk_text)
        if not filename:
            omitted_source_ids.append(source_id)
            continue
        score = min(1.0, max(-1.0, result.similarity_score))
        source = TicketRAGContextSource(
            source_id=source_id,
            chunk_id=result.chunk_id,
            document_id=result.document_id,
            document_filename=filename,
            page_number=result.page_number,
            chunk_index=result.chunk_index,
            rank=result.rank,
            similarity_score=score,
            included_in_prompt=False,
        )

        if not filename or not text:
            sources.append(source)
            omitted_source_ids.append(source_id)
            continue

        duplicate_source = next(
            (
                previous_source
                for previous_source, previous_text in included_texts
                if _is_duplicate_excerpt(text, previous_text)
            ),
            None,
        )
        if duplicate_source is not None:
            source.duplicate_of = duplicate_source.source_id
            sources.append(source)
            omitted_source_ids.append(source_id)
            continue

        if len(excerpts) >= MAX_CONTEXT_CHUNKS:
            sources.append(source)
            omitted_source_ids.append(source_id)
            continue
        if included_by_document.get(result.document_id, 0) >= MAX_CONTEXT_CHUNKS_PER_DOCUMENT:
            sources.append(source)
            omitted_source_ids.append(source_id)
            continue

        overlap_trimmed = False
        for previous_source, previous_text in included_texts:
            if previous_source.document_id != result.document_id:
                continue
            text, overlap_trimmed = _remove_overlap(
                text,
                previous_text,
                current_chunk_index=result.chunk_index,
                previous_chunk_index=previous_source.chunk_index,
            )
            if overlap_trimmed:
                break
        if not text:
            source.duplicate_of = next(
                (
                    previous_source.source_id
                    for previous_source, _ in included_texts
                    if previous_source.document_id == result.document_id
                ),
                None,
            )
            sources.append(source)
            omitted_source_ids.append(source_id)
            continue

        header = _render_header(source)
        separator = "\n\n" if context_text else ""
        available = max_context_chars - len(context_text) - len(separator)
        full_entry = f"{header}\n{text}"
        is_truncated = len(full_entry) > available
        if is_truncated:
            text_capacity = available - len(header) - 1
            if text_capacity <= 0:
                sources.append(source)
                omitted_source_ids.append(source_id)
                context_truncated = True
                continue
            if text_capacity >= 4:
                excerpt_text = f"{text[: text_capacity - 3].rstrip()}..."
            else:
                excerpt_text = text[:text_capacity]
            context_truncated = True
            truncated_source_ids.append(source_id)
        else:
            excerpt_text = text

        entry = f"{header}\n{excerpt_text}"
        context_text = f"{context_text}{separator}{entry}"
        source.included_in_prompt = True
        sources.append(source)
        excerpts.append(
            TicketRAGEvidenceExcerpt(
                source_id=source_id,
                text=excerpt_text,
                truncated=is_truncated,
                overlap_trimmed=overlap_trimmed,
                original_char_count=len(result.chunk_text),
                included_char_count=len(excerpt_text),
            )
        )
        included_by_document[result.document_id] = (
            included_by_document.get(result.document_id, 0) + 1
        )
        included_texts.append((source, text))

    return TicketRAGContextPackage(
        context_text=context_text,
        excerpts=excerpts,
        sources=sources,
        retrieval_assessment=retrieval_result.assessment,
        evidence_assessment=_context_assessment(
            retrieval_result, has_excerpts=bool(excerpts)
        ),
        relevance_assessed=retrieval_result.relevance_assessed,
        similarity_threshold_met=retrieval_result.similarity_threshold_met,
        max_context_chars=max_context_chars,
        total_context_length=len(context_text),
        truncation_occurred=context_truncated,
        truncated_source_ids=truncated_source_ids,
        omitted_source_ids=omitted_source_ids,
        candidate_limit_reached=candidate_limit_reached,
    )