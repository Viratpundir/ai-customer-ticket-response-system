import codecs
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

_READ_SIZE = 64 * 1024
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class DocumentTextError(Exception):
    pass


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int | None
    text: str


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    chunk_text: str
    page_number: int | None
    token_count: int


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    normalized_lines: list[str] = []
    in_code_fence = False

    for line in text.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence
            normalized_lines.append(line.rstrip())
        elif in_code_fence:
            normalized_lines.append(line.rstrip())
        else:
            normalized_lines.append(re.sub(r"[\t ]+", " ", line).strip())

    normalized = "\n".join(normalized_lines)
    normalized = re.sub(r"\n[\t ]*\n(?:[\t ]*\n)+", "\n\n", normalized)
    return normalized.strip()


def _read_utf8_text(path: Path) -> str:
    decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
    pieces: list[str] = []
    try:
        with path.open("rb") as source:
            while chunk := source.read(_READ_SIZE):
                pieces.append(decoder.decode(chunk, final=False))
            pieces.append(decoder.decode(b"", final=True))
    except UnicodeDecodeError as error:
        raise DocumentTextError("Text document is not valid UTF-8.") from error
    except OSError as error:
        raise DocumentTextError("The document file could not be read.") from error
    return "".join(pieces)


def _extract_pdf(path: Path) -> list[ExtractedPage]:
    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentTextError("Encrypted PDFs are not supported.")

        pages = [
            ExtractedPage(page_number=index, text=normalize_text(page.extract_text() or ""))
            for index, page in enumerate(reader.pages, start=1)
        ]
    except DocumentTextError:
        raise
    except Exception as error:
        raise DocumentTextError("The PDF is malformed or its text could not be extracted.") from error

    nonempty_pages = [page for page in pages if page.text]
    if not nonempty_pages:
        raise DocumentTextError("The document contains no extractable text.")
    return nonempty_pages


def extract_document_text(path: Path, file_type: str) -> list[ExtractedPage]:
    if file_type == "pdf":
        return _extract_pdf(path)
    if file_type not in {"txt", "md"}:
        raise DocumentTextError("Unsupported document type for text extraction.")

    text = normalize_text(_read_utf8_text(path))
    if not text:
        raise DocumentTextError("The document contains no extractable text.")
    return [ExtractedPage(page_number=None, text=text)]


def _natural_boundary(
    text: str, spans: list[re.Match[str]], start: int, target_end: int, minimum_end: int
) -> int:
    for boundary in range(target_end, minimum_end - 1, -1):
        separator = text[spans[boundary - 1].end() : spans[boundary].start()]
        if "\n\n" in separator:
            return boundary
    for boundary in range(target_end, minimum_end - 1, -1):
        separator = text[spans[boundary - 1].end() : spans[boundary].start()]
        previous_token = spans[boundary - 1].group()
        if "\n" in separator or previous_token.endswith((".", "?", "!", ";", ":")):
            return boundary
    return target_end


def chunk_pages(
    pages: list[ExtractedPage], *, chunk_size_tokens: int, overlap_tokens: int
) -> list[TextChunk]:
    if chunk_size_tokens < 1:
        raise ValueError("Chunk size must be at least one token.")
    if overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    chunks: list[TextChunk] = []
    for page in pages:
        text = normalize_text(page.text)
        spans = list(_TOKEN_PATTERN.finditer(text))
        start = 0
        while start < len(spans):
            target_end = min(start + chunk_size_tokens, len(spans))
            end = target_end
            if target_end < len(spans):
                minimum_end = max(
                    start + overlap_tokens + 1,
                    target_end - max(1, chunk_size_tokens // 5),
                )
                end = _natural_boundary(text, spans, start, target_end, minimum_end)

            chunk_text = text[spans[start].start() : spans[end - 1].end()].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        chunk_text=chunk_text,
                        page_number=page.page_number,
                        token_count=end - start,
                    )
                )
            if end >= len(spans):
                break
            start = max(start + 1, end - overlap_tokens)

    return chunks