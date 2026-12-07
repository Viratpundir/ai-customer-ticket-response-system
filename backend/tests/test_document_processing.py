from collections.abc import Iterator
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.core.config import Settings
from app.main import create_app
from app.services.document_text import (
    DocumentTextError,
    ExtractedPage,
    chunk_pages,
    extract_document_text,
    normalize_text,
)


def build_pdf(page_texts: list[str], password: str | None = None) -> bytes:
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        fonts = DictionaryObject({NameObject("/F1"): font})
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): fonts}
        )
        stream = DecodedStreamObject()
        safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("utf-8"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'document_processing_test.db'}",
        knowledge_storage_dir=tmp_path / "private-knowledge",
        max_upload_size_mb=1,
        document_chunk_size_tokens=50,
        document_chunk_overlap_tokens=10,
    )
    with TestClient(create_app(settings), raise_server_exceptions=False) as test_client:
        yield test_client


def upload_document(client: TestClient, filename: str, content: bytes) -> dict[str, object]:
    response = client.post(
        "/api/knowledge/documents",
        files={"file": (filename, content, "application/octet-stream")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_extract_pdf_text_and_preserve_page_numbers(tmp_path) -> None:
    path = tmp_path / "multi-page.pdf"
    path.write_bytes(build_pdf(["First page support instructions.", "Second page contact details."]))

    pages = extract_document_text(path, "pdf")

    assert [page.page_number for page in pages] == [1, 2]
    assert "First page support instructions." in pages[0].text
    assert "Second page contact details." in pages[1].text


def test_extract_txt_with_utf8_bom(tmp_path) -> None:
    path = tmp_path / "guide.txt"
    path.write_bytes("\ufeffSupport text with café.".encode("utf-8"))

    pages = extract_document_text(path, "txt")

    assert len(pages) == 1
    assert pages[0].page_number is None
    assert "café" in pages[0].text


def test_extract_markdown_preserves_headings_paragraphs_and_code(tmp_path) -> None:
    path = tmp_path / "guide.md"
    path.write_text(
        "# Account help\n\nReset steps are listed below.\n\n"
        "```text\n  keep  indentation\n```\n",
        encoding="utf-8",
    )

    pages = extract_document_text(path, "md")

    assert pages[0].text.startswith("# Account help\n\n")
    assert "  keep  indentation" in pages[0].text


def test_normalize_text_preserves_paragraphs_and_markdown_structure() -> None:
    normalized = normalize_text(
        "  #  Title  \r\n\r\n\r\nParagraph   with\tspaces.\r\n\r\n"
        "```text\r\n  x  =  1\r\n```"
    )

    assert normalized.startswith("# Title\n\nParagraph with spaces.")
    assert "```text\n  x  =  1\n```" in normalized


@pytest.mark.parametrize("content", ["", " \n\t "])
def test_empty_or_whitespace_document_is_rejected(tmp_path, content: str) -> None:
    path = tmp_path / "empty.txt"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(DocumentTextError, match="no extractable text"):
        extract_document_text(path, "txt")


def test_unsupported_text_encoding_is_rejected(tmp_path) -> None:
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"valid prefix\xff")

    with pytest.raises(DocumentTextError, match="UTF-8"):
        extract_document_text(path, "txt")


def test_malformed_and_encrypted_pdfs_are_handled(tmp_path) -> None:
    malformed = tmp_path / "malformed.pdf"
    malformed.write_bytes(b"%PDF-1.4\nnot a PDF structure\n%%EOF")
    encrypted = tmp_path / "encrypted.pdf"
    encrypted.write_bytes(build_pdf(["Secret text"], password="secret"))

    with pytest.raises(DocumentTextError, match="malformed"):
        extract_document_text(malformed, "pdf")
    with pytest.raises(DocumentTextError, match="Encrypted"):
        extract_document_text(encrypted, "pdf")


def test_chunk_pages_respects_size_overlap_page_and_index_metadata() -> None:
    first_text = " ".join(f"word{index}" for index in range(120))
    chunks = chunk_pages(
        [ExtractedPage(page_number=2, text=first_text)],
        chunk_size_tokens=50,
        overlap_tokens=10,
    )

    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(0 < chunk.token_count <= 50 for chunk in chunks)
    assert all(chunk.page_number == 2 and chunk.chunk_text for chunk in chunks)
    first_tokens = chunks[0].chunk_text.split()
    second_tokens = chunks[1].chunk_text.split()
    assert first_tokens[-10:] == second_tokens[:10]


def test_chunking_favors_paragraph_boundaries() -> None:
    text = " ".join(f"word{index}" for index in range(35))
    text = text[: text.index("word20")] + "\n\n" + text[text.index("word20") :]

    chunks = chunk_pages(
        [ExtractedPage(page_number=None, text=text)],
        chunk_size_tokens=25,
        overlap_tokens=3,
    )

    assert chunks[0].chunk_text.endswith("word19")
    assert chunks[1].chunk_text.startswith("word17")


def test_process_pdf_persists_chunks_and_source_metadata(client: TestClient) -> None:
    document = upload_document(
        client,
        "reference.pdf",
        build_pdf(["Account access reference details.".ljust(180)]),
    )

    processed = client.post(f"/api/knowledge/documents/{document['id']}/process")
    chunks = client.get(f"/api/knowledge/documents/{document['id']}/chunks")

    assert processed.status_code == 200
    assert processed.json()["document"]["processing_status"] == "processed"
    assert processed.json()["chunks_created"] == 1
    assert chunks.status_code == 200
    assert chunks.json()["chunks"][0]["document_id"] == document["id"]
    assert chunks.json()["chunks"][0]["source_filename"] == "reference.pdf"
    assert chunks.json()["chunks"][0]["page_number"] == 1
    assert chunks.json()["chunks"][0]["token_count"] > 0


def test_process_txt_and_markdown_documents(client: TestClient) -> None:
    txt = upload_document(client, "guide.txt", b"Text document paragraph.")
    markdown = upload_document(client, "guide.md", b"# Heading\n\nMarkdown paragraph.")

    txt_result = client.post(f"/api/knowledge/documents/{txt['id']}/process")
    md_result = client.post(f"/api/knowledge/documents/{markdown['id']}/process")
    md_chunks = client.get(f"/api/knowledge/documents/{markdown['id']}/chunks").json()

    assert txt_result.json()["document"]["processing_status"] == "processed"
    assert md_result.json()["document"]["processing_status"] == "processed"
    assert "# Heading" in md_chunks["chunks"][0]["chunk_text"]


def test_malformed_pdf_sets_failed_status_and_error(client: TestClient) -> None:
    document = upload_document(
        client, "malformed.pdf", b"%PDF-1.4\nnot a PDF structure\n%%EOF"
    )

    response = client.post(f"/api/knowledge/documents/{document['id']}/process")
    retrieved = client.get(f"/api/knowledge/documents/{document['id']}").json()

    assert response.status_code == 200
    assert response.json()["document"]["processing_status"] == "failed"
    assert retrieved["processing_status"] == "failed"
    assert "malformed" in retrieved["error_message"]


def test_empty_extracted_content_sets_failed_status(client: TestClient) -> None:
    document = upload_document(client, "blank.txt", b"Initial text")
    stored_file = next(client.app.state.settings.knowledge_storage_dir.iterdir())
    stored_file.write_text("  \n\t", encoding="utf-8")

    response = client.post(f"/api/knowledge/documents/{document['id']}/process")

    assert response.json()["document"]["processing_status"] == "failed"
    assert "no extractable text" in response.json()["document"]["error_message"]


def test_processing_rejects_unsupported_encoding_and_marks_failed(
    client: TestClient,
) -> None:
    document = upload_document(client, "guide.txt", b"Initially valid text")
    stored_file = next(client.app.state.settings.knowledge_storage_dir.iterdir())
    stored_file.write_bytes(b"invalid \xff UTF-8")

    response = client.post(f"/api/knowledge/documents/{document['id']}/process")

    assert response.json()["document"]["processing_status"] == "failed"
    assert "UTF-8" in response.json()["document"]["error_message"]


def test_reprocessing_replaces_stale_chunks(client: TestClient) -> None:
    document = upload_document(
        client, "guide.txt", ("firstversion " * 120).encode("utf-8")
    )
    storage_file = next(client.app.state.settings.knowledge_storage_dir.iterdir())

    first = client.post(f"/api/knowledge/documents/{document['id']}/process")
    first_chunks = client.get(f"/api/knowledge/documents/{document['id']}/chunks").json()
    storage_file.write_text("replacement content only", encoding="utf-8")
    second = client.post(f"/api/knowledge/documents/{document['id']}/process")
    second_chunks = client.get(f"/api/knowledge/documents/{document['id']}/chunks").json()

    assert first.json()["chunks_created"] > 1
    assert second.json()["document"]["processing_status"] == "processed"
    assert second.json()["chunks_created"] == 1
    assert len(second_chunks["chunks"]) == 1
    assert "replacement content only" in second_chunks["chunks"][0]["chunk_text"]
    assert "firstversion" not in second_chunks["chunks"][0]["chunk_text"]
    assert len(first_chunks["chunks"]) > len(second_chunks["chunks"])


def test_process_and_chunk_listing_return_404_for_missing_document(
    client: TestClient,
) -> None:
    process_response = client.post("/api/knowledge/documents/999/process")
    chunks_response = client.get("/api/knowledge/documents/999/chunks")

    assert process_response.status_code == 404
    assert chunks_response.status_code == 404