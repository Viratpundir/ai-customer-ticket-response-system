import hashlib
import re
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.main import create_app

PDF_CONTENT = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'knowledge_test.db'}",
        knowledge_storage_dir=tmp_path / "private-knowledge",
        max_upload_size_mb=1,
    )
    with TestClient(create_app(settings), raise_server_exceptions=False) as test_client:
        yield test_client


def upload(client: TestClient, filename: str, content: bytes) -> object:
    return client.post(
        "/api/knowledge/documents",
        files={"file": (filename, content, "application/octet-stream")},
    )


@pytest.mark.parametrize(
    ("filename", "content", "file_type"),
    [
        ("guide.pdf", PDF_CONTENT, "pdf"),
        ("guide.txt", b"Plain UTF-8 help text.\n", "txt"),
        ("guide.md", b"# Support guide\nLocal markdown text.\n", "md"),
    ],
)
def test_uploads_supported_document_formats(
    client: TestClient, filename: str, content: bytes, file_type: str
) -> None:
    response = upload(client, filename, content)

    assert response.status_code == 201
    document = response.json()
    assert document["original_filename"] == filename
    assert document["file_type"] == file_type
    assert document["file_size"] == len(content)
    assert document["processing_status"] == "uploaded"
    assert "storage_path" not in document


def test_upload_validates_sha256_and_generates_safe_storage_name(
    client: TestClient,
) -> None:
    content = b"Safe document content."

    response = upload(client, r"..\private\guide.md", content)

    assert response.status_code == 201
    document = response.json()
    assert document["original_filename"] == "guide.md"
    assert document["sha256_hash"] == hashlib.sha256(content).hexdigest()
    storage_directory = client.app.state.settings.knowledge_storage_dir
    stored_files = list(storage_directory.iterdir())
    assert len(stored_files) == 1
    assert stored_files[0].parent == storage_directory.resolve()
    assert re.fullmatch(r"[0-9a-f]{32}\.md", stored_files[0].name)
    assert stored_files[0].read_bytes() == content


@pytest.mark.parametrize("filename", ["guide.exe", "guide.pdf.exe", "README"])
def test_upload_rejects_unsupported_extensions(
    client: TestClient, filename: str
) -> None:
    response = upload(client, filename, b"some content")

    assert response.status_code == 415


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("fake.pdf", b"not a PDF"),
        ("binary.txt", b"\xff\xfe\x00\x01"),
        ("empty.md", b""),
    ],
)
def test_upload_rejects_invalid_actual_content(
    client: TestClient, filename: str, content: bytes
) -> None:
    response = upload(client, filename, content)

    assert response.status_code == 400
    storage_directory = client.app.state.settings.knowledge_storage_dir
    assert not storage_directory.exists() or list(storage_directory.iterdir()) == []


def test_upload_rejects_files_over_configured_size(client: TestClient) -> None:
    response = upload(client, "too-large.txt", b"x" * (1024 * 1024 + 1))

    assert response.status_code == 413
    storage_directory = client.app.state.settings.knowledge_storage_dir
    assert list(storage_directory.iterdir()) == []


def test_duplicate_content_returns_conflict_without_extra_file(
    client: TestClient,
) -> None:
    content = b"Repeated content"
    first = upload(client, "first.txt", content)
    duplicate = upload(client, "renamed.md", content)

    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert len(list(client.app.state.settings.knowledge_storage_dir.iterdir())) == 1
    assert len(client.get("/api/knowledge/documents").json()) == 1


def test_list_and_retrieve_documents(client: TestClient) -> None:
    created = upload(client, "guide.txt", b"Support reference.").json()

    listing = client.get("/api/knowledge/documents")
    retrieved = client.get(f"/api/knowledge/documents/{created['id']}")
    missing = client.get("/api/knowledge/documents/999")

    assert listing.status_code == 200
    assert [item["id"] for item in listing.json()] == [created["id"]]
    assert retrieved.status_code == 200
    assert retrieved.json()["sha256_hash"] == created["sha256_hash"]
    assert missing.status_code == 404


def test_delete_removes_document_file_and_metadata(client: TestClient) -> None:
    created = upload(client, "guide.txt", b"Support reference.").json()
    storage_directory = client.app.state.settings.knowledge_storage_dir
    stored_file = next(storage_directory.iterdir())

    response = client.delete(f"/api/knowledge/documents/{created['id']}")

    assert response.status_code == 204
    assert not stored_file.exists()
    assert client.get(f"/api/knowledge/documents/{created['id']}").status_code == 404
    assert client.get("/api/knowledge/documents").json() == []


def test_delete_handles_missing_file(client: TestClient) -> None:
    created = upload(client, "guide.txt", b"Support reference.").json()
    next(client.app.state.settings.knowledge_storage_dir.iterdir()).unlink()

    response = client.delete(f"/api/knowledge/documents/{created['id']}")

    assert response.status_code == 204
    assert client.get(f"/api/knowledge/documents/{created['id']}").status_code == 404


def test_delete_missing_document_returns_404(client: TestClient) -> None:
    response = client.delete("/api/knowledge/documents/999")

    assert response.status_code == 404


def test_database_failure_cleans_up_uploaded_file(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_commit(session: Session) -> None:
        raise RuntimeError("Injected database failure")

    monkeypatch.setattr(Session, "commit", fail_commit)

    response = upload(client, "guide.txt", b"Temporary upload content")

    assert response.status_code == 500
    storage_directory = client.app.state.settings.knowledge_storage_dir
    assert list(storage_directory.iterdir()) == []
    assert client.get("/api/knowledge/documents").json() == []
