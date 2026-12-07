import codecs
import hashlib
import re
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.knowledge_document import KnowledgeDocument

_READ_SIZE = 64 * 1024
_PDF_HEADER = b"%PDF-"
_PDF_EOF = b"%%EOF"
_SAFE_STORAGE_NAME = re.compile(r"^[0-9a-f]{32}\.(pdf|txt|md)$")
_ALLOWED_TYPES = {".pdf": "pdf", ".txt": "txt", ".md": "md"}


class InvalidDocumentError(Exception):
    pass


class UnsupportedDocumentTypeError(Exception):
    pass


class DocumentTooLargeError(Exception):
    pass


class DuplicateDocumentError(Exception):
    pass


class UnsafeStoragePathError(Exception):
    pass


def _safe_original_filename(filename: str | None) -> tuple[str, str]:
    if not filename or "\x00" in filename:
        raise InvalidDocumentError("A valid filename is required.")
    basename = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1].strip()
    if basename in {"", ".", ".."}:
        raise InvalidDocumentError("A valid filename is required.")

    suffix = Path(basename).suffix.lower()
    file_type = _ALLOWED_TYPES.get(suffix)
    if file_type is None:
        raise UnsupportedDocumentTypeError("Only PDF, TXT, and Markdown files are supported.")
    if len(basename) > 255:
        raise InvalidDocumentError("The filename is too long.")
    return basename, file_type


def _validate_text_content(decoder: codecs.IncrementalDecoder, chunk: bytes) -> None:
    try:
        text = decoder.decode(chunk, final=False)
    except UnicodeDecodeError as error:
        raise InvalidDocumentError("Text documents must contain valid UTF-8 content.") from error
    if "\x00" in text:
        raise InvalidDocumentError("Text documents cannot contain NUL bytes.")


def _write_and_validate_upload(
    upload: BinaryIO,
    temporary_path: Path,
    *,
    file_type: str,
    max_size_bytes: int,
) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    head = bytearray()
    tail = b""
    text_decoder = codecs.getincrementaldecoder("utf-8")("strict") if file_type in {"txt", "md"} else None
    upload.seek(0)

    with temporary_path.open("xb") as destination:
        while chunk := upload.read(_READ_SIZE):
            size += len(chunk)
            if size > max_size_bytes:
                raise DocumentTooLargeError("The uploaded file exceeds the configured size limit.")
            digest.update(chunk)
            if len(head) < 1024:
                head.extend(chunk[: 1024 - len(head)])
            tail = (tail + chunk)[-2048:]
            if text_decoder is not None:
                _validate_text_content(text_decoder, chunk)
            destination.write(chunk)

        if size == 0:
            raise InvalidDocumentError("Empty documents cannot be uploaded.")
        if text_decoder is not None:
            try:
                final_text = text_decoder.decode(b"", final=True)
            except UnicodeDecodeError as error:
                raise InvalidDocumentError("Text documents must contain valid UTF-8 content.") from error
            if "\x00" in final_text:
                raise InvalidDocumentError("Text documents cannot contain NUL bytes.")
        elif _PDF_HEADER not in head or _PDF_EOF not in tail:
            raise InvalidDocumentError("The uploaded file does not have a valid PDF signature and trailer.")

    return size, digest.hexdigest()


def managed_document_path(storage_root: Path, storage_path: str) -> Path:
    root = storage_root.resolve()
    candidate = Path(storage_path)
    if candidate.is_symlink():
        raise UnsafeStoragePathError("Refusing to operate on a symbolic link.")
    resolved = candidate.resolve()
    if resolved.parent != root or _SAFE_STORAGE_NAME.fullmatch(resolved.name) is None:
        raise UnsafeStoragePathError("The stored document path is outside managed storage.")
    return resolved


def upload_document(
    session: Session,
    upload: BinaryIO,
    filename: str | None,
    *,
    storage_directory: Path,
    max_size_bytes: int,
) -> KnowledgeDocument:
    original_filename, file_type = _safe_original_filename(filename)
    storage_root = storage_directory.expanduser().resolve()
    storage_root.mkdir(parents=True, exist_ok=True)
    temporary_path = storage_root / f".{uuid4().hex}.uploading"
    final_path: Path | None = None
    committed = False

    try:
        file_size, sha256_hash = _write_and_validate_upload(
            upload,
            temporary_path,
            file_type=file_type,
            max_size_bytes=max_size_bytes,
        )
        existing = session.scalar(
            select(KnowledgeDocument.id).where(
                KnowledgeDocument.sha256_hash == sha256_hash
            )
        )
        if existing is not None:
            raise DuplicateDocumentError("An identical document has already been uploaded.")

        generated_name = f"{uuid4().hex}.{file_type}"
        final_path = storage_root / generated_name
        temporary_path.replace(final_path)
        document = KnowledgeDocument(
            document_name=original_filename,
            original_filename=original_filename,
            storage_path=str(final_path),
            file_type=file_type,
            file_size=file_size,
            sha256_hash=sha256_hash,
            processing_status="uploaded",
        )
        session.add(document)
        try:
            session.commit()
            committed = True
            session.refresh(document)
        except IntegrityError as error:
            session.rollback()
            raise DuplicateDocumentError(
                "An identical document has already been uploaded."
            ) from error
        except Exception:
            session.rollback()
            raise
        return document
    except Exception:
        if final_path is not None and not committed:
            final_path.unlink(missing_ok=True)
        raise
    finally:
        temporary_path.unlink(missing_ok=True)


def list_documents(session: Session) -> list[KnowledgeDocument]:
    statement = select(KnowledgeDocument).order_by(
        KnowledgeDocument.uploaded_at.desc(), KnowledgeDocument.id.desc()
    )
    return list(session.scalars(statement).all())


def get_document(session: Session, document_id: int) -> KnowledgeDocument | None:
    return session.get(KnowledgeDocument, document_id)


def delete_document(
    session: Session, document_id: int, *, storage_directory: Path
) -> bool:
    document = session.get(KnowledgeDocument, document_id)
    if document is None:
        return False

    storage_root = storage_directory.expanduser().resolve()
    stored_path = managed_document_path(storage_root, document.storage_path)
    tombstone_path = storage_root / f".{uuid4().hex}.deleting"
    file_moved = False

    if stored_path.exists():
        if not stored_path.is_file():
            raise UnsafeStoragePathError("The stored document path is not a file.")
        stored_path.replace(tombstone_path)
        file_moved = True

    try:
        session.delete(document)
        session.commit()
    except Exception:
        session.rollback()
        if file_moved and tombstone_path.exists():
            tombstone_path.replace(stored_path)
        raise

    if file_moved:
        tombstone_path.unlink(missing_ok=True)
    return True