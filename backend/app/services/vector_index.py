import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import struct
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.models.document_embedding import (
    CurrentDocumentEmbedding,
    DocumentEmbeddingVersion,
)
from app.models.knowledge_document import KnowledgeDocument

INDEX_FORMAT = "faiss-index-flat-ip-v1"
DISTANCE_METRIC = "inner_product_cosine"
EMBEDDING_DIMENSION = 384
_INDEX_LOCK = threading.RLock()


class VectorIndexError(Exception):
    pass


class VectorIndexUnavailableError(VectorIndexError):
    pass


class InvalidQueryVectorError(VectorIndexError):
    pass


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _faiss_package_version() -> str:
    try:
        return importlib.metadata.version("faiss-cpu")
    except importlib.metadata.PackageNotFoundError as error:
        raise VectorIndexUnavailableError("faiss-cpu is not installed.") from error


def _load_faiss():
    try:
        import faiss
    except ImportError as error:
        raise VectorIndexUnavailableError("faiss-cpu is not installed.") from error
    return faiss


def _decode_vector(vector_data: bytes | memoryview, chunk_id: int) -> np.ndarray:
    raw = bytes(vector_data)
    expected_bytes = EMBEDDING_DIMENSION * 4
    if len(raw) != expected_bytes:
        raise VectorIndexUnavailableError(
            f"Chunk {chunk_id} embedding is not exactly {EMBEDDING_DIMENSION} float32 values."
        )
    values = np.asarray(
        struct.unpack(f"<{EMBEDDING_DIMENSION}f", raw), dtype=np.float32
    )
    if not np.isfinite(values).all():
        raise VectorIndexUnavailableError(
            f"Chunk {chunk_id} embedding contains NaN or infinity."
        )
    norm = float(np.linalg.norm(values))
    if not math.isfinite(norm) or norm == 0:
        raise VectorIndexUnavailableError(
            f"Chunk {chunk_id} embedding has zero or invalid magnitude."
        )
    if abs(norm - 1.0) > 1e-2:
        raise VectorIndexUnavailableError(
            f"Chunk {chunk_id} embedding is not normalized."
        )
    return values / np.float32(norm)


def validate_query_vector(query_vector: list[float]) -> np.ndarray:
    if len(query_vector) != EMBEDDING_DIMENSION:
        raise InvalidQueryVectorError(
            f"Query vector must contain exactly {EMBEDDING_DIMENSION} values."
        )
    try:
        values = np.asarray(query_vector, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise InvalidQueryVectorError("Query vector must contain numeric values.") from error
    if not np.isfinite(values).all():
        raise InvalidQueryVectorError("Query vector contains NaN or infinity.")
    norm = float(np.linalg.norm(values))
    if not math.isfinite(norm) or norm == 0:
        raise InvalidQueryVectorError("Query vector has zero or invalid magnitude.")
    if abs(norm - 1.0) > 1e-2:
        raise InvalidQueryVectorError("Query vector must be L2-normalized.")
    return values / np.float32(norm)


def _snapshot_current_embeddings(
    session: Session, batch_size: int
) -> tuple[list[dict[str, Any]], str, str | None, str | None]:
    total = session.scalar(
        select(func.count())
        .select_from(CurrentDocumentEmbedding)
        .join(DocumentEmbeddingVersion, DocumentEmbeddingVersion.id == CurrentDocumentEmbedding.embedding_id)
        .join(DocumentChunk, DocumentChunk.id == CurrentDocumentEmbedding.chunk_id)
    ) or 0

    rows: list[dict[str, Any]] = []
    model_names: set[str] = set()
    config_fingerprints: set[str] = set()

    for offset in range(0, total, batch_size):
        results = session.execute(
            select(
                DocumentChunk,
                KnowledgeDocument,
                DocumentEmbeddingVersion,
            )
            .join(
                CurrentDocumentEmbedding,
                CurrentDocumentEmbedding.chunk_id == DocumentChunk.id,
            )
            .join(
                DocumentEmbeddingVersion,
                DocumentEmbeddingVersion.id == CurrentDocumentEmbedding.embedding_id,
            )
            .join(KnowledgeDocument, KnowledgeDocument.id == DocumentChunk.document_id)
            .order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc())
            .offset(offset)
            .limit(batch_size)
        ).all()

        for chunk, document, embedding in results:
            vector = _decode_vector(embedding.vector_data, chunk.id)
            model_names.add(embedding.model_name)
            config_fingerprints.add(embedding.config_fingerprint)
            rows.append(
                {
                    "faiss_id": None,
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "embedding_id": embedding.id,
                    "source_hash": embedding.source_hash,
                    "config_fingerprint": embedding.config_fingerprint,
                    "model_name": embedding.model_name,
                    "source_filename": document.original_filename,
                    "vector": vector,
                }
            )

    if len(model_names) > 1:
        raise VectorIndexUnavailableError(
            "Current embeddings use different embedding models. Rebuild requires one model configuration."
        )
    if len(config_fingerprints) > 1:
        raise VectorIndexUnavailableError(
            "Current embeddings use mixed configuration fingerprints. Rebuild requires one configuration."
        )

    unique_chunks: dict[int, dict[str, Any]] = {}
    for row in rows:
        if row["chunk_id"] in unique_chunks:
            raise VectorIndexUnavailableError(
                f"Duplicate current embedding found for chunk {row['chunk_id']} ."
            )
        unique_chunks[row["chunk_id"]] = row
    rows = list(unique_chunks.values())

    rows.sort(key=lambda row: (row["document_id"], row["chunk_id"]))
    for faiss_id, row in enumerate(rows):
        row["faiss_id"] = faiss_id

    canonical = json.dumps(
        [
            {
                "faiss_id": row["faiss_id"],
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "embedding_id": row["embedding_id"],
                "source_hash": row["source_hash"],
                "config_fingerprint": row["config_fingerprint"],
                "model_name": row["model_name"],
            }
            for row in rows
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    model_name = next(iter(model_names), None)
    config_fingerprint = next(iter(config_fingerprints), None)
    return rows, fingerprint, model_name, config_fingerprint


def _atomic_json_replace(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, sort_keys=True, indent=2)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def _cleanup_old_generations(root: Path, active_generation: str) -> None:
    generations = root / "generations"
    if not generations.exists():
        return
    for child in generations.iterdir():
        if child.is_dir() and child.name != active_generation:
            shutil.rmtree(child, ignore_errors=True)


def rebuild_local_index(
    session: Session,
    *,
    index_directory: Path,
    dimension: int,
    batch_size: int,
) -> dict[str, Any]:
    if dimension != EMBEDDING_DIMENSION:
        raise VectorIndexUnavailableError(
            f"FAISS index dimension must be {EMBEDDING_DIMENSION}."
        )

    with _INDEX_LOCK:
        faiss = _load_faiss()
        rows, fingerprint, model_name, config_fingerprint = _snapshot_current_embeddings(
            session, batch_size
        )

        root = index_directory.expanduser().resolve()
        generations = root / "generations"
        root.mkdir(parents=True, exist_ok=True)
        generations.mkdir(parents=True, exist_ok=True)

        generation_id = uuid.uuid4().hex
        generation_dir = generations / generation_id
        generation_dir.mkdir(parents=False, exist_ok=False)
        index_file = generation_dir / "index.faiss"
        mapping_file = generation_dir / "mapping.json"
        metadata_file = generation_dir / "metadata.json"

        try:
            index = faiss.IndexFlatIP(dimension)
            for offset in range(0, len(rows), batch_size):
                batch = rows[offset : offset + batch_size]
                matrix = np.vstack([row["vector"] for row in batch]).astype(
                    np.float32, copy=False
                )
                if matrix.shape != (len(batch), dimension):
                    raise VectorIndexUnavailableError(
                        "Index batch has an invalid matrix shape."
                    )
                if not np.isfinite(matrix).all():
                    raise VectorIndexUnavailableError(
                        "Index batch contains NaN or infinity."
                    )
                index.add(matrix)

            temporary_index = generation_dir / f".index.faiss.{uuid.uuid4().hex}.tmp"
            faiss.write_index(index, str(temporary_index))
            os.replace(temporary_index, index_file)

            mapping_payload = {
                "format_version": 1,
                "generation_id": generation_id,
                "entries": [
                    {
                        key: row[key]
                        for key in (
                            "faiss_id",
                            "chunk_id",
                            "document_id",
                            "embedding_id",
                            "source_hash",
                            "config_fingerprint",
                            "model_name",
                        )
                    }
                    for row in rows
                ],
            }
            temporary_mapping = mapping_file.with_name(
                f".{mapping_file.name}.{uuid.uuid4().hex}.tmp"
            )
            with temporary_mapping.open("w", encoding="utf-8") as output:
                json.dump(mapping_payload, output, sort_keys=True, indent=2)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_mapping, mapping_file)

            generated_at = _utc_now()
            metadata = {
                "format_version": 1,
                "generation_id": generation_id,
                "generation_timestamp": generated_at.isoformat(),
                "index_format": INDEX_FORMAT,
                "embedding_model_identifier": model_name,
                "embedding_config_fingerprint": config_fingerprint,
                "indexed_fingerprint": fingerprint,
                "embedding_dimensions": dimension,
                "distance_metric": DISTANCE_METRIC,
                "faiss_package_version": _faiss_package_version(),
                "vector_count": len(rows),
            }
            _atomic_json_replace(metadata_file, metadata)

            manifest = {
                "format_version": 1,
                "generation_id": generation_id,
                "generation_timestamp": generated_at.isoformat(),
                "generation_directory": f"generations/{generation_id}",
                "index_file": "index.faiss",
                "mapping_file": "mapping.json",
                "metadata_file": "metadata.json",
                "indexed_fingerprint": fingerprint,
                "embedding_model_identifier": model_name,
                "embedding_dimensions": dimension,
                "distance_metric": DISTANCE_METRIC,
                "vector_count": len(rows),
            }
            _atomic_json_replace(root / "manifest.json", manifest)
            _cleanup_old_generations(root, generation_id)
            return {
                "generation_id": generation_id,
                "vector_count": len(rows),
                "rebuilt": True,
            }
        except Exception:
            shutil.rmtree(generation_dir, ignore_errors=True)
            raise


def sync_local_index(
    session: Session,
    *,
    index_directory: Path,
    dimension: int,
    batch_size: int,
) -> dict[str, Any]:
    with _INDEX_LOCK:
        rows, fingerprint, model_name, config_fingerprint = _snapshot_current_embeddings(
            session, batch_size
        )
        try:
            loaded = load_local_index(index_directory, dimension)
        except VectorIndexError:
            loaded = None

        if loaded is not None:
            manifest = loaded["manifest"]
            if (
                manifest["indexed_fingerprint"] == fingerprint
                and manifest["vector_count"] == len(rows)
                and manifest["embedding_dimensions"] == dimension
            ):
                return {
                    "generation_id": manifest["generation_id"],
                    "vector_count": len(rows),
                    "rebuilt": False,
                }

        return rebuild_local_index(
            session,
            index_directory=index_directory,
            dimension=dimension,
            batch_size=batch_size,
        )


def load_local_index(
    index_directory: Path, dimension: int
) -> dict[str, Any]:
    root = index_directory.expanduser().resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise VectorIndexUnavailableError("FAISS index manifest is missing.")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1:
            raise ValueError("Unsupported manifest format.")
        generation_id = manifest["generation_id"]
        generation_dir = root / manifest["generation_directory"]
        if generation_dir.parent != root / "generations":
            raise ValueError("Generation directory is outside the managed index root.")
        index_file = generation_dir / manifest["index_file"]
        mapping_file = generation_dir / manifest["mapping_file"]
        metadata_file = generation_dir / manifest["metadata_file"]
        if not index_file.is_file() or not mapping_file.is_file() or not metadata_file.is_file():
            raise ValueError("One or more generation files are missing.")

        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        if metadata.get("generation_id") != generation_id:
            raise ValueError("Generation metadata and manifest do not agree.")
        if mapping.get("generation_id") != generation_id:
            raise ValueError("Mapping generation and manifest do not agree.")
        if metadata.get("format_version") != 1 or metadata.get("index_format") != INDEX_FORMAT:
            raise ValueError("Index format is incompatible.")
        if metadata.get("embedding_dimensions") != dimension:
            raise ValueError("Index dimension is incompatible.")
        if metadata.get("distance_metric") != DISTANCE_METRIC:
            raise ValueError("Index distance metric is incompatible.")
        if metadata.get("faiss_package_version") != _faiss_package_version():
            raise ValueError("FAISS package version is incompatible.")

        faiss = _load_faiss()
        index = faiss.read_index(str(index_file))
        if index.d != dimension:
            raise ValueError("FAISS index dimension is incompatible.")
        entries = mapping.get("entries")
        if not isinstance(entries, list):
            raise ValueError("Index mapping entries are malformed.")
        if index.ntotal != len(entries):
            raise ValueError("FAISS index and mapping contain different vector counts.")
        if metadata.get("vector_count") != len(entries):
            raise ValueError("Index metadata and mapping contain different vector counts.")

        seen_chunk_ids: set[int] = set()
        seen_faiss_ids: set[int] = set()
        for entry in entries:
            faiss_id = entry.get("faiss_id")
            chunk_id = entry.get("chunk_id")
            if not isinstance(faiss_id, int) or not isinstance(chunk_id, int):
                raise ValueError("Index mapping contains malformed IDs.")
            if faiss_id in seen_faiss_ids or chunk_id in seen_chunk_ids:
                raise ValueError("Index mapping contains duplicate IDs.")
            seen_faiss_ids.add(faiss_id)
            seen_chunk_ids.add(chunk_id)
        if sorted(seen_faiss_ids) != list(range(index.ntotal)):
            raise ValueError("FAISS mapping IDs are incomplete or invalid.")

        return {"manifest": manifest, "metadata": metadata, "mapping": entries, "index": index}
    except VectorIndexUnavailableError:
        raise
    except Exception as error:
        raise VectorIndexUnavailableError(
            f"FAISS index is missing or corrupt: {error}"
        ) from error


def get_index_status(index_directory: Path, dimension: int) -> dict[str, Any]:
    with _INDEX_LOCK:
        try:
            loaded = load_local_index(index_directory, dimension)
            manifest = loaded["manifest"]
            metadata = loaded["metadata"]
            timestamp = None
            if manifest.get("generation_timestamp"):
                timestamp = datetime.fromisoformat(manifest["generation_timestamp"])
            return {
                "available": True,
                "generation_id": manifest["generation_id"],
                "generation_timestamp": timestamp,
                "vector_count": len(loaded["mapping"]),
                "embedding_model_identifier": manifest.get("embedding_model_identifier"),
                "embedding_dimensions": dimension,
                "distance_metric": DISTANCE_METRIC,
                "compatible": True,
                "error_message": None,
            }
        except VectorIndexUnavailableError as error:
            return {
                "available": False,
                "generation_id": None,
                "generation_timestamp": None,
                "vector_count": 0,
                "embedding_model_identifier": None,
                "embedding_dimensions": dimension,
                "distance_metric": DISTANCE_METRIC,
                "compatible": False,
                "error_message": str(error),
            }


def search_local_index(
    session: Session,
    *,
    index_directory: Path,
    dimension: int,
    query_vector: list[float],
    top_k: int,
    document_id: int | None,
) -> list[dict[str, Any]]:
    query = validate_query_vector(query_vector)
    if top_k < 1:
        raise InvalidQueryVectorError("top_k must be at least 1.")

    with _INDEX_LOCK:
        loaded = load_local_index(index_directory, dimension)
        faiss = _load_faiss()
        index = loaded["index"]
        mapping = loaded["mapping"]
        if index.ntotal == 0:
            return []

        search_count = index.ntotal if document_id is not None else min(top_k, index.ntotal)
        search_count = max(1, search_count)
        scores, faiss_ids = index.search(query.reshape(1, -1).astype(np.float32), search_count)

        mapping_by_faiss_id = {entry["faiss_id"]: entry for entry in mapping}
        results: list[dict[str, Any]] = []
        seen_chunk_ids: set[int] = set()

        for row_index, faiss_id in enumerate(faiss_ids[0].tolist()):
            if faiss_id < 0:
                continue
            entry = mapping_by_faiss_id.get(faiss_id)
            if entry is None:
                continue
            if document_id is not None and entry["document_id"] != document_id:
                continue

            chunk = session.get(DocumentChunk, entry["chunk_id"])
            if chunk is None or chunk.document_id != entry["document_id"]:
                continue
            current = session.get(CurrentDocumentEmbedding, chunk.id)
            if current is None or current.embedding_id != entry["embedding_id"]:
                continue

            document = session.get(KnowledgeDocument, chunk.document_id)
            if document is None:
                continue
            if chunk.id in seen_chunk_ids:
                continue

            seen_chunk_ids.add(chunk.id)
            results.append(
                {
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "chunk_text": chunk.chunk_text,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "similarity_score": float(scores[0, row_index]),
                    "source_filename": document.original_filename,
                    "embedding_version_id": entry["embedding_id"],
                    "embedding_source_hash": entry["source_hash"],
                    "embedding_config_fingerprint": entry["config_fingerprint"],
                    "embedding_model_name": entry["model_name"],
                    "faiss_generation_id": loaded["manifest"]["generation_id"],
                }
            )
            if len(results) >= top_k:
                break

        results.sort(key=lambda item: item["similarity_score"], reverse=True)
        return results
