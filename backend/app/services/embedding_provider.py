import hashlib
import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class EmbeddingError(Exception):
    pass


class EmbeddingModelUnavailableError(EmbeddingError):
    pass


class EmbeddingInferenceError(EmbeddingError):
    pass


class EmbeddingProvider(Protocol):
    model_name: str
    model_revision: str
    dimension: int
    artifact_fingerprint: str
    max_input_tokens: int

    def embed_chunks(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        window_overlap_tokens: int,
    ) -> list[list[float]]: ...


def _load_runtime():
    import torch
    from sentence_transformers import SentenceTransformer

    return torch, SentenceTransformer


def build_token_windows(
    token_ids: Sequence[int], *, max_content_tokens: int, overlap_tokens: int
) -> list[list[int]]:
    if max_content_tokens < 1:
        raise ValueError("The model input limit leaves no room for content tokens.")
    if overlap_tokens < 0 or overlap_tokens >= max_content_tokens:
        raise ValueError("Window overlap must be smaller than the content window.")
    if not token_ids:
        return []

    step = max_content_tokens - overlap_tokens
    return [
        list(token_ids[start : start + max_content_tokens])
        for start in range(0, len(token_ids), step)
    ]


def normalize_vector(vector: Sequence[float], expected_dimension: int) -> list[float]:
    if len(vector) != expected_dimension:
        raise EmbeddingInferenceError(
            f"Expected {expected_dimension} embedding values, got {len(vector)}."
        )
    values = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in values):
        raise EmbeddingInferenceError("Embedding contains a non-finite value.")
    magnitude = math.sqrt(sum(value * value for value in values))
    if magnitude == 0:
        raise EmbeddingInferenceError("Embedding vector has zero magnitude.")
    return [value / magnitude for value in values]


def pack_vector(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _fingerprint_model_files(model_directory: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in model_directory.rglob("*") if path.is_file())
    if not files:
        raise EmbeddingModelUnavailableError("The configured model directory is empty.")
    for path in files:
        digest.update(path.relative_to(model_directory).as_posix().encode("utf-8"))
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


class LocalSentenceTransformerProvider:
    def __init__(
        self,
        *,
        model_name: str,
        model_revision: str,
        model_path: Path,
        expected_dimension: int,
        device: str = "cpu",
    ) -> None:
        if device != "cpu":
            raise ValueError("This provider currently supports CPU inference only.")
        self.model_name = model_name
        self.model_revision = model_revision
        self.model_path = model_path.expanduser().resolve()
        self.expected_dimension = expected_dimension
        self.device = device
        self._model = None
        self._torch = None
        self._artifact_fingerprint: str | None = None
        self._dimension: int | None = None
        self._max_input_tokens: int | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.is_dir():
            raise EmbeddingModelUnavailableError(
                f"Local embedding model directory was not found: {self.model_path}"
            )

        try:
            torch, sentence_transformer_class = _load_runtime()
        except ImportError as error:
            raise EmbeddingModelUnavailableError(
                "Embedding dependencies are missing. Install requirements-embeddings.txt."
            ) from error
        except Exception as error:
            raise EmbeddingModelUnavailableError(
                "The local embedding runtime could not be initialized."
            ) from error

        try:
            model = sentence_transformer_class(
                str(self.model_path),
                device=self.device,
                local_files_only=True,
                trust_remote_code=False,
            )
            dimension = model.get_embedding_dimension()
            if dimension != self.expected_dimension:
                raise EmbeddingModelUnavailableError(
                    f"Configured model dimension is {dimension}; expected "
                    f"{self.expected_dimension}."
                )
            max_input_tokens = model.max_seq_length
            if not isinstance(max_input_tokens, int) or max_input_tokens < 2:
                raise EmbeddingModelUnavailableError(
                    "The local model does not expose a valid maximum input length."
                )
            artifact_fingerprint = _fingerprint_model_files(self.model_path)
            model.to(self.device)
            model.eval()
            self._model = model
            self._torch = torch
            self._dimension = dimension
            self._max_input_tokens = max_input_tokens
            self._artifact_fingerprint = artifact_fingerprint
        except EmbeddingModelUnavailableError:
            raise
        except Exception as error:
            raise EmbeddingModelUnavailableError(
                "The local embedding model could not be loaded. Verify the model files and dependencies."
            ) from error

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    @property
    def max_input_tokens(self) -> int:
        self._ensure_loaded()
        assert self._max_input_tokens is not None
        return self._max_input_tokens

    @property
    def artifact_fingerprint(self) -> str:
        self._ensure_loaded()
        assert self._artifact_fingerprint is not None
        return self._artifact_fingerprint

    def configuration_fingerprint(
        self, *, batch_size: int, window_overlap_tokens: int
    ) -> str:
        configuration = {
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "artifact_fingerprint": self.artifact_fingerprint,
            "dimension": self.dimension,
            "max_input_tokens": self.max_input_tokens,
            "batch_size": batch_size,
            "window_overlap_tokens": window_overlap_tokens,
            "pooling": "sentence-transformer-configured-pooling",
            "normalization": "l2-after-window-mean-float32",
        }
        encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def embed_chunks(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        window_overlap_tokens: int,
    ) -> list[list[float]]:
        self._ensure_loaded()
        if batch_size < 1:
            raise ValueError("Embedding batch size must be at least one.")
        model = self._model
        tokenizer = model.tokenizer
        max_content_tokens = self.max_input_tokens - tokenizer.num_special_tokens_to_add(pair=False)
        if window_overlap_tokens >= max_content_tokens:
            raise ValueError("Embedding window overlap must be smaller than the content window.")

        all_windows: list[tuple[int, dict[str, list[int]]]] = []
        prepare_for_model = getattr(tokenizer, "prepare_for_model", None)
        for chunk_index, text in enumerate(texts):
            if not callable(prepare_for_model):
                encoded = tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_input_tokens,
                    stride=window_overlap_tokens,
                    return_overflowing_tokens=True,
                    return_attention_mask=True,
                )
                for window_index in range(len(encoded["input_ids"])):
                    features = {
                        name: encoded[name][window_index]
                        for name in tokenizer.model_input_names
                        if name in encoded
                    }
                    if (
                        len(features["input_ids"]) > self.max_input_tokens
                        or sum(features["attention_mask"])
                        <= tokenizer.num_special_tokens_to_add(pair=False)
                    ):
                        raise EmbeddingInferenceError("Invalid tokenizer overflow window.")
                    all_windows.append((chunk_index, features))
                if not encoded["input_ids"]:
                    raise EmbeddingInferenceError("Cannot embed an empty chunk.")
                continue
            token_ids = tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )["input_ids"]
            windows = build_token_windows(
                token_ids,
                max_content_tokens=max_content_tokens,
                overlap_tokens=window_overlap_tokens,
            )
            if not windows:
                raise EmbeddingInferenceError("Cannot embed an empty chunk.")
            all_windows.extend(
                (
                    chunk_index,
                    prepare_for_model(
                        window,
                        add_special_tokens=True,
                        truncation=False,
                        return_attention_mask=True,
                    ),
                )
                for window in windows
            )

        window_vectors: list[list[list[float]]] = [[] for _ in texts]
        try:
            for start in range(0, len(all_windows), batch_size):
                batch = all_windows[start : start + batch_size]
                encoded_features = [features for _, features in batch]
                model_features = tokenizer.pad(
                    encoded_features, padding=True, return_tensors="pt"
                )
                with self._torch.inference_mode():
                    output = model(model_features)
                vectors = output["sentence_embedding"].detach().cpu().tolist()
                if len(vectors) != len(batch):
                    raise EmbeddingInferenceError("Model returned an unexpected batch size.")
                for (chunk_index, _), vector in zip(batch, vectors, strict=True):
                    if len(vector) != self.dimension:
                        raise EmbeddingInferenceError(
                            f"Expected {self.dimension} values, got {len(vector)}."
                        )
                    window_vectors[chunk_index].append(vector)
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingInferenceError("Local model inference failed.") from error

        results: list[list[float]] = []
        for chunk_windows in window_vectors:
            if not chunk_windows:
                raise EmbeddingInferenceError("The model produced no windows for a chunk.")
            averaged = [
                sum(window[index] for window in chunk_windows) / len(chunk_windows)
                for index in range(self.dimension)
            ]
            results.append(normalize_vector(averaged, self.dimension))
        return results