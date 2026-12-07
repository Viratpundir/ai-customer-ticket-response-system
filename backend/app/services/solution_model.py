import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

MODEL_NAME = "synthetic-support-tfidf-nearest-neighbor"
MODEL_VERSION = "1"
MODEL_FORMAT = 1
DEFAULT_THRESHOLD = 0.25
RANDOM_SEED = 42
MAX_ARTIFACT_BYTES = 30 * 1024 * 1024
MAX_EXAMPLES = 10_000
MAX_TERMS = 300_000


class SolutionModelError(Exception):
    pass


class SolutionDatasetError(SolutionModelError):
    pass


class SolutionModelUnavailable(SolutionModelError):
    pass


@dataclass(frozen=True)
class SolutionExample:
    example_id: str
    class_id: str
    category: str
    solution: str
    subject: str
    description: str


@dataclass(frozen=True)
class SolutionPrediction:
    predicted_solution: str | None
    similarity: float
    abstained: bool
    matched_example_ids: list[str]
    ranked_classes: list[str]


def normalize_ticket(subject: str | None, description: str | None) -> str:
    if not isinstance(subject, str) or not isinstance(description, str):
        return ""
    if not subject.strip() or not description.strip():
        return ""
    return re.sub(r"\s+", " ", f"{subject.strip()} {description.strip()}").casefold()


def load_dataset(path: Path) -> tuple[str, str, list[SolutionExample], list[dict[str, str]]]:
    try:
        raw = path.read_bytes()
        if len(raw) > MAX_ARTIFACT_BYTES:
            raise ValueError("dataset too large")
        data = json.loads(raw)
        version = data["dataset_version"]
        if not isinstance(version, str) or not version.strip() or data["dataset_kind"] != "synthetic":
            raise ValueError("invalid dataset metadata")
        classes = data["classes"]
        if not isinstance(classes, list) or not classes:
            raise ValueError("missing classes")
        examples: list[SolutionExample] = []
        identifiers: set[str] = set()
        class_ids: set[str] = set()
        normalized_texts: set[str] = set()
        for group in classes:
            class_id = group["class_id"]
            category = group["category"]
            solution = group["solution"]
            entries = group["examples"]
            if not all(isinstance(value, str) and value.strip() for value in (class_id, category, solution)):
                raise ValueError("invalid class")
            if class_id in class_ids or "\n" in solution or "\r" in solution or len(solution) > 500:
                raise ValueError("duplicate class or invalid solution")
            if not isinstance(entries, list) or len(entries) < 2:
                raise ValueError("each class needs at least two examples")
            class_ids.add(class_id)
            for entry in entries:
                example_id, subject, description = entry["id"], entry["subject"], entry["description"]
                if not all(isinstance(value, str) and value.strip() for value in (example_id, subject, description)):
                    raise ValueError("invalid example")
                text = normalize_ticket(subject, description)
                if example_id in identifiers or text in normalized_texts or len(subject) > 300 or len(description) > 10_000:
                    raise ValueError("duplicate or oversized example")
                identifiers.add(example_id)
                normalized_texts.add(text)
                examples.append(SolutionExample(example_id, class_id, category, solution.strip(), subject.strip(), description.strip()))
        unrelated = data.get("unrelated_examples", [])
        if not isinstance(unrelated, list) or len(examples) > MAX_EXAMPLES:
            raise ValueError("invalid example count")
        for entry in unrelated:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not normalize_ticket(entry.get("subject"), entry.get("description")):
                raise ValueError("invalid unrelated example")
            if entry["id"] in identifiers or normalize_ticket(entry["subject"], entry["description"]) in normalized_texts:
                raise ValueError("duplicate unrelated example")
            identifiers.add(entry["id"])
            normalized_texts.add(normalize_ticket(entry["subject"], entry["description"]))
        return version, hashlib.sha256(raw).hexdigest(), examples, unrelated
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        raise SolutionDatasetError("Synthetic solution dataset is invalid or unavailable.") from error


def _vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    return (
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
    )


def _matrix(word: TfidfVectorizer, character: TfidfVectorizer, texts: list[str]):
    return normalize(hstack((word.transform(texts) * math.sqrt(0.7), character.transform(texts) * math.sqrt(0.3)), format="csr"))


class LocalSolutionModel:
    def __init__(self, examples: list[SolutionExample], word: TfidfVectorizer, character: TfidfVectorizer, *, dataset_version: str, dataset_sha256: str, threshold: float) -> None:
        if not examples or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise SolutionModelUnavailable("Local solution model metadata is invalid.")
        self.examples = examples
        self.word = word
        self.character = character
        self.dataset_version = dataset_version
        self.dataset_sha256 = dataset_sha256
        self.threshold = threshold
        self.matrix = _matrix(word, character, [normalize_ticket(item.subject, item.description) for item in examples])

    def predict(self, subject: str | None, description: str | None) -> SolutionPrediction:
        text = normalize_ticket(subject, description)
        if not text:
            return SolutionPrediction(None, 0.0, True, [], [])
        query = _matrix(self.word, self.character, [text])
        scores = cosine_similarity(query, self.matrix)[0]
        order = np.argsort(-scores, kind="stable")
        best_index = int(order[0])
        score = max(0.0, min(1.0, float(scores[best_index])))
        classes: list[str] = []
        matched: list[str] = []
        for index in order:
            example = self.examples[int(index)]
            if example.class_id not in classes:
                classes.append(example.class_id)
                matched.append(example.example_id)
                if len(classes) == 3:
                    break
        abstained = score < self.threshold
        return SolutionPrediction(None if abstained else self.examples[best_index].solution, score, abstained, matched if not abstained else [], classes)


def train_model(examples: list[SolutionExample], *, dataset_version: str, dataset_sha256: str, threshold: float = DEFAULT_THRESHOLD) -> LocalSolutionModel:
    if not examples or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise SolutionDatasetError("Training examples and a valid threshold are required.")
    word, character = _vectorizers()
    texts = [normalize_ticket(item.subject, item.description) for item in examples]
    if not all(texts):
        raise SolutionDatasetError("Training examples must have a subject and description.")
    word.fit(texts)
    character.fit(texts)
    return LocalSolutionModel(examples, word, character, dataset_version=dataset_version, dataset_sha256=dataset_sha256, threshold=threshold)


def evaluate_model(examples: list[SolutionExample], unrelated: list[dict[str, str]], *, dataset_version: str, dataset_sha256: str, threshold: float = DEFAULT_THRESHOLD, seed: int = RANDOM_SEED) -> dict[str, Any]:
    indices = list(range(len(examples)))
    train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=seed, stratify=[item.class_id for item in examples])
    model = train_model([examples[index] for index in train_indices], dataset_version=dataset_version, dataset_sha256=dataset_sha256, threshold=threshold)
    predictions = [(examples[index], model.predict(examples[index].subject, examples[index].description)) for index in test_indices]
    covered = [item for item in predictions if not item[1].abstained]
    reciprocal = [1 / (prediction.ranked_classes.index(example.class_id) + 1) if example.class_id in prediction.ranked_classes else 0 for example, prediction in predictions]
    unrelated_predictions = [model.predict(item["subject"], item["description"]) for item in unrelated]
    return {
        "dataset_version": dataset_version, "dataset_sha256": dataset_sha256, "seed": seed,
        "threshold": threshold, "training_examples": len(train_indices), "evaluation_examples": len(test_indices),
        "top_1_accuracy": sum(not prediction.abstained and prediction.ranked_classes[0] == example.class_id for example, prediction in predictions) / len(predictions),
        "top_3_accuracy": sum(not prediction.abstained and example.class_id in prediction.ranked_classes for example, prediction in predictions) / len(predictions),
        "mean_reciprocal_rank_at_3": sum(value if not prediction.abstained else 0 for value, (_, prediction) in zip(reciprocal, predictions, strict=True)) / len(predictions),
        "coverage": len(covered) / len(predictions), "abstention_rate": 1 - len(covered) / len(predictions),
        "unrelated_examples": len(unrelated_predictions),
        "unrelated_accepted": sum(not prediction.abstained for prediction in unrelated_predictions),
    }


def _vectorizer_payload(vectorizer: TfidfVectorizer) -> dict[str, Any]:
    return {"vocabulary": vectorizer.vocabulary_, "idf": vectorizer.idf_.tolist()}


def save_model(model: LocalSolutionModel, path: Path) -> None:
    payload = {
        "format_version": MODEL_FORMAT, "model_name": MODEL_NAME, "model_version": MODEL_VERSION,
        "sklearn_version": sklearn.__version__, "dataset_version": model.dataset_version,
        "dataset_sha256": model.dataset_sha256, "threshold": model.threshold,
        "examples": [vars(item) for item in model.examples],
        "word": _vectorizer_payload(model.word), "character": _vectorizer_payload(model.character),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _restore_vectorizer(vectorizer: TfidfVectorizer, payload: Any) -> TfidfVectorizer:
    vocabulary, idf = payload["vocabulary"], payload["idf"]
    if not isinstance(vocabulary, dict) or not 0 < len(vocabulary) <= MAX_TERMS or not isinstance(idf, list) or len(idf) != len(vocabulary):
        raise ValueError("invalid vocabulary")
    if any(not isinstance(key, str) or not key or len(key) > 300 or not isinstance(value, int) or isinstance(value, bool) for key, value in vocabulary.items()):
        raise ValueError("invalid vocabulary terms")
    if sorted(vocabulary.values()) != list(range(len(vocabulary))) or any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0 for value in idf):
        raise ValueError("invalid TF-IDF weights")
    vectorizer.set_params(vocabulary=vocabulary)
    vectorizer.idf_ = np.asarray(idf, dtype=np.float64)
    return vectorizer


def load_model(path: Path) -> LocalSolutionModel:
    try:
        if path.stat().st_size > MAX_ARTIFACT_BYTES:
            raise ValueError("model too large")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["format_version"] != MODEL_FORMAT or data["model_name"] != MODEL_NAME or data["model_version"] != MODEL_VERSION or data["sklearn_version"] != sklearn.__version__:
            raise ValueError("incompatible model")
        raw_examples = data["examples"]
        if not isinstance(raw_examples, list) or not 0 < len(raw_examples) <= MAX_EXAMPLES:
            raise ValueError("invalid examples")
        examples = [SolutionExample(**item) for item in raw_examples]
        if any(not all(isinstance(value, str) and value.strip() for value in vars(item).values()) or not normalize_ticket(item.subject, item.description) or "\n" in item.solution or "\r" in item.solution for item in examples):
            raise ValueError("invalid example")
        version, digest, threshold = data["dataset_version"], data["dataset_sha256"], data["threshold"]
        if not isinstance(version, str) or not version or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None or not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise ValueError("invalid metadata")
        word, character = _vectorizers()
        return LocalSolutionModel(examples, _restore_vectorizer(word, data["word"]), _restore_vectorizer(character, data["character"]), dataset_version=version, dataset_sha256=digest, threshold=float(threshold))
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, AttributeError) as error:
        raise SolutionModelUnavailable("Local solution model is missing, incompatible, or invalid.") from error