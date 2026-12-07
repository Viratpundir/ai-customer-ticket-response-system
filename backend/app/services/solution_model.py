import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from app.services.solution_inputs import normalize_ticket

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
    group_id: str | None = None
    is_evaluation: bool = False


@dataclass(frozen=True)
class SolutionPrediction:
    predicted_solution: str | None
    similarity: float
    abstained: bool
    matched_example_ids: list[str]
    ranked_classes: list[str]


def load_dataset(path: Path) -> tuple[str, str, list[SolutionExample], list[dict[str, str]]]:
    try:
        raw = path.read_bytes()
        if len(raw) > MAX_ARTIFACT_BYTES:
            raise ValueError("dataset too large")
        data = json.loads(raw)
        if "base_dataset" in data:
            return _load_extension(path, data, raw)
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


def audit_dataset(examples: list[SolutionExample]) -> dict[str, Any]:
    texts = [normalize_ticket(item.subject, item.description) for item in examples]
    vectors = HashingVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), n_features=2**18, alternate_sign=False,
    ).transform(texts)
    scores = cosine_similarity(vectors)
    exact, near = [], []
    for left in range(len(examples)):
        for right in range(left + 1, len(examples)):
            a, b = examples[left], examples[right]
            row = {
                "left": a.example_id, "right": b.example_id,
                "similarity": float(scores[left, right]),
                "same_group": a.group_id is not None and a.group_id == b.group_id,
                "cross_partition": a.is_evaluation != b.is_evaluation,
            }
            if texts[left] == texts[right]:
                exact.append(row)
            elif scores[left, right] >= 0.80:
                near.append(row)
    return {"method": "stateless char_wb hashing cosine (3,5)", "near_threshold": 0.80,
            "exact_duplicates": exact, "near_duplicates": near}


def _load_extension(path: Path, data: dict[str, Any], raw: bytes) -> tuple[str, str, list[SolutionExample], list[dict[str, str]]]:
    base_name = data["base_dataset"]
    if base_name != "solution_training_v1.json" or data["dataset_kind"] != "synthetic":
        raise ValueError("unsupported dataset base")
    base_path = path.parent / base_name
    base_data = base_path.read_bytes()
    if "base_dataset" in json.loads(base_data) or hashlib.sha256(base_data).hexdigest() != data["base_dataset_sha256"]:
        raise ValueError("changed or nested dataset base")
    base_version, base_digest, base, unrelated = load_dataset(base_path)
    if base_version != "synthetic-support-solutions-v1" or base_digest != data["base_dataset_sha256"]:
        raise ValueError("original dataset checksum changed")
    version = data["dataset_version"]
    if not isinstance(version, str) or not version.strip() or version == base_version:
        raise ValueError("invalid extension version")
    groups = data["base_groups"]
    if not isinstance(groups, dict) or not groups:
        raise ValueError("missing scenario groups")
    by_id = {item.example_id: item for item in base}
    assigned: dict[str, str] = {}
    class_groups: dict[str, set[str]] = {}
    for group_id, ids in groups.items():
        if not isinstance(group_id, str) or not isinstance(ids, list) or not ids:
            raise ValueError("invalid scenario family")
        for identifier in ids:
            if identifier not in by_id or identifier in assigned or not group_id.startswith(by_id[identifier].class_id + ":"):
                raise ValueError("invalid or duplicate scenario assignment")
            assigned[identifier] = group_id
            class_groups.setdefault(by_id[identifier].class_id, set()).add(group_id)
    if set(assigned) != set(by_id) or data["split_seed"] != RANDOM_SEED:
        raise ValueError("incomplete grouping or changed frozen seed")
    rng = random.Random(RANDOM_SEED)
    holdout = [rng.choice(sorted(class_groups[label])) for label in sorted(class_groups)]
    if holdout != data["holdout_group_ids"]:
        raise ValueError("changed frozen scenario holdout")
    examples = [
        replace(item, group_id=assigned[item.example_id], is_evaluation=assigned[item.example_id] in holdout)
        for item in base
    ]
    labels = {item.class_id: item for item in base}
    for entry in data["additional_examples"]:
        label = entry["class_id"]
        group_id = entry["group_id"]
        if label not in labels or not isinstance(group_id, str) or not group_id.startswith(label + ":") or group_id in holdout:
            raise ValueError("new example changes labels or enters a frozen evaluation family")
        template = labels[label]
        identifier, subject, description = entry["id"], entry["subject"], entry["description"]
        if (
            not all(isinstance(value, str) and value.strip() for value in (identifier, subject, description))
            or identifier in by_id or identifier in {item["id"] for item in unrelated}
            or len(subject) > 300 or len(description) > 10000
        ):
            raise ValueError("invalid or duplicate extension example")
        item = SolutionExample(identifier, label, template.category, template.solution, subject, description, group_id)
        by_id[identifier] = item
        examples.append(item)
    if len(examples) > MAX_EXAMPLES:
        raise ValueError("too many examples")
    audit = audit_dataset(examples)
    if (
        audit["exact_duplicates"] or any(not row["same_group"] for row in audit["near_duplicates"])
        or {normalize_ticket(item.subject, item.description) for item in examples}
        & {normalize_ticket(item["subject"], item["description"]) for item in unrelated}
    ):
        raise ValueError("duplicate or ungrouped near-duplicate examples")
    return version, hashlib.sha256(raw).hexdigest(), examples, unrelated


def split_examples(examples: list[SolutionExample], *, seed: int = RANDOM_SEED) -> tuple[list[SolutionExample], list[SolutionExample]]:
    if any(item.group_id is not None for item in examples):
        if seed != RANDOM_SEED or not all(item.group_id is not None for item in examples):
            raise SolutionDatasetError("Grouped evaluation requires complete groups and the frozen seed 42.")
        training = [item for item in examples if not item.is_evaluation]
        evaluation = [item for item in examples if item.is_evaluation]
        if (
            not training or not evaluation
            or {item.group_id for item in training} & {item.group_id for item in evaluation}
            or {item.class_id for item in training} != {item.class_id for item in evaluation}
        ):
            raise SolutionDatasetError("Scenario partitions overlap or do not cover the same classes.")
        return training, evaluation
    train, test = train_test_split(
        examples, test_size=0.2, random_state=seed, stratify=[item.class_id for item in examples],
    )
    return train, test


def grouped_baseline(base: list[SolutionExample], expanded: list[SolutionExample]) -> list[SolutionExample]:
    by_id = {item.example_id: item for item in expanded}
    result = []
    for item in base:
        candidate = by_id[item.example_id]
        if replace(candidate, group_id=None, is_evaluation=False) != item:
            raise SolutionDatasetError("The expansion changed an original example.")
        result.append(candidate)
    return result


def _vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    return (
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
    )


def _matrix(word: TfidfVectorizer, character: TfidfVectorizer, texts: list[str]):
    return normalize(hstack((word.transform(texts) * math.sqrt(0.7), character.transform(texts) * math.sqrt(0.3)), format="csr"))


def _model_version(examples: list[SolutionExample], dataset_sha256: str, threshold: float) -> str:
    identity = json.dumps({
        "architecture": MODEL_VERSION, "dataset": dataset_sha256, "threshold": threshold,
        "ordered_training_ids": [item.example_id for item in examples], "sklearn": sklearn.__version__,
    }, sort_keys=True)
    return "2-" + hashlib.sha256(identity.encode()).hexdigest()[:16]


class LocalSolutionModel:
    def __init__(self, examples: list[SolutionExample], word: TfidfVectorizer, character: TfidfVectorizer, *, dataset_version: str, dataset_sha256: str, threshold: float, model_version: str | None = None) -> None:
        if not examples or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise SolutionModelUnavailable("Local solution model metadata is invalid.")
        self.examples = examples
        self.word = word
        self.character = character
        self.dataset_version = dataset_version
        self.dataset_sha256 = dataset_sha256
        self.threshold = threshold
        self.model_version = _model_version(examples, dataset_sha256, threshold) if model_version is None else model_version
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
    if any(item.is_evaluation for item in examples):
        raise SolutionDatasetError("Frozen evaluation examples must never be fitted.")
    word, character = _vectorizers()
    texts = [normalize_ticket(item.subject, item.description) for item in examples]
    if not all(texts):
        raise SolutionDatasetError("Training examples must have a subject and description.")
    word.fit(texts)
    character.fit(texts)
    return LocalSolutionModel(examples, word, character, dataset_version=dataset_version, dataset_sha256=dataset_sha256, threshold=threshold)


def evaluate_model(examples: list[SolutionExample], unrelated: list[dict[str, str]], *, dataset_version: str, dataset_sha256: str, threshold: float = DEFAULT_THRESHOLD, seed: int = RANDOM_SEED) -> dict[str, Any]:
    training, evaluation = split_examples(examples, seed=seed)
    model = train_model(training, dataset_version=dataset_version, dataset_sha256=dataset_sha256, threshold=threshold)
    predictions = [(item, model.predict(item.subject, item.description)) for item in evaluation]
    covered = [item for item in predictions if not item[1].abstained]
    reciprocal = [1 / (prediction.ranked_classes.index(example.class_id) + 1) if example.class_id in prediction.ranked_classes else 0 for example, prediction in predictions]
    unrelated_predictions = [model.predict(item["subject"], item["description"]) for item in unrelated]
    labels = sorted({item.class_id for item in examples})
    expected = [item.class_id for item, _ in predictions]
    predicted = [result.ranked_classes[0] if not result.abstained else "__abstain__" for _, result in predictions]
    precision, recall, f1, support = precision_recall_fscore_support(expected, predicted, labels=labels, zero_division=0)
    return {
        "dataset_version": dataset_version, "dataset_sha256": dataset_sha256, "seed": seed,
        "threshold": threshold, "training_examples": len(training), "evaluation_examples": len(evaluation),
        "evaluation_strategy": "frozen_scenario_holdout" if examples[0].group_id else "legacy_row_stratified_paraphrase_leakage_risk",
        "training_ids": [item.example_id for item in training], "evaluation_ids": [item.example_id for item in evaluation],
        "training_groups": sorted({item.group_id for item in training if item.group_id}),
        "evaluation_groups": sorted({item.group_id for item in evaluation if item.group_id}),
        "model_version": model.model_version,
        "macro_precision": float(np.mean(precision)), "macro_recall": float(np.mean(recall)), "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i, label in enumerate(labels)},
        "confusion_matrix": {"true_labels": labels, "predicted_labels": labels + ["__abstain__"],
                             "counts": confusion_matrix(expected, predicted, labels=labels + ["__abstain__"]).tolist()[:-1]},
        "similarity_distributions": {
            "in_domain": _score_summary([result.similarity for _, result in predictions]),
            "accepted": _score_summary([result.similarity for _, result in covered]),
            "abstained": _score_summary([result.similarity for _, result in predictions if result.abstained]),
            "unrelated": _score_summary([result.similarity for result in unrelated_predictions]),
        },
        "predictions": [{"id": item.example_id, "group_id": item.group_id, "expected": item.class_id,
                         "predicted": label, "similarity": result.similarity, "abstained": result.abstained}
                        for (item, result), label in zip(predictions, predicted, strict=True)],
        "top_1_accuracy": sum(not prediction.abstained and prediction.ranked_classes[0] == example.class_id for example, prediction in predictions) / len(predictions),
        "top_3_accuracy": sum(not prediction.abstained and example.class_id in prediction.ranked_classes for example, prediction in predictions) / len(predictions),
        "mean_reciprocal_rank_at_3": sum(value if not prediction.abstained else 0 for value, (_, prediction) in zip(reciprocal, predictions, strict=True)) / len(predictions),
        "coverage": len(covered) / len(predictions), "abstention_rate": 1 - len(covered) / len(predictions),
        "unrelated_examples": len(unrelated_predictions),
        "unrelated_accepted": sum(not prediction.abstained for prediction in unrelated_predictions),
    }


def _score_summary(scores: list[float]) -> dict[str, Any]:
    return {"count": len(scores), "min": min(scores) if scores else None, "max": max(scores) if scores else None,
            "mean": float(np.mean(scores)) if scores else None,
            "quartiles": np.quantile(scores, [0.25, 0.5, 0.75]).tolist() if scores else None}


def _vectorizer_payload(vectorizer: TfidfVectorizer) -> dict[str, Any]:
    return {"vocabulary": vectorizer.vocabulary_, "idf": vectorizer.idf_.tolist()}


def save_model(model: LocalSolutionModel, path: Path) -> None:
    payload = {
        "format_version": MODEL_FORMAT, "model_name": MODEL_NAME, "model_version": model.model_version,
        "sklearn_version": sklearn.__version__, "dataset_version": model.dataset_version,
        "dataset_sha256": model.dataset_sha256, "threshold": model.threshold,
        "examples": [
            {key: value for key, value in vars(item).items() if key not in ("group_id", "is_evaluation")}
            if model.model_version == MODEL_VERSION else vars(item)
            for item in model.examples
        ],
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
        if data["format_version"] != MODEL_FORMAT or data["model_name"] != MODEL_NAME or data["sklearn_version"] != sklearn.__version__:
            raise ValueError("incompatible model")
        raw_examples = data["examples"]
        if not isinstance(raw_examples, list) or not 0 < len(raw_examples) <= MAX_EXAMPLES:
            raise ValueError("invalid examples")
        examples = [SolutionExample(**item) for item in raw_examples]
        if any(not all(isinstance(getattr(item, name), str) and getattr(item, name).strip() for name in ("example_id", "class_id", "category", "solution", "subject", "description")) or not normalize_ticket(item.subject, item.description) or "\n" in item.solution or "\r" in item.solution or not isinstance(item.is_evaluation, bool) or item.is_evaluation or (item.group_id is not None and (not isinstance(item.group_id, str) or not item.group_id.startswith(item.class_id + ":"))) for item in examples):
            raise ValueError("invalid example")
        version, digest, threshold = data["dataset_version"], data["dataset_sha256"], data["threshold"]
        if not isinstance(version, str) or not version or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None or not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise ValueError("invalid metadata")
        model_version = data["model_version"]
        if model_version not in (MODEL_VERSION, _model_version(examples, digest, float(threshold))):
            raise ValueError("invalid model identity")
        word, character = _vectorizers()
        return LocalSolutionModel(examples, _restore_vectorizer(word, data["word"]), _restore_vectorizer(character, data["character"]), dataset_version=version, dataset_sha256=digest, threshold=float(threshold), model_version=model_version)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, AttributeError) as error:
        raise SolutionModelUnavailable("Local solution model is missing, incompatible, or invalid.") from error