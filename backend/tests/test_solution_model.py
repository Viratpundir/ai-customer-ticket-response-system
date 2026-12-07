import json
import subprocess
import sys
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from app.services.solution_model import (
    SolutionDatasetError,
    SolutionModelUnavailable,
    evaluate_model,
    load_dataset,
    load_model,
    normalize_ticket,
    save_model,
    train_model,
    audit_dataset,
    grouped_baseline,
    split_examples,
)

DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "solution_training_v1.json"
EXPANDED = DATASET.with_name("solution_training_v2.json")


@pytest.fixture
def corpus():
    return load_dataset(DATASET)


@pytest.fixture
def model(corpus):
    version, digest, examples, _ = corpus
    return train_model(examples, dataset_version=version, dataset_sha256=digest)


def test_training_and_prediction_use_synthetic_examples(model):
    example = model.examples[0]
    prediction = model.predict(example.subject, example.description)
    assert not prediction.abstained
    assert prediction.predicted_solution == example.solution
    assert prediction.matched_example_ids[0] == example.example_id
    assert 0 <= prediction.similarity <= 1
    assert "\n" not in prediction.predicted_solution


def test_similar_password_ticket_matches_password_solution(model):
    prediction = model.predict("Forgot account password", "I forgot my password and need to reset it to access my account.")
    assert not prediction.abstained
    assert prediction.ranked_classes[0] == "password_reset"


@pytest.mark.parametrize("subject,description", [("", "hello"), ("hello", " "), (None, "hello")])
def test_empty_input_abstains(model, subject, description):
    prediction = model.predict(subject, description)
    assert prediction.abstained
    assert prediction.predicted_solution is None
    assert prediction.matched_example_ids == []


def test_unrelated_input_abstains(model):
    prediction = model.predict("Garden watering", "How often should I water tomato plants in summer?")
    assert prediction.abstained
    assert prediction.predicted_solution is None


def test_low_similarity_abstains(model):
    prediction = model.predict("zqxv wpmz", "zzqpw xzqwv")
    assert prediction.abstained
    assert prediction.similarity < model.threshold


def test_model_roundtrip_and_existing_artifact_protection(model, tmp_path):
    path = tmp_path / "model.json"
    save_model(model, path)
    restored = load_model(path)
    assert restored.predict("Forgot account password", "How do I reset my password?") == model.predict("Forgot account password", "How do I reset my password?")
    with pytest.raises(FileExistsError):
        save_model(model, path)


def test_missing_or_corrupt_model_fails_closed(tmp_path):
    path = tmp_path / "model.json"
    with pytest.raises(SolutionModelUnavailable):
        load_model(path)
    path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(SolutionModelUnavailable):
        load_model(path)


def test_invalid_model_weights_fail_closed(model, tmp_path):
    path = tmp_path / "model.json"
    save_model(model, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["word"]["idf"][0] = -1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SolutionModelUnavailable):
        load_model(path)


def test_dataset_rejects_duplicate_examples(tmp_path):
    payload = json.loads(DATASET.read_text(encoding="utf-8"))
    payload["classes"][0]["examples"][1] = payload["classes"][0]["examples"][0]
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SolutionDatasetError):
        load_dataset(path)


def test_evaluation_is_reproducible_and_reports_abstention(corpus):
    version, digest, examples, unrelated = corpus
    first = evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest)
    second = evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest)
    assert first == second
    assert first["training_examples"] + first["evaluation_examples"] == len(examples)
    assert first["unrelated_examples"] == len(unrelated)
    assert first["coverage"] + first["abstention_rate"] == pytest.approx(1)


def test_normalization_requires_both_ticket_fields():
    assert normalize_ticket("  VPN   issue ", " Cannot connect  ") == "vpn issue cannot connect"
    assert normalize_ticket(" ", "Cannot connect") == ""


def test_training_and_evaluation_commands_use_isolated_output(tmp_path):
    backend = DATASET.parents[1]
    artifact = tmp_path / "trained.json"
    command = [sys.executable, "-B", "-m", "scripts.train_solution_model", "--output", str(artifact)]
    trained = subprocess.run(command, cwd=backend, capture_output=True, text=True, check=False)
    assert trained.returncode == 0, trained.stderr
    assert artifact.is_file()
    assert load_model(artifact).dataset_version == "synthetic-support-solutions-v2"
    repeated = subprocess.run(command, cwd=backend, capture_output=True, text=True, check=False)
    assert repeated.returncode == 2
    assert "already exists" in repeated.stdout
    evaluated = subprocess.run([sys.executable, "-B", "-m", "scripts.evaluate_solution_model"], cwd=backend, capture_output=True, text=True, check=False)
    assert evaluated.returncode == 0, evaluated.stderr
    assert json.loads(evaluated.stdout)["evaluation_examples"] > 0


@pytest.fixture
def expanded():
    return load_dataset(EXPANDED)


def test_extension_preserves_originals_labels_and_frozen_families(corpus, expanded):
    _, _, original, original_ood = corpus
    _, _, examples, unrelated = expanded
    assert len(examples) == 150
    assert len(examples) - len(original) == 66
    baseline = grouped_baseline(original, examples)
    assert [replace(item, group_id=None, is_evaluation=False) for item in baseline] == original
    assert {item.class_id for item in examples} == {item.class_id for item in original}
    assert unrelated == original_ood
    training, evaluation = split_examples(examples)
    assert len(evaluation) == 33 and len(training) == 117
    assert {item.group_id for item in training}.isdisjoint(item.group_id for item in evaluation)
    assert {item.example_id for item in evaluation} <= {item.example_id for item in original}
    audit = audit_dataset(examples)
    assert not audit["exact_duplicates"]
    assert all(row["same_group"] and not row["cross_partition"] for row in audit["near_duplicates"])


@pytest.mark.parametrize("defect", ["duplicate_id", "exact_duplicate", "near_duplicate", "heldout_group", "missing_group", "malformed_group", "changed_seed", "changed_base"])
def test_extension_rejects_leakage_and_changed_reference_data(tmp_path, defect):
    payload = json.loads(EXPANDED.read_text(encoding="utf-8"))
    if defect == "duplicate_id":
        payload["additional_examples"][0]["id"] = payload["additional_examples"][1]["id"]
    elif defect == "exact_duplicate":
        entry = json.loads(DATASET.read_text(encoding="utf-8"))["classes"][0]["examples"][0]
        payload["additional_examples"][0].update(subject=entry["subject"], description=entry["description"])
    elif defect == "near_duplicate":
        entry = json.loads(DATASET.read_text(encoding="utf-8"))["classes"][0]["examples"][3]
        payload["additional_examples"][0].update(subject=entry["subject"], description=entry["description"] + " Please help.")
    elif defect == "heldout_group":
        payload["additional_examples"][0]["group_id"] = "password_reset:missing-email"
    elif defect == "missing_group":
        del payload["base_groups"]["password_reset:forgotten"]
    elif defect == "changed_seed":
        payload["split_seed"] = 1
    elif defect == "malformed_group":
        payload["base_groups"] = []
    else:
        payload["base_dataset_sha256"] = "0" * 64
    (tmp_path / DATASET.name).write_bytes(DATASET.read_bytes())
    path = tmp_path / EXPANDED.name
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SolutionDatasetError):
        load_dataset(path)


def test_paired_evaluation_is_reproducible_on_identical_independent_examples(corpus, expanded):
    old_version, old_digest, original, old_ood = corpus
    version, digest, examples, unrelated = expanded
    before = evaluate_model(grouped_baseline(original, examples), old_ood, dataset_version=old_version, dataset_sha256=old_digest)
    after = evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest)
    assert after == evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest)
    assert before["evaluation_ids"] == after["evaluation_ids"]
    assert before["evaluation_groups"] == after["evaluation_groups"]
    assert sum(row["support"] for row in after["per_class"].values()) == 33
    matrix = after["confusion_matrix"]
    assert len(matrix["counts"]) == 12 and all(len(row) == 13 for row in matrix["counts"])
    assert sum(map(sum, matrix["counts"])) == 33


def test_both_vectorizers_fit_only_training_text_and_direct_holdout_training_is_refused(expanded, monkeypatch):
    from app.services.solution_model import TfidfVectorizer

    version, digest, examples, unrelated = expanded
    training, _ = split_examples(examples)
    captured = []
    original_fit = TfidfVectorizer.fit

    def record_fit(self, texts, *args, **kwargs):
        captured.append(list(texts))
        return original_fit(self, texts, *args, **kwargs)

    monkeypatch.setattr(TfidfVectorizer, "fit", record_fit)
    evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest)
    expected = [normalize_ticket(item.subject, item.description) for item in training]
    assert captured == [expected, expected]
    with pytest.raises(SolutionDatasetError):
        train_model(examples, dataset_version=version, dataset_sha256=digest)


def test_candidate_serialization_is_reproducible_and_identity_tracks_training_inputs(expanded, tmp_path):
    version, digest, examples, unrelated = expanded
    training, evaluation = split_examples(examples)
    first = train_model(training, dataset_version=version, dataset_sha256=digest)
    second = train_model(training, dataset_version=version, dataset_sha256=digest)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    save_model(first, a)
    save_model(second, b)
    assert a.read_bytes() == b.read_bytes()
    restored = load_model(a)
    assert restored.model_version == first.model_version
    assert restored.predict(evaluation[0].subject, evaluation[0].description) == first.predict(evaluation[0].subject, evaluation[0].description)
    assert {item.example_id for item in restored.examples}.isdisjoint(item.example_id for item in evaluation)
    changed = train_model(training, dataset_version=version, dataset_sha256=digest, threshold=0.3)
    assert changed.model_version != first.model_version
    reordered = train_model(list(reversed(training)), dataset_version=version, dataset_sha256=digest)
    assert reordered.model_version != first.model_version
    for query in unrelated:
        expected = first.predict(query["subject"], query["description"])
        assert expected.abstained
        assert restored.predict(query["subject"], query["description"]) == expected
    # This additional paraphrase exposes a pre-existing OOD false acceptance, not a serialization failure.
    probe = ("Growing tomatoes", "How do I water my vegetable garden?")
    assert restored.predict(*probe) == first.predict(*probe)


def test_legacy_version_one_artifact_still_loads(model, tmp_path):
    path = tmp_path / "legacy.json"
    save_model(model, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["model_version"] = "1"
    for item in payload["examples"]:
        item.pop("group_id")
        item.pop("is_evaluation")
    path.write_text(json.dumps(payload), encoding="utf-8")
    restored = load_model(path)
    assert restored.model_version == "1"
    assert restored.predict("Forgot account password", "How do I reset my password?") == model.predict("Forgot account password", "How do I reset my password?")


def test_legacy_reproduction_matches_retained_artifact_and_never_overwrites(tmp_path):
    output = tmp_path / "v1.json"
    command = [sys.executable, "-B", "-m", "scripts.train_solution_model", "--legacy-v1", "--output", str(output)]
    result = subprocess.run(command, cwd=DATASET.parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    original = output.read_bytes()
    assert hashlib.sha256(original).hexdigest() == "114426fa76a79291cd887883fa5fef6e066ba28db30e441fcf290979e15186b5"
    restored = load_model(output)
    assert restored.model_version == "1" and len(restored.examples) == 84
    assert subprocess.run(command, cwd=DATASET.parents[1], capture_output=True).returncode == 2
    assert output.read_bytes() == original
    changed = command + ["--threshold", "0.3"]
    assert subprocess.run(changed, cwd=DATASET.parents[1], capture_output=True).returncode == 2