import json
import subprocess
import sys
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
)

DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "solution_training_v1.json"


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
    assert load_model(artifact).dataset_version == "synthetic-support-solutions-v1"
    repeated = subprocess.run(command, cwd=backend, capture_output=True, text=True, check=False)
    assert repeated.returncode == 2
    assert "already exists" in repeated.stdout
    evaluated = subprocess.run([sys.executable, "-B", "-m", "scripts.evaluate_solution_model"], cwd=backend, capture_output=True, text=True, check=False)
    assert evaluated.returncode == 0, evaluated.stderr
    assert json.loads(evaluated.stdout)["evaluation_examples"] > 0