from collections.abc import Iterator
from pathlib import Path
from datetime import datetime, timezone
import json

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.models.ticket import Ticket
from app.models.solution_prediction import SolutionPredictionRun
from app.services.solution_model import load_dataset, load_model, save_model, split_examples, train_model

DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "solution_training_v1.json"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    version, digest, examples, _ = load_dataset(DATASET)
    artifact = tmp_path / "model.json"
    save_model(train_model(examples, dataset_version=version, dataset_sha256=digest), artifact)
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'test.db'}", solution_model_path=artifact)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def create_ticket(client: TestClient, subject: str = "Forgot account password", description: str = "I forgot my password and need to reset it to access my account.") -> dict:
    response = client.post("/api/tickets", json={"customer_name": "Synthetic Customer", "subject": subject, "description": description, "category": "general_inquiry", "priority": "medium"})
    assert response.status_code == 201
    return response.json()


def test_prediction_persists_solution_and_provenance_without_changing_category(client):
    ticket = create_ticket(client)
    response = client.post(f"/api/tickets/{ticket['id']}/predict-solution")
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["abstained"] is False
    assert prediction["predicted_solution"]
    assert prediction["model_name"] == "synthetic-support-tfidf-nearest-neighbor"
    assert prediction["prediction_method"] == "tfidf_word_character_cosine_nearest_neighbor"
    assert prediction["dataset_version"] == "synthetic-support-solutions-v1"
    assert prediction["matched_example_ids"]
    assert prediction["matches_current_input"] is True
    assert prediction["is_current_suggestion"] is True
    stored = client.get("/api/tickets").json()["tickets"][0]
    assert stored["predicted_solution"] == prediction["predicted_solution"]
    assert stored["category"] == "general_inquiry"
    assert stored["final_response"] is None
    assert client.get(f"/api/tickets/{ticket['id']}/solution-prediction").json() == prediction


def test_prediction_marks_provenance_stale_after_ticket_edit(client):
    ticket = create_ticket(client)
    assert client.post(f"/api/tickets/{ticket['id']}/predict-solution").status_code == 200
    assert client.patch(f"/api/tickets/{ticket['id']}", json={"subject": "Different issue"}).status_code == 200
    assert client.get(f"/api/tickets/{ticket['id']}/solution-prediction").json()["matches_current_input"] is False
    assert client.get(f"/api/tickets/{ticket['id']}/solution-prediction").json()["is_current_suggestion"] is False


def test_rule_based_suggestion_does_not_claim_ml_provenance(client):
    ticket = create_ticket(client)
    assert client.post(f"/api/tickets/{ticket['id']}/predict-solution").status_code == 200
    assert client.post(f"/api/tickets/{ticket['id']}/generate-solution").status_code == 200
    latest = client.get(f"/api/tickets/{ticket['id']}/solution-prediction").json()
    assert latest["is_current_suggestion"] is False


@pytest.mark.parametrize("endpoint", ["generate-solution", "generate-response"])
def test_rule_actions_preserve_historical_ml_output_and_metadata(client, endpoint):
    ticket = create_ticket(client)
    prediction = client.post(f"/api/tickets/{ticket['id']}/predict-solution").json()
    assert client.post(f"/api/tickets/{ticket['id']}/{endpoint}").status_code == 200
    latest = client.get(f"/api/tickets/{ticket['id']}/solution-prediction").json()
    assert latest["is_current_suggestion"] is False
    for field in (
        "id", "ticket_id", "predicted_solution", "model_name", "model_version",
        "prediction_method", "dataset_version", "dataset_sha256", "similarity",
        "similarity_threshold", "abstained", "matched_example_ids", "created_at",
    ):
        assert latest[field] == prediction[field]


def test_identical_rule_text_still_supersedes_ml_provenance(client, monkeypatch):
    from app.schemas.ticket import SolutionSuggestion
    from app.services import ticket_intelligence

    ticket = create_ticket(client)
    prediction = client.post(f"/api/tickets/{ticket['id']}/predict-solution").json()
    monkeypatch.setattr(ticket_intelligence, "suggest_solution", lambda *_args: SolutionSuggestion(predicted_solution=prediction["predicted_solution"]))
    assert client.post(f"/api/tickets/{ticket['id']}/generate-solution").status_code == 200
    latest = client.get(f"/api/tickets/{ticket['id']}/solution-prediction").json()
    assert latest["is_current_suggestion"] is False


def test_model_health_reports_availability_without_exposing_paths(client, tmp_path):
    health = client.get("/api/ml/solution/health").json()
    assert health["available"] is True
    assert health["model_name"] == "synthetic-support-tfidf-nearest-neighbor"
    client.app.state.settings.solution_model_path = tmp_path / "missing.json"
    response = client.get("/api/ml/solution/health")
    assert response.status_code == 200
    assert response.json()["available"] is False
    assert str(tmp_path) not in response.text


def test_candidate_switch_preserves_legacy_runs_and_rule_actions_cannot_rewrite_metadata(client, tmp_path):
    legacy_path = client.app.state.settings.solution_model_path
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    legacy["model_version"] = "1"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    ticket = create_ticket(client)
    old = client.post(f"/api/tickets/{ticket['id']}/predict-solution").json()
    assert old["model_version"] == "1"
    version, digest, examples, _ = load_dataset(DATASET.with_name("solution_training_v2.json"))
    training, _ = split_examples(examples)
    path = tmp_path / "candidate.json"
    save_model(train_model(training, dataset_version=version, dataset_sha256=digest), path)
    client.app.state.settings.solution_model_path = path
    before = datetime.now(timezone.utc)
    response = client.post(f"/api/tickets/{ticket['id']}/predict-solution")
    after = datetime.now(timezone.utc)
    assert response.status_code == 200
    current = response.json()
    assert current["model_version"] == load_model(path).model_version != old["model_version"]
    assert current["dataset_version"] == version and current["dataset_sha256"] == digest
    timestamp = datetime.fromisoformat(current["created_at"].replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    assert before <= timestamp <= after
    assert client.get("/api/ml/solution/health").json()["model_version"] == current["model_version"]
    assert client.post(f"/api/tickets/{ticket['id']}/generate-solution").status_code == 200
    latest = client.get(f"/api/tickets/{ticket['id']}/solution-prediction").json()
    for field in ("model_version", "dataset_version", "dataset_sha256", "created_at", "predicted_solution"):
        assert latest[field] == current[field]
    with client.app.state.session_factory() as session:
        historical = session.get(SolutionPredictionRun, old["id"])
        assert historical.model_version == "1"
        assert historical.dataset_version == old["dataset_version"]
        assert historical.predicted_solution == old["predicted_solution"]


def test_abstention_does_not_overwrite_existing_suggestion(client):
    ticket = create_ticket(client, "Garden watering", "How often should I water tomato plants in summer?")
    prior = client.post(f"/api/tickets/{ticket['id']}/generate-solution").json()["predicted_solution"]
    response = client.post(f"/api/tickets/{ticket['id']}/predict-solution")
    assert response.status_code == 200
    assert response.json()["abstained"] is True
    assert response.json()["predicted_solution"] is None
    assert response.json()["matched_example_ids"] == []
    assert client.get("/api/tickets").json()["tickets"][0]["predicted_solution"] == prior


def test_missing_ticket_and_prediction_return_404(client):
    assert client.post("/api/tickets/999/predict-solution").status_code == 404
    assert client.get("/api/tickets/999/solution-prediction").status_code == 404
    ticket = create_ticket(client)
    assert client.get(f"/api/tickets/{ticket['id']}/solution-prediction").status_code == 404


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_or_corrupt_model_fails_without_overwriting_ticket(client, tmp_path, corrupt):
    ticket = create_ticket(client)
    path = tmp_path / "bad-model.json"
    if corrupt:
        path.write_text("{invalid", encoding="utf-8")
    client.app.state.settings.solution_model_path = path
    response = client.post(f"/api/tickets/{ticket['id']}/predict-solution")
    assert response.status_code == 503
    assert response.json()["detail"] == "Local solution model is unavailable."
    assert client.get("/api/tickets").json()["tickets"][0]["predicted_solution"] is None


def test_concurrent_ticket_edit_is_not_overwritten(client, monkeypatch):
    from app.services import solution_prediction

    ticket = create_ticket(client)
    real_model = solution_prediction.get_solution_model(client.app.state.settings.solution_model_path)

    class ConcurrentModel:
        model_version = real_model.model_version
        dataset_version = real_model.dataset_version
        dataset_sha256 = real_model.dataset_sha256
        threshold = real_model.threshold

        def predict(self, subject, description):
            result = real_model.predict(subject, description)
            with client.app.state.session_factory() as session:
                record = session.get(Ticket, ticket["id"])
                record.subject = "Changed concurrently"
                session.commit()
            return result

    monkeypatch.setattr(solution_prediction, "get_solution_model", lambda _path: ConcurrentModel())
    response = client.post(f"/api/tickets/{ticket['id']}/predict-solution")
    assert response.status_code == 409
    stored = client.get("/api/tickets").json()["tickets"][0]
    assert stored["subject"] == "Changed concurrently"
    assert stored["predicted_solution"] is None
    assert client.get(f"/api/tickets/{ticket['id']}/solution-prediction").status_code == 404


def select_saved(client, ticket_id, reference):
    current = client.get(f"/api/tickets/{ticket_id}").json()
    return client.post(f"/api/tickets/{ticket_id}/active-suggestion", json={
        "suggestion": reference, "expected_review_token": current["review_token"],
    })


def test_ml_rule_switching_survives_restart_without_rewriting_history(client):
    from app.models.solution_prediction import SolutionPredictionRun
    from sqlalchemy import select

    ticket = create_ticket(client)
    ticket_id = ticket["id"]
    prediction = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
    ml_ref = {"source": "local_ml", "prediction_run_id": prediction["id"]}
    client.post(f"/api/tickets/{ticket_id}/generate-solution")
    ruled = client.get(f"/api/tickets/{ticket_id}").json()
    rule_ref = ruled["solution_provenance"]["active"]
    rule = ruled["solution_provenance"]["last_rule_suggestion"]
    assert rule_ref == {"source": "rule_based", "rule_result_id": rule["result_id"]}
    assert ruled["last_ml_suggestion"]["predicted_solution"] == prediction["predicted_solution"]
    assert ruled["active_ml_prediction"] is None
    assert ruled["rule_suggestion_matches_current_input"] is True
    switched = select_saved(client, ticket_id, ml_ref)
    assert switched.status_code == 200
    assert switched.json()["solution_provenance"]["last_rule_suggestion"] == rule
    assert switched.json()["active_ml_prediction"]["is_current_suggestion"] is True
    assert select_saved(client, ticket_id, rule_ref).status_code == 200
    with TestClient(create_app(client.app.state.settings)) as restarted:
        restored = restarted.get(f"/api/tickets/{ticket_id}").json()
        assert restored["solution_provenance"]["active"] == rule_ref
        assert restored["predicted_solution"] == rule["text"]
        assert restored["last_ml_suggestion"]["id"] == prediction["id"]
    with client.app.state.session_factory() as session:
        runs = list(session.scalars(select(SolutionPredictionRun)))
        assert len(runs) == 1
        for field in ("model_name", "model_version", "prediction_method", "dataset_version", "dataset_sha256", "predicted_solution", "similarity", "similarity_threshold", "matched_example_ids"):
            assert getattr(runs[0], field) == prediction[field]
    latest = client.get(f"/api/tickets/{ticket_id}/solution-prediction").json()
    assert latest["created_at"] == prediction["created_at"]


def test_rule_then_ml_preserves_rule_and_last_accepted_after_abstention(client, monkeypatch):
    from app.services import solution_prediction
    from app.services.solution_model import SolutionPrediction

    ticket_id = create_ticket(client)["id"]
    client.post(f"/api/tickets/{ticket_id}/generate-solution")
    rule = client.get(f"/api/tickets/{ticket_id}").json()["solution_provenance"]["last_rule_suggestion"]
    prediction = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
    model = solution_prediction.get_solution_model(client.app.state.settings.solution_model_path)
    monkeypatch.setattr(model, "predict", lambda *_args: SolutionPrediction(None, 0.0, True, [], []))
    abstained = client.post(f"/api/tickets/{ticket_id}/predict-solution")
    assert abstained.status_code == 200
    assert abstained.json()["abstained"] is True
    saved = client.get(f"/api/tickets/{ticket_id}").json()
    assert saved["solution_provenance"]["last_rule_suggestion"] == rule
    assert saved["solution_provenance"]["active"]["prediction_run_id"] == prediction["id"]
    assert saved["active_ml_prediction"]["id"] == prediction["id"]
    assert saved["last_ml_suggestion"]["id"] == prediction["id"]
    assert saved["active_ml_prediction"]["is_current_suggestion"] is True
    assert client.get(f"/api/tickets/{ticket_id}/solution-prediction").json()["id"] == abstained.json()["id"]


def test_selecting_an_older_ml_run_does_not_relabel_the_latest_attempt(client):
    ticket_id = create_ticket(client)["id"]
    first = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
    latest = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
    assert first["id"] != latest["id"]
    selected = select_saved(client, ticket_id, {"source": "local_ml", "prediction_run_id": first["id"]})
    assert selected.status_code == 200
    restored = selected.json()
    assert restored["active_ml_prediction"] == first
    assert restored["last_ml_suggestion"]["id"] == latest["id"]
    assert restored["last_ml_suggestion"]["is_current_suggestion"] is False
    assert restored["last_ml_suggestion"]["created_at"] == latest["created_at"]
    assert client.get(f"/api/tickets/{ticket_id}/solution-prediction").json() == restored["last_ml_suggestion"]


def test_same_text_source_switch_invalidates_review_and_repeated_selection_is_noop(client, monkeypatch):
    from app.schemas.ticket import SolutionSuggestion
    from app.services import ticket_intelligence

    ticket_id = create_ticket(client)["id"]
    prediction = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
    monkeypatch.setattr(ticket_intelligence, "suggest_solution", lambda *_args: SolutionSuggestion(predicted_solution=prediction["predicted_solution"]))
    client.post(f"/api/tickets/{ticket_id}/generate-solution")
    reviewed = client.get(f"/api/tickets/{ticket_id}").json()
    ml_ref = {"source": "local_ml", "prediction_run_id": prediction["id"]}
    switched = select_saved(client, ticket_id, ml_ref).json()
    assert switched["predicted_solution"] == reviewed["predicted_solution"]
    assert switched["review_token"] != reviewed["review_token"]
    assert switched["updated_at"] != reviewed["updated_at"]
    assert select_saved(client, ticket_id, ml_ref).json() == switched
    assert client.post(f"/api/tickets/{ticket_id}/final-response", json={
        "final_response": "Human response", "expected_review_token": reviewed["review_token"],
    }).status_code == 409


@pytest.mark.parametrize("kind", ["cross_ticket", "abstained", "stale_ml", "stale_rule", "missing_rule"])
def test_invalid_or_stale_suggestion_selection_does_not_change_ticket(client, kind):
    ticket_id = create_ticket(client)["id"]
    prediction = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
    reference = {"source": "local_ml", "prediction_run_id": prediction["id"]}
    if kind == "cross_ticket":
        other_id = create_ticket(client)["id"]
        other = client.post(f"/api/tickets/{other_id}/predict-solution").json()
        reference["prediction_run_id"] = other["id"]
    elif kind == "abstained":
        client.patch(f"/api/tickets/{ticket_id}", json={"subject": "Garden watering", "description": "How often should I water tomato plants in summer?"})
        abstained = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
        assert abstained["abstained"] is True
        reference["prediction_run_id"] = abstained["id"]
    elif kind == "stale_ml":
        client.patch(f"/api/tickets/{ticket_id}", json={"subject": "Changed ticket"})
    elif kind == "stale_rule":
        client.post(f"/api/tickets/{ticket_id}/generate-solution")
        reference = client.get(f"/api/tickets/{ticket_id}").json()["solution_provenance"]["active"]
        client.patch(f"/api/tickets/{ticket_id}", json={"category": "billing"})
    else:
        reference = {"source": "rule_based", "rule_result_id": "not-a-saved-result"}
    before = client.get(f"/api/tickets/{ticket_id}").json()
    assert select_saved(client, ticket_id, reference).status_code == 409
    assert client.get(f"/api/tickets/{ticket_id}").json() == before


def test_template_input_and_final_approval_retain_separate_suggestion_references(client):
    ticket_id = create_ticket(client)["id"]
    prediction = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
    client.post(f"/api/tickets/{ticket_id}/generate-response")
    drafted = client.get(f"/api/tickets/{ticket_id}").json()
    use = drafted["generated_response_suggestion"]
    assert use["relationship"] == "template_input"
    assert use["suggestion"] == drafted["solution_provenance"]["active"]
    assert use["suggestion_text"] in drafted["generated_response"]
    selected = select_saved(client, ticket_id, {"source": "local_ml", "prediction_run_id": prediction["id"]}).json()
    approved = client.post(f"/api/tickets/{ticket_id}/final-response", json={
        "final_response": "Independently human-edited response.",
        "expected_review_token": selected["review_token"],
    })
    assert approved.status_code == 200
    saved = approved.json()["solution_provenance"]
    assert saved["generated_response"] == use
    assert saved["final_response"]["relationship"] == "active_at_approval"
    assert saved["final_response"]["suggestion"] == selected["solution_provenance"]["active"]
    assert saved["final_response"]["suggestion_text"] == prediction["predicted_solution"]
    client.post(f"/api/tickets/{ticket_id}/generate-solution")
    after = client.get(f"/api/tickets/{ticket_id}").json()
    assert after["solution_provenance"]["final_response"] == saved["final_response"]
    assert after["generated_response_suggestion"] == use
    assert after["solution_provenance"]["last_rule_suggestion"]["result_id"] != use["rule_suggestion"]["result_id"]
    with client.app.state.session_factory() as session:
        record = session.get(Ticket, ticket_id)
        record.generated_response = "A different draft, not this template result."
        session.commit()
    assert client.get(f"/api/tickets/{ticket_id}").json()["generated_response_suggestion"] is None


def test_origin_only_race_rolls_back_new_prediction_and_preserves_old_run(client, monkeypatch):
    from app.schemas.ticket import SolutionSuggestion
    from app.services import solution_prediction, ticket_intelligence
    from app.models.solution_prediction import SolutionPredictionRun
    from sqlalchemy import func, select, update

    ticket_id = create_ticket(client)["id"]
    prediction = client.post(f"/api/tickets/{ticket_id}/predict-solution").json()
    with client.app.state.session_factory() as session:
        before = session.get(Ticket, ticket_id)
        previous_time = before.updated_at
    monkeypatch.setattr(ticket_intelligence, "suggest_solution", lambda *_args: SolutionSuggestion(predicted_solution=prediction["predicted_solution"]))
    model = solution_prediction.get_solution_model(client.app.state.settings.solution_model_path)
    real_predict = model.predict

    def raced_predict(*args):
        result = real_predict(*args)
        assert client.post(f"/api/tickets/{ticket_id}/generate-solution").status_code == 200
        with client.app.state.session_factory() as session:
            session.execute(update(Ticket).where(Ticket.id == ticket_id).values(updated_at=previous_time))
            session.commit()
        return result

    monkeypatch.setattr(model, "predict", raced_predict)
    assert client.post(f"/api/tickets/{ticket_id}/predict-solution").status_code == 409
    with client.app.state.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(SolutionPredictionRun)) == 1
    saved = client.get(f"/api/tickets/{ticket_id}").json()
    assert saved["solution_provenance"]["active"]["source"] == "rule_based"
    assert saved["last_ml_suggestion"]["id"] == prediction["id"]
    assert saved["last_ml_suggestion"]["created_at"] == prediction["created_at"]