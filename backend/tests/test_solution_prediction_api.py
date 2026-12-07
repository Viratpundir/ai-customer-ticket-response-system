from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.models.ticket import Ticket
from app.services.solution_model import load_dataset, save_model, train_model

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