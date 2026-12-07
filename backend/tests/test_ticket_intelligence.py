from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.ticket_intelligence import (
    classify_category,
    draft_customer_response,
    predict_priority,
    suggest_solution,
)


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'intelligence_test.db'}")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def create_ticket(client: TestClient, **overrides: str) -> dict[str, object]:
    payload = {
        "customer_name": "Jordan Lee",
        "subject": "Password reset does not work",
        "description": "The reset link returns an error when I try to sign in.",
        "category": "general_inquiry",
        "priority": "low",
    }
    response = client.post("/api/tickets", json={**payload, **overrides})
    assert response.status_code == 201
    return response.json()


def test_category_classification_returns_supported_category_and_score() -> None:
    result = classify_category(
        "Unexpected invoice charge", "I was charged twice for my subscription."
    )

    assert result.predicted_category == "billing"
    assert 0.0 <= result.confidence_score <= 1.0


def test_unmatched_category_uses_general_inquiry_fallback() -> None:
    result = classify_category("Hello", "I have a question.")

    assert result.predicted_category == "general_inquiry"
    assert result.confidence_score == 0.2


def test_priority_prediction_recognizes_critical_signals() -> None:
    result = predict_priority(
        "Account compromised", "I noticed a security breach.", "account_access"
    )

    assert result.predicted_priority == "critical"
    assert result.confidence_score == 0.9


@pytest.mark.parametrize("description", [None, "", "  "])
def test_missing_or_empty_description_returns_insufficient_information_solution(
    description: str | None,
) -> None:
    result = suggest_solution("Sign in issue", description, "account_access")

    assert "More information is needed" in result.predicted_solution


def test_response_draft_is_professional_and_uses_solution() -> None:
    result = draft_customer_response(
        "Jordan Lee",
        "Unable to sign in",
        "The sign-in page shows an error.",
        "account_access",
        "Please provide the exact error text so support can investigate.",
    )

    assert result.generated_response.startswith("Hello Jordan Lee,")
    assert "I'm sorry for the trouble." in result.generated_response
    assert "exact error text" in result.generated_response
    assert "Customer Support" in result.generated_response


@pytest.mark.parametrize("description", [None, "", "  "])
def test_missing_or_empty_description_response_requests_more_details(
    description: str | None,
) -> None:
    result = draft_customer_response(
        "Jordan Lee", "Support request", description, "general_inquiry", ""
    )

    assert "please share what you were trying to do" in result.generated_response


@pytest.mark.parametrize(
    "endpoint",
    [
        "classify",
        "predict-priority",
        "generate-solution",
        "generate-response",
    ],
)
def test_ai_endpoint_returns_404_for_missing_ticket(
    client: TestClient, endpoint: str
) -> None:
    response = client.post(f"/api/tickets/999/{endpoint}")

    assert response.status_code == 404


def test_ai_endpoint_rejects_non_integer_ticket_id(client: TestClient) -> None:
    response = client.post("/api/tickets/not-an-id/classify")

    assert response.status_code == 422


def test_classification_endpoint_persists_category(client: TestClient) -> None:
    ticket = create_ticket(client)

    response = client.post(f"/api/tickets/{ticket['id']}/classify")
    stored_ticket = client.get("/api/tickets").json()["tickets"][0]

    assert response.status_code == 200
    assert response.json()["predicted_category"] == "account_access"
    assert stored_ticket["category"] == "account_access"


def test_priority_is_unchanged_until_prediction_is_explicit(client: TestClient) -> None:
    ticket = create_ticket(
        client,
        subject="Cannot sign in",
        description="I cannot access my account because the login returns an error.",
    )

    stored_before = client.get("/api/tickets").json()["tickets"][0]
    assert stored_before["priority"] == "low"

    response = client.post(f"/api/tickets/{ticket['id']}/predict-priority")
    stored_after = client.get("/api/tickets").json()["tickets"][0]

    assert response.status_code == 200
    assert response.json()["predicted_priority"] == "high"
    assert stored_after["priority"] == "high"


def test_critical_priority_prediction_is_persisted_and_readable(
    client: TestClient,
) -> None:
    ticket = create_ticket(
        client,
        subject="Account compromised",
        description="I noticed a security breach.",
    )

    response = client.post(f"/api/tickets/{ticket['id']}/predict-priority")
    listed_ticket = client.get("/api/tickets").json()["tickets"][0]

    assert response.status_code == 200
    assert response.json()["predicted_priority"] == "critical"
    assert listed_ticket["priority"] == "critical"


def test_solution_endpoint_persists_suggestion_and_category(client: TestClient) -> None:
    ticket = create_ticket(client)

    response = client.post(f"/api/tickets/{ticket['id']}/generate-solution")
    stored_ticket = client.get("/api/tickets").json()["tickets"][0]

    assert response.status_code == 200
    assert response.json()["predicted_solution"]
    assert stored_ticket["predicted_solution"] == response.json()["predicted_solution"]
    assert stored_ticket["category"] == "account_access"


def test_response_endpoint_persists_draft_and_solution(client: TestClient) -> None:
    ticket = create_ticket(client)

    response = client.post(f"/api/tickets/{ticket['id']}/generate-response")
    stored_ticket = client.get("/api/tickets").json()["tickets"][0]

    assert response.status_code == 200
    assert response.json()["generated_response"].startswith("Hello Jordan Lee,")
    assert stored_ticket["generated_response"] == response.json()["generated_response"]
    assert stored_ticket["predicted_solution"]
    assert stored_ticket["category"] == "account_access"


def test_existing_manual_priority_is_preserved_by_other_ai_operations(
    client: TestClient,
) -> None:
    ticket = create_ticket(client, priority="medium")

    client.post(f"/api/tickets/{ticket['id']}/classify")
    client.post(f"/api/tickets/{ticket['id']}/generate-solution")
    client.post(f"/api/tickets/{ticket['id']}/generate-response")
    stored_ticket = client.get("/api/tickets").json()["tickets"][0]

    assert stored_ticket["priority"] == "medium"