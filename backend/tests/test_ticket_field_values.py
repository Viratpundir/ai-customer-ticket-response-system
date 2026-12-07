from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.core.config import Settings
from app.main import create_app
from app.models.ticket_field_value import TicketFieldValue


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'ticket_field_values_test.db'}")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def create_field(client: TestClient, **overrides: object) -> dict[str, object]:
    payload = {
        "field_name": "contact_reason",
        "field_label": "Contact reason",
        "field_type": "text",
    }
    response = client.post("/api/fields", json={**payload, **overrides})
    assert response.status_code == 201
    return response.json()


def create_ticket(
    client: TestClient, custom_fields: dict[str, object] | None = None
) -> dict[str, object]:
    payload: dict[str, object] = {
        "customer_name": "Morgan Patel",
        "subject": "Question about my account",
        "description": "I need help with an account setting.",
        "category": "account_access",
        "priority": "medium",
    }
    if custom_fields is not None:
        payload["custom_fields"] = custom_fields
    response = client.post("/api/tickets", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


def test_ticket_create_persists_custom_field_values(client: TestClient) -> None:
    create_field(client, required=True)
    create_field(
        client,
        field_name="contact_channel",
        field_label="Contact channel",
        field_type="dropdown",
        options=["email", "phone"],
        default_value="email",
    )

    ticket = create_ticket(client, {"contact_reason": "  account settings  "})
    response = client.get(f"/api/tickets/{ticket['id']}/fields")

    assert response.status_code == 200
    values = {item["field_name"]: item["field_value"] for item in response.json()["custom_fields"]}
    assert values == {"contact_reason": "account settings", "contact_channel": "email"}
    assert "custom_fields" not in ticket


def test_required_dynamic_field_is_enforced_atomically(client: TestClient) -> None:
    create_field(client, required=True)

    response = client.post(
        "/api/tickets",
        json={
            "customer_name": "Morgan Patel",
            "subject": "Question",
            "description": "Description",
            "category": "account_access",
            "priority": "medium",
        },
    )

    assert response.status_code == 422
    assert client.get("/api/tickets").json()["total"] == 0


def test_required_field_with_default_is_applied(client: TestClient) -> None:
    create_field(client, required=True, default_value="general")

    ticket = create_ticket(client)
    response = client.get(f"/api/tickets/{ticket['id']}/fields")

    assert response.status_code == 200
    assert response.json()["custom_fields"][0]["field_value"] == "general"


@pytest.mark.parametrize(
    ("configuration", "value"),
    [
        ({"field_type": "dropdown", "options": ["email", "phone"]}, "chat"),
        ({"field_type": "number"}, "not-a-number"),
        ({"field_type": "checkbox"}, "yes"),
        ({"field_type": "date"}, "2025-02-30"),
    ],
)
def test_ticket_create_rejects_values_not_matching_field_type(
    client: TestClient, configuration: dict[str, object], value: object
) -> None:
    field = create_field(client, **configuration)

    response = client.post(
        "/api/tickets",
        json={
            "customer_name": "Morgan Patel",
            "subject": "Question",
            "description": "Description",
            "category": "account_access",
            "priority": "medium",
            "custom_fields": {field["field_name"]: value},
        },
    )

    assert response.status_code == 422
    assert client.get("/api/tickets").json()["total"] == 0


def test_values_for_unknown_or_inactive_fields_are_rejected(client: TestClient) -> None:
    field = create_field(client)
    client.delete(f"/api/fields/{field['id']}")

    response = client.post(
        "/api/tickets",
        json={
            "customer_name": "Morgan Patel",
            "subject": "Question",
            "description": "Description",
            "category": "account_access",
            "priority": "medium",
            "custom_fields": {
                "contact_reason": "account",
                "unknown_field": "value",
            },
        },
    )

    assert response.status_code == 422
    assert client.get("/api/tickets").json()["total"] == 0


def test_existing_ticket_without_custom_values_returns_empty_list(
    client: TestClient,
) -> None:
    ticket = create_ticket(client)

    response = client.get(f"/api/tickets/{ticket['id']}/fields")

    assert response.status_code == 200
    assert response.json() == {"ticket_id": ticket["id"], "custom_fields": []}


def test_patch_ticket_values_upserts_and_retrieves_values(client: TestClient) -> None:
    create_field(client)
    ticket = create_ticket(client)

    first = client.patch(
        f"/api/tickets/{ticket['id']}/fields",
        json={"custom_fields": {"contact_reason": "Account"}},
    )
    second = client.patch(
        f"/api/tickets/{ticket['id']}/fields",
        json={"custom_fields": {"contact_reason": "Updated account reason"}},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert len(second.json()["custom_fields"]) == 1
    assert second.json()["custom_fields"][0]["field_value"] == "Updated account reason"


def test_field_change_invalidates_ticket_review_token(client: TestClient) -> None:
    create_field(client)
    ticket = create_ticket(client, {"contact_reason": "Before review"})
    changed = client.patch(f"/api/tickets/{ticket['id']}/fields", json={"custom_fields": {"contact_reason": "Changed after review"}})
    assert changed.status_code == 200
    current = client.get(f"/api/tickets/{ticket['id']}").json()
    assert current["review_token"] != ticket["review_token"]
    approval = client.post(f"/api/tickets/{ticket['id']}/final-response", json={"final_response": "Approved text", "expected_review_token": ticket["review_token"]})
    assert approval.status_code == 409
    assert client.get(f"/api/tickets/{ticket['id']}").json()["final_response"] is None


def test_partial_value_patch_does_not_reset_other_values_to_defaults(
    client: TestClient,
) -> None:
    create_field(client, required=True)
    create_field(
        client,
        field_name="contact_channel",
        field_label="Contact channel",
        field_type="dropdown",
        options=["email", "phone"],
        default_value="email",
    )
    ticket = create_ticket(client, {"contact_reason": "Account", "contact_channel": "phone"})

    response = client.patch(
        f"/api/tickets/{ticket['id']}/fields",
        json={"custom_fields": {"contact_reason": "Updated"}},
    )
    values = {
        item["field_name"]: item["field_value"]
        for item in response.json()["custom_fields"]
    }

    assert response.status_code == 200
    assert values == {"contact_reason": "Updated", "contact_channel": "phone"}


def test_patch_values_rejects_invalid_and_inactive_fields(client: TestClient) -> None:
    field = create_field(client)
    ticket = create_ticket(client)

    unknown = client.patch(
        f"/api/tickets/{ticket['id']}/fields",
        json={"custom_fields": {"missing": "value"}},
    )
    client.delete(f"/api/fields/{field['id']}")
    inactive = client.patch(
        f"/api/tickets/{ticket['id']}/fields",
        json={"custom_fields": {"contact_reason": "value"}},
    )

    assert unknown.status_code == 422
    assert inactive.status_code == 422


def test_field_configuration_cannot_invalidate_stored_values(client: TestClient) -> None:
    field = create_field(
        client,
        field_type="dropdown",
        options=["email", "phone"],
    )
    ticket = create_ticket(client, {"contact_reason": "email"})

    removing_saved_option = client.patch(
        f"/api/fields/{field['id']}", json={"options": ["phone"]}
    )
    changing_type = client.patch(
        f"/api/fields/{field['id']}", json={"field_type": "text", "options": None}
    )
    values = client.get(f"/api/tickets/{ticket['id']}/fields").json()

    assert removing_saved_option.status_code == 422
    assert changing_type.status_code == 422
    assert values["custom_fields"][0]["field_value"] == "email"


def test_ticket_field_value_endpoints_return_404_for_missing_ticket(
    client: TestClient,
) -> None:
    get_response = client.get("/api/tickets/999/fields")
    patch_response = client.patch(
        "/api/tickets/999/fields", json={"custom_fields": {}}
    )

    assert get_response.status_code == 404
    assert patch_response.status_code == 404


def test_ticket_delete_cascades_field_values(client: TestClient) -> None:
    create_field(client)
    ticket = create_ticket(client, {"contact_reason": "Account access"})

    response = client.delete(f"/api/tickets/{ticket['id']}")
    with client.app.state.session_factory() as session:
        value_count = session.scalar(
            select(func.count()).select_from(TicketFieldValue)
        )

    assert response.status_code == 204
    assert value_count == 0