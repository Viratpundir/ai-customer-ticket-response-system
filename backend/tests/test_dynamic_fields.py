from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'dynamic_fields_test.db'}")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def field_payload(**overrides: object) -> dict[str, object]:
    return {
        "field_name": "contact_reason",
        "field_label": "Contact reason",
        "field_type": "text",
        **overrides,
    }


@pytest.mark.parametrize(
    ("field_type", "configuration"),
    [
        ("text", {"default_value": "General"}),
        ("textarea", {"placeholder": "Add details"}),
        ("number", {"default_value": 3.5}),
        ("dropdown", {"options": ["account", "billing"], "default_value": "billing"}),
        ("date", {"default_value": "2025-01-15"}),
        ("checkbox", {"default_value": True}),
    ],
)
def test_create_dynamic_field_types(
    client: TestClient, field_type: str, configuration: dict[str, object]
) -> None:
    response = client.post(
        "/api/fields",
        json=field_payload(field_name=f"field_{field_type}", field_type=field_type, **configuration),
    )

    assert response.status_code == 201
    assert response.json()["field_type"] == field_type


def test_list_fields_is_ordered_and_can_include_inactive(client: TestClient) -> None:
    first = client.post(
        "/api/fields", json=field_payload(field_name="second", display_order=20)
    ).json()
    client.post("/api/fields", json=field_payload(field_name="first", display_order=10))
    client.delete(f"/api/fields/{first['id']}")

    active_fields = client.get("/api/fields").json()
    all_fields = client.get("/api/fields", params={"include_inactive": True}).json()

    assert [field["field_name"] for field in active_fields] == ["first"]
    assert [field["field_name"] for field in all_fields] == ["first", "second"]
    assert all_fields[1]["is_active"] is False


def test_get_field_by_id(client: TestClient) -> None:
    created = client.post("/api/fields", json=field_payload()).json()

    response = client.get(f"/api/fields/{created['id']}")

    assert response.status_code == 200
    assert response.json()["field_name"] == "contact_reason"


def test_get_missing_field_returns_404(client: TestClient) -> None:
    response = client.get("/api/fields/999")

    assert response.status_code == 404


def test_duplicate_field_name_returns_conflict(client: TestClient) -> None:
    client.post("/api/fields", json=field_payload())

    response = client.post("/api/fields", json=field_payload(field_label="Other label"))

    assert response.status_code == 409


def test_patch_field_updates_configuration(client: TestClient) -> None:
    created = client.post("/api/fields", json=field_payload()).json()

    response = client.patch(
        f"/api/fields/{created['id']}",
        json={"field_label": "Reason for contact", "display_order": 5},
    )

    assert response.status_code == 200
    assert response.json()["field_label"] == "Reason for contact"
    assert response.json()["display_order"] == 5
    assert response.json()["field_name"] == "contact_reason"


def test_patch_dropdown_rejects_removing_all_options(client: TestClient) -> None:
    created = client.post(
        "/api/fields",
        json=field_payload(field_type="dropdown", options=["account", "billing"]),
    ).json()

    response = client.patch(f"/api/fields/{created['id']}", json={"options": None})

    assert response.status_code == 422


def test_patch_rejects_duplicate_name_and_empty_patch(client: TestClient) -> None:
    first = client.post("/api/fields", json=field_payload(field_name="first")).json()
    second = client.post("/api/fields", json=field_payload(field_name="second")).json()

    duplicate = client.patch(
        f"/api/fields/{second['id']}", json={"field_name": "first"}
    )
    empty = client.patch(f"/api/fields/{first['id']}", json={})

    assert duplicate.status_code == 409
    assert empty.status_code == 422


def test_delete_deactivates_instead_of_removing_field(client: TestClient) -> None:
    created = client.post("/api/fields", json=field_payload()).json()

    response = client.delete(f"/api/fields/{created['id']}")
    retained = client.get(f"/api/fields/{created['id']}")

    assert response.status_code == 204
    assert retained.status_code == 200
    assert retained.json()["is_active"] is False


@pytest.mark.parametrize(
    "payload",
    [
        {"field_type": "email"},
        {"field_type": "dropdown"},
        {"field_type": "dropdown", "options": []},
        {"field_type": "dropdown", "options": ["A", "a"]},
        {"field_type": "text", "options": ["unexpected"]},
        {"field_type": "checkbox", "default_value": "yes"},
        {"field_type": "number", "default_value": True},
        {"field_type": "date", "default_value": "not-a-date"},
        {"field_name": "Invalid-Name"},
        {"display_order": -1},
        {"unexpected": "value"},
    ],
)
def test_create_rejects_invalid_field_configuration(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post("/api/fields", json=field_payload(**payload))

    assert response.status_code == 422


def test_delete_missing_field_returns_404(client: TestClient) -> None:
    response = client.delete("/api/fields/999")

    assert response.status_code == 404