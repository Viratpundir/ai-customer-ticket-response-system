from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'tickets_test.db'}")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def ticket_payload(**overrides: str) -> dict[str, str]:
    payload = {
        "customer_name": "Avery Chen",
        "subject": "Unable to sign in",
        "description": "The password reset link returns an error.",
        "category": "account_access",
        "priority": "high",
    }
    return {**payload, **overrides}


def test_create_ticket(client: TestClient) -> None:
    response = client.post("/api/tickets", json=ticket_payload())

    assert response.status_code == 201
    ticket = response.json()
    assert ticket["ticket_number"].startswith("TKT-")
    assert ticket["customer_name"] == "Avery Chen"
    assert ticket["status"] == "open"
    assert ticket["predicted_solution"] is None
    assert ticket["generated_response"] is None
    assert ticket["final_response"] is None
    assert ticket["created_at"]
    assert ticket["updated_at"]
    assert ticket["solution_provenance"] is None
    assert ticket["last_ml_suggestion"] is None
    assert ticket["active_ml_prediction"] is None


def test_list_tickets(client: TestClient) -> None:
    client.post("/api/tickets", json=ticket_payload(subject="First ticket"))
    client.post("/api/tickets", json=ticket_payload(subject="Second ticket"))

    response = client.get("/api/tickets")

    assert response.status_code == 200
    result = response.json()
    assert result["total"] == 2
    assert result["skip"] == 0
    assert result["limit"] == 10
    assert [ticket["subject"] for ticket in result["tickets"]] == [
        "Second ticket",
        "First ticket",
    ]


def test_get_ticket_by_id_returns_persisted_record_or_404(client: TestClient) -> None:
    created = client.post("/api/tickets", json=ticket_payload()).json()
    response = client.get(f"/api/tickets/{created['id']}")
    assert response.status_code == 200
    assert response.json() == created
    assert client.get("/api/tickets/999999").status_code == 404


def test_legacy_suggestion_is_not_given_invented_origin_or_timestamp(client):
    from app.models.ticket import Ticket

    ticket = create_ticket(client)
    with client.app.state.session_factory() as session:
        record = session.get(Ticket, ticket["id"])
        record.predicted_solution = "Legacy saved text without provenance."
        session.commit()
    current = client.get(f"/api/tickets/{ticket['id']}").json()
    assert current["solution_provenance"] is None
    assert current["active_ml_prediction"] is None
    approved = client.post(f"/api/tickets/{ticket['id']}/final-response", json={
        "final_response": "Human-only answer.", "expected_review_token": current["review_token"],
    }).json()
    assert approved["solution_provenance"]["active"] == {"source": "unknown"}
    assert approved["solution_provenance"]["last_rule_suggestion"] is None
    assert approved["solution_provenance"]["final_response"]["suggestion"] == {"source": "unknown"}


def test_provenance_migration_preserves_rows_indexes_and_verified_backup(tmp_path):
    import hashlib
    import sqlite3
    from contextlib import closing
    from sqlalchemy import inspect, text
    from app.db.session import create_database_engine
    from scripts.migrate_solution_provenance import migrate_solution_provenance

    path, backup, restored = (tmp_path / name for name in ("legacy.db", "backup.db", "restored.db"))
    engine = create_database_engine(f"sqlite:///{path}")
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE tickets (id INTEGER PRIMARY KEY, subject TEXT NOT NULL)"))
            connection.execute(text("CREATE INDEX ticket_subject_test ON tickets(subject)"))
            connection.execute(text("INSERT INTO tickets VALUES (7, 'Synthetic legacy ticket')"))
        with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(backup)) as target:
            source.backup(target)
            assert target.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        backup_hash = hashlib.sha256(backup.read_bytes()).hexdigest()
        assert migrate_solution_provenance(engine) is True
        assert migrate_solution_provenance(engine) is False
        assert next(c for c in inspect(engine).get_columns("tickets") if c["name"] == "solution_provenance")["nullable"] is True
        assert inspect(engine).get_indexes("tickets")[0]["name"] == "ticket_subject_test"
        with engine.connect() as connection:
            assert tuple(connection.execute(text("SELECT * FROM tickets")).one()) == (7, "Synthetic legacy ticket", None)
            assert connection.execute(text("PRAGMA integrity_check")).scalar() == "ok"
        assert hashlib.sha256(backup.read_bytes()).hexdigest() == backup_hash
        with closing(sqlite3.connect(backup)) as source, closing(sqlite3.connect(restored)) as target:
            source.backup(target)
            assert target.execute("SELECT * FROM tickets").fetchone() == (7, "Synthetic legacy ticket")
            assert "solution_provenance" not in [row[1] for row in target.execute("PRAGMA table_info(tickets)")]
    finally:
        engine.dispose()


def test_startup_refuses_unmigrated_database_without_schema_writes(tmp_path):
    from sqlalchemy import inspect, text
    from app.db.init_db import initialize_database
    from app.db.session import create_database_engine

    engine = create_database_engine(f"sqlite:///{tmp_path / 'old.db'}")
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE tickets (id INTEGER PRIMARY KEY)"))
        with pytest.raises(RuntimeError, match="migrate_solution_provenance"):
            initialize_database(engine)
        assert inspect(engine).get_table_names() == ["tickets"]
        assert [c["name"] for c in inspect(engine).get_columns("tickets")] == ["id"]
    finally:
        engine.dispose()


def test_ticket_pagination(client: TestClient) -> None:
    for subject in ("First", "Second", "Third"):
        client.post("/api/tickets", json=ticket_payload(subject=subject))

    response = client.get("/api/tickets", params={"skip": 1, "limit": 1})

    assert response.status_code == 200
    result = response.json()
    assert result["total"] == 3
    assert result["skip"] == 1
    assert result["limit"] == 1
    assert [ticket["subject"] for ticket in result["tickets"]] == ["Second"]


def test_ticket_search_filters_and_sorting_are_server_side(client: TestClient) -> None:
    first = client.post("/api/tickets", json=ticket_payload(customer_name="Synthetic Alpha", subject="VPN connection", priority="low")).json()
    second = client.post("/api/tickets", json=ticket_payload(customer_name="Synthetic Beta", subject="VPN issue", priority="critical")).json()
    client.post("/api/tickets", json=ticket_payload(customer_name="Other", subject="Invoice question", priority="high"))
    client.patch(f"/api/tickets/{first['id']}", json={"status": "resolved"})
    response = client.get("/api/tickets", params={"search": "vpn", "sort": "priority_high", "limit": 1})
    assert response.status_code == 200
    assert response.json()["total"] == 2
    assert response.json()["tickets"][0]["id"] == second["id"]
    filtered = client.get("/api/tickets", params={"search": "SYNTHETIC", "status": "resolved", "priority": "low"})
    assert filtered.json()["total"] == 1
    assert filtered.json()["tickets"][0]["id"] == first["id"]
    assert client.get("/api/tickets", params={"search": "%"}).json()["total"] == 0
    assert client.get("/api/tickets", params={"sort": "invalid"}).status_code == 422


def test_create_ticket_rejects_invalid_priority(client: TestClient) -> None:
    response = client.post(
        "/api/tickets", json=ticket_payload(priority="extreme")
    )

    assert response.status_code == 422


def test_create_ticket_requires_fields(client: TestClient) -> None:
    response = client.post("/api/tickets", json={"customer_name": "Avery Chen"})

    assert response.status_code == 422


@pytest.mark.parametrize("field", ["customer_name", "subject", "description", "category"])
def test_create_ticket_rejects_empty_strings(client: TestClient, field: str) -> None:
    response = client.post("/api/tickets", json=ticket_payload(**{field: "  "}))

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "length"),
    [
        ("customer_name", 201),
        ("subject", 301),
        ("description", 10001),
        ("category", 101),
    ],
)
def test_create_ticket_rejects_values_over_maximum_length(
    client: TestClient, field: str, length: int
) -> None:
    response = client.post(
        "/api/tickets", json=ticket_payload(**{field: "x" * length})
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("parameter", "value"), [("skip", -1), ("limit", 0), ("limit", 101)]
)
def test_list_tickets_rejects_out_of_range_pagination(
    client: TestClient, parameter: str, value: int
) -> None:
    response = client.get("/api/tickets", params={parameter: value})

    assert response.status_code == 422


def create_ticket(client: TestClient) -> dict[str, object]:
    response = client.post("/api/tickets", json=ticket_payload())
    assert response.status_code == 201
    return response.json()


def test_submit_final_response_resolves_ticket_and_preserves_ai_fields(
    client: TestClient,
) -> None:
    ticket = create_ticket(client)
    client.post(f"/api/tickets/{ticket['id']}/generate-solution")
    client.post(f"/api/tickets/{ticket['id']}/generate-response")
    before = client.get("/api/tickets").json()["tickets"][0]
    approved_response = "Please retry the password reset flow and reply with any error shown."

    response = client.post(
        f"/api/tickets/{ticket['id']}/final-response",
        json={"final_response": approved_response},
    )
    persisted = client.get("/api/tickets").json()["tickets"][0]

    assert response.status_code == 200
    assert response.json()["final_response"] == approved_response
    assert response.json()["status"] == "resolved"
    assert response.json()["updated_at"] != before["updated_at"]
    assert response.json()["generated_response"] == before["generated_response"]
    assert response.json()["predicted_solution"] == before["predicted_solution"]
    assert persisted["final_response"] == approved_response
    assert persisted["status"] == "resolved"


def test_submit_final_response_returns_not_found(client: TestClient) -> None:
    response = client.post(
        "/api/tickets/999/final-response",
        json={"final_response": "Approved response."},
    )

    assert response.status_code == 404


@pytest.mark.parametrize("final_response", ["", "  "])
def test_submit_final_response_rejects_empty_text(
    client: TestClient, final_response: str
) -> None:
    ticket = create_ticket(client)

    response = client.post(
        f"/api/tickets/{ticket['id']}/final-response",
        json={"final_response": final_response},
    )

    assert response.status_code == 422


def test_submit_final_response_rejects_oversized_text(client: TestClient) -> None:
    ticket = create_ticket(client)

    response = client.post(
        f"/api/tickets/{ticket['id']}/final-response",
        json={"final_response": "x" * 10001},
    )

    assert response.status_code == 422


def test_update_ticket_subject(client: TestClient) -> None:
    ticket = create_ticket(client)

    response = client.patch(
        f"/api/tickets/{ticket['id']}", json={"subject": "Updated subject"}
    )

    assert response.status_code == 200
    assert response.json()["subject"] == "Updated subject"
    assert response.json()["updated_at"] != ticket["updated_at"]


def test_update_ticket_status(client: TestClient) -> None:
    ticket = create_ticket(client)

    response = client.patch(
        f"/api/tickets/{ticket['id']}", json={"status": "in_progress"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "in_progress"


def test_update_ticket_changes_only_provided_fields(client: TestClient) -> None:
    ticket = create_ticket(client)

    response = client.patch(
        f"/api/tickets/{ticket['id']}", json={"subject": "New subject"}
    )

    updated = response.json()
    assert updated["customer_name"] == ticket["customer_name"]
    assert updated["description"] == ticket["description"]
    assert updated["category"] == ticket["category"]
    assert updated["priority"] == ticket["priority"]
    assert updated["status"] == ticket["status"]


@pytest.mark.parametrize(
    ("field", "value"), [("priority", "extreme"), ("status", "pending")]
)
def test_update_ticket_rejects_invalid_values(
    client: TestClient, field: str, value: str
) -> None:
    ticket = create_ticket(client)

    response = client.patch(
        f"/api/tickets/{ticket['id']}", json={field: value}
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"subject": "  "},
        {"priority": None},
        {"ticket_number": "TKT-CHANGED"},
        {"predicted_solution": "Client supplied value"},
        {"solution_provenance": {"active": {"source": "unknown"}}},
        {"active_ml_prediction": {"id": 1}},
    ],
)
def test_update_ticket_rejects_empty_null_or_protected_fields(
    client: TestClient, payload: dict[str, object]
) -> None:
    ticket = create_ticket(client)

    response = client.patch(f"/api/tickets/{ticket['id']}", json=payload)

    assert response.status_code == 422


def test_update_ticket_returns_not_found(client: TestClient) -> None:
    response = client.patch("/api/tickets/999", json={"subject": "Updated"})

    assert response.status_code == 404


def test_delete_ticket_removes_it_from_listing(client: TestClient) -> None:
    ticket = create_ticket(client)

    response = client.delete(f"/api/tickets/{ticket['id']}")
    listing = client.get("/api/tickets")

    assert response.status_code == 204
    assert response.content == b""
    assert listing.json()["total"] == 0
    assert listing.json()["tickets"] == []


def test_delete_ticket_returns_not_found(client: TestClient) -> None:
    response = client.delete("/api/tickets/999")

    assert response.status_code == 404


def test_final_response_is_idempotent_and_replacement_requires_explicit_version(client: TestClient) -> None:
    ticket = create_ticket(client)
    endpoint = f"/api/tickets/{ticket['id']}/final-response"
    first = client.post(endpoint, json={"final_response": "Approved response."}).json()
    repeated = client.post(endpoint, json={"final_response": "Approved response."})
    assert repeated.status_code == 200
    assert repeated.json()["updated_at"] == first["updated_at"]
    assert client.post(endpoint, json={"final_response": "Different response."}).status_code == 409
    assert client.post(endpoint, json={"final_response": "Different response.", "replace_existing": True}).status_code == 409
    replaced = client.post(endpoint, json={"final_response": "Different response.", "replace_existing": True, "expected_updated_at": first["updated_at"], "expected_review_token": first["review_token"]})
    assert replaced.status_code == 200
    assert replaced.json()["final_response"] == "Different response."


def test_final_response_rejects_stale_review_and_closed_ticket(client: TestClient) -> None:
    ticket = create_ticket(client)
    endpoint = f"/api/tickets/{ticket['id']}/final-response"
    assert client.patch(f"/api/tickets/{ticket['id']}", json={"subject": "Changed after review"}).status_code == 200
    assert client.post(endpoint, json={"final_response": "Approved response.", "expected_updated_at": ticket["updated_at"], "expected_review_token": ticket["review_token"]}).status_code == 409
    assert client.patch(f"/api/tickets/{ticket['id']}", json={"status": "closed"}).status_code == 200
    assert client.post(endpoint, json={"final_response": "Approved response."}).status_code == 409


def test_changed_draft_requires_renewed_review_and_retry_is_idempotent(client: TestClient) -> None:
    ticket = create_ticket(client)
    endpoint = f"/api/tickets/{ticket['id']}/final-response"
    assert client.post(f"/api/tickets/{ticket['id']}/generate-response").status_code == 200
    stale = {"final_response": "My preserved human edit.", "expected_updated_at": ticket["updated_at"], "expected_review_token": ticket["review_token"]}
    assert client.post(endpoint, json=stale).status_code == 409
    refreshed = client.get(f"/api/tickets/{ticket['id']}").json()
    assert refreshed["final_response"] is None
    renewed = {**stale, "expected_updated_at": refreshed["updated_at"], "expected_review_token": refreshed["review_token"]}
    accepted = client.post(endpoint, json=renewed)
    assert accepted.status_code == 200
    assert accepted.json()["generated_response"] == refreshed["generated_response"]
    assert client.post(endpoint, json=renewed).json() == accepted.json()


def test_review_token_detects_changed_ticket_with_same_timestamp(client: TestClient) -> None:
    from sqlalchemy import update

    from app.models.ticket import Ticket

    ticket = create_ticket(client)
    with client.app.state.session_factory() as session:
        record = session.get(Ticket, ticket["id"])
        session.execute(update(Ticket).where(Ticket.id == ticket["id"]).values(subject="Changed without advancing time", updated_at=record.updated_at))
        session.commit()
    response = client.post(f"/api/tickets/{ticket['id']}/final-response", json={"final_response": "Reviewed response.", "expected_review_token": ticket["review_token"]})
    assert response.status_code == 409
    assert client.get(f"/api/tickets/{ticket['id']}").json()["final_response"] is None


def test_final_response_does_not_overwrite_concurrent_ticket_edit(client: TestClient, monkeypatch) -> None:
    from sqlalchemy import update
    from sqlalchemy.sql.dml import Update

    from app.models.ticket import Ticket
    from app.schemas.ticket import FinalResponseSubmit
    from app.services.tickets import FinalResponseConflict, submit_final_response

    ticket = create_ticket(client)
    with client.app.state.session_factory() as session:
        execute = session.execute

        def intercept(statement, *args, **kwargs):
            if isinstance(statement, Update):
                original_version = session.get(Ticket, ticket["id"]).updated_at
                with client.app.state.session_factory() as other:
                    other.execute(update(Ticket).where(Ticket.id == ticket["id"]).values(subject="Concurrent change", updated_at=original_version))
                    other.commit()
            return execute(statement, *args, **kwargs)

        monkeypatch.setattr(session, "execute", intercept)
        with pytest.raises(FinalResponseConflict):
            submit_final_response(session, ticket["id"], FinalResponseSubmit(final_response="Reviewed response."))
    stored = client.get(f"/api/tickets/{ticket['id']}").json()
    assert stored["subject"] == "Concurrent change"
    assert stored["final_response"] is None