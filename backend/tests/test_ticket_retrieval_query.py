from collections.abc import Sequence
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.core.config import Settings
from app.models.dynamic_field import DynamicField
from app.models.ticket import Ticket
from app.models.ticket_field_value import TicketFieldValue
from app.services.embedding_provider import LocalSentenceTransformerProvider
from app.services.ticket_retrieval_query import build_ticket_retrieval_query


def make_ticket(**overrides: object) -> Ticket:
    values = {
        "customer_name": "Private Customer",
        "subject": "VPN connection fails",
        "description": "The VPN client returns error NET-104 after reconnecting.",
        "category": "technical_issue",
        "priority": "high",
        "predicted_solution": None,
        "generated_response": "Private generated response",
        "final_response": "Private final response",
        "status": "open",
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "updated_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
        **overrides,
    }
    return Ticket(**values)


def make_field(
    name: str,
    label: str,
    field_type: str,
    value: object,
    *,
    active: bool = True,
) -> tuple[DynamicField, TicketFieldValue]:
    return (
        DynamicField(
            field_name=name,
            field_label=label,
            field_type=field_type,
            is_active=active,
        ),
        TicketFieldValue(field_value=value),
    )


def test_query_includes_subject_description_category_and_priority() -> None:
    query = build_ticket_retrieval_query(make_ticket())

    assert "Subject: VPN connection fails" in query
    assert "Description: The VPN client returns error NET-104 after reconnecting." in query
    assert "Category: technical_issue" in query
    assert "Priority: high" in query


@pytest.mark.parametrize(
    ("field_type", "value", "expected"),
    [
        ("text", "repeated disconnects", "repeated disconnects"),
        ("textarea", "client log reports timeout", "client log reports timeout"),
        ("dropdown", "Windows", "Windows"),
        ("number", 3, "3"),
        ("date", "2026-03-04", "2026-03-04"),
        ("checkbox", False, "no"),
    ],
)
def test_query_formats_supported_dynamic_field_values(
    field_type: str, value: object, expected: str
) -> None:
    field = make_field("environment_detail", "Environment detail", field_type, value)

    query = build_ticket_retrieval_query(make_ticket(), [field])

    assert f"Environment detail: {expected}" in query


def test_query_excludes_inactive_unsupported_empty_and_unselected_fields() -> None:
    fields = [
        make_field("inactive_reason", "Inactive reason", "text", "hidden", active=False),
        make_field("attachment", "Attachment", "file", "hidden-file"),
        make_field("empty_note", "Empty note", "text", "  \n "),
    ]

    query = build_ticket_retrieval_query(make_ticket(), fields)

    assert "Inactive reason" not in query
    assert "hidden-file" not in query
    assert "Empty note" not in query
    assert "Irrelevant" not in query


def test_query_omits_sensitive_dynamic_fields_and_redacts_secret_values() -> None:
    ticket = make_ticket(
        description=(
            "Login fails with NET-104. Password: hunter2; verification code 481203. "
            r"Log saved at C:\Users\private\auth.log."
        )
    )
    secret_field = make_field("account_password", "Account password", "text", "hunter2")

    query = build_ticket_retrieval_query(ticket, [secret_field])

    assert "Account password" not in query
    assert "hunter2" not in query
    assert "481203" not in query
    assert r"C:\Users\private\auth.log" not in query
    assert "NET-104" in query


def test_query_redacts_email_addresses_even_in_allowlisted_content() -> None:
    ticket = make_ticket(description="Contact synthetic.user@example.test about the VPN error.")
    field = make_field("device_model", "Device model", "text", "synthetic.user@example.test")
    query = build_ticket_retrieval_query(ticket, [field])
    assert "synthetic.user@example.test" not in query
    assert "[REDACTED]" in query


def test_query_includes_useful_predicted_solution_and_handles_missing_solution() -> None:
    ticket = make_ticket(predicted_solution="Clear the VPN client cache and reconnect.")

    query_with_solution = build_ticket_retrieval_query(ticket)
    query_without_solution = build_ticket_retrieval_query(make_ticket())

    assert "Existing solution: Clear the VPN client cache and reconnect." in query_with_solution
    assert "Existing solution" not in query_without_solution


def test_query_enforces_explicit_and_configured_length_limits(monkeypatch) -> None:
    ticket = make_ticket(description="Troubleshooting details " * 20)
    configured = Settings(ticket_retrieval_query_max_chars=73)
    monkeypatch.setattr(
        "app.services.ticket_retrieval_query.get_settings", lambda: configured
    )

    query = build_ticket_retrieval_query(ticket)

    assert len(query) <= 73
    assert len(build_ticket_retrieval_query(ticket, max_query_chars=41)) <= 41
    with pytest.raises(ValueError, match="positive integer"):
        build_ticket_retrieval_query(ticket, max_query_chars=0)


def test_empty_ticket_returns_empty_query() -> None:
    ticket = make_ticket(subject="", description="", category="", priority="")

    assert build_ticket_retrieval_query(ticket) == ""


def test_generic_missing_information_solution_is_not_retrieval_context() -> None:
    ticket = make_ticket(
        predicted_solution=(
            "More information is needed to suggest a useful next step. Please provide "
            "the affected product or account area."
        )
    )

    query = build_ticket_retrieval_query(ticket)

    assert "Existing solution" not in query


def test_query_normalizes_whitespace_is_deterministic_and_does_not_mutate_ticket() -> None:
    ticket = make_ticket(
        subject="  VPN\n  connection fails ",
        description="  Client\treturns   NET-104\n after reconnecting. ",
    )
    original = (ticket.subject, ticket.description, ticket.predicted_solution)

    first = build_ticket_retrieval_query(ticket)
    second = build_ticket_retrieval_query(ticket)

    assert first == second
    assert "VPN connection fails" in first
    assert "Client returns NET-104 after reconnecting." in first
    assert "  " not in first
    assert (ticket.subject, ticket.description, ticket.predicted_solution) == original


def test_query_can_be_embedded_by_existing_provider_without_loading_model(
    tmp_path: Path,
) -> None:
    class FakeTensor:
        def detach(self) -> "FakeTensor":
            return self

        def cpu(self) -> "FakeTensor":
            return self

        def tolist(self) -> list[list[float]]:
            return [[1.0, 0.0]]

    class FakeTokenizer:
        def num_special_tokens_to_add(self, *, pair: bool) -> int:
            return 2

        def __call__(self, text: str, **kwargs: object) -> dict[str, list[int]]:
            assert isinstance(text, str)
            return {"input_ids": [1, 2, 3]}

        def prepare_for_model(self, token_ids: list[int], **kwargs: object) -> list[int]:
            return token_ids

        def pad(self, features: list[list[int]], **kwargs: object) -> list[list[int]]:
            return features

    class FakeModel:
        tokenizer = FakeTokenizer()

        def __call__(self, features: list[list[int]]) -> dict[str, FakeTensor]:
            return {"sentence_embedding": FakeTensor()}

    provider = LocalSentenceTransformerProvider(
        model_name="local-test",
        model_revision="local",
        model_path=tmp_path / "not-loaded",
        expected_dimension=2,
    )
    assert provider._model is None
    query = build_ticket_retrieval_query(make_ticket())
    assert provider._model is None

    provider._model = FakeModel()
    provider._torch = type("FakeTorch", (), {"inference_mode": staticmethod(nullcontext)})
    provider._dimension = 2
    provider._max_input_tokens = 16
    embeddings = provider.embed_chunks(
        [query], batch_size=1, window_overlap_tokens=0
    )

    assert len(embeddings) == 1
    assert len(embeddings[0]) == 2
    assert isinstance(embeddings, Sequence)