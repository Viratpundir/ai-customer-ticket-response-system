from collections.abc import Iterable
from datetime import date
import math
import re
from typing import TypeAlias

from app.core.config import get_settings
from app.models.dynamic_field import DynamicField
from app.models.ticket import Ticket
from app.models.ticket_field_value import TicketFieldValue

RelevantDynamicField: TypeAlias = tuple[DynamicField, TicketFieldValue]

_SUPPORTED_FIELD_TYPES = {"text", "textarea", "dropdown", "number", "date", "checkbox"}
_SENSITIVE_FIELD_PATTERN = re.compile(
    r"\b(?:password|passwd|passcode|secret|token|api[\s_-]*key|credential|"
    r"auth(?:entication)?|otp|pin|verification\s+codes?|"
    r"security\s+code|e[\s_-]*mail|phone|telephone|address|date\s+of\s+birth|"
    r"birth\s*date|social\s+security|ssn|passport|credit\s+card|card\s+number|"
    r"bank\s+account|medical|health)\b",
    re.IGNORECASE,
)
_NON_SEMANTIC_FIELD_PATTERN = re.compile(
    r"\b(?:customer\s+name|requester\s+name|ticket\s+(?:id|number)|"
    r"created\s+at|updated\s+at|timestamp|file\s*path|filesystem\s+path)\b",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"[\"']?\b(?:password|passwd|passcode|secret|token|api[\s_-]*key|credential|"
    r"auth(?:entication)?[\s_-]*(?:token|secret|key))\b[\"']?"
    r"\s*(?:is\s+|[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)|"
    r"\bbearer\s+[A-Za-z0-9._~+/-]+=*",
    re.IGNORECASE,
)
_VERIFICATION_VALUE_PATTERN = re.compile(
    r"\b(?:verification|security|one[-\s]?time)\s+(?:codes?|pin)\s*"
    r"(?:is\s+|[:=]\s*)?[A-Z0-9-]{4,12}\b|"
    r"\botp\s*(?:is\s+|[:=]\s*)?[A-Z0-9-]{4,12}\b",
    re.IGNORECASE,
)
_WINDOWS_PATH_PATTERN = re.compile(r"(?<![\w])(?:[A-Za-z]:\\|\\\\)[^\s,;]+")
_UNIX_PATH_PATTERN = re.compile(
    r"(?<![\w])/(?:home|Users|tmp|var|opt|mnt|workspace|app|etc|root)/[^\s,;]+",
    re.IGNORECASE,
)
_EMAIL_ADDRESS_PATTERN = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+(?![\w.-])", re.IGNORECASE)


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = _WINDOWS_PATH_PATTERN.sub(" ", value)
    cleaned = _UNIX_PATH_PATTERN.sub(" ", cleaned)
    cleaned = _SECRET_ASSIGNMENT_PATTERN.sub("[REDACTED]", cleaned)
    cleaned = _VERIFICATION_VALUE_PATTERN.sub("[REDACTED]", cleaned)
    cleaned = _EMAIL_ADDRESS_PATTERN.sub("[REDACTED]", cleaned)
    return " ".join(cleaned.split())


def _format_dynamic_value(field_type: str, value: object) -> str:
    if field_type in {"text", "textarea", "dropdown"}:
        return value.strip()[:300] if isinstance(value, str) else ""
    if field_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return ""
        if isinstance(value, float) and not math.isfinite(value):
            return ""
        return str(value)
    if field_type == "date":
        if not isinstance(value, str):
            return ""
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return ""
    if field_type == "checkbox" and isinstance(value, bool):
        return "yes" if value else "no"
    return ""


def _truncate_query(query: str, max_query_chars: int) -> str:
    if len(query) <= max_query_chars:
        return query
    if max_query_chars <= 3:
        return query[:max_query_chars]

    prefix = query[: max_query_chars - 3].rstrip()
    word_boundary = prefix.rfind(" ")
    if word_boundary > 0:
        prefix = prefix[:word_boundary].rstrip()
    return f"{prefix}..."


def build_ticket_retrieval_query(
    ticket: Ticket,
    relevant_dynamic_fields: Iterable[RelevantDynamicField] = (),
    predicted_solution: str | None = None,
    *,
    max_query_chars: int | None = None,
) -> str:
    """Build a bounded query from ticket content and explicitly selected fields.

    ``relevant_dynamic_fields`` is an allowlist supplied by the caller; fields are
    not discovered or included merely because values exist for the ticket.
    """
    if max_query_chars is None:
        max_query_chars = get_settings().ticket_retrieval_query_max_chars
    if not isinstance(max_query_chars, int) or isinstance(max_query_chars, bool) or max_query_chars < 1:
        raise ValueError("max_query_chars must be a positive integer.")

    parts: list[str] = []
    seen_content: set[str] = set()

    def add_part(label: str, value: object) -> None:
        text = _clean_text(value)
        if not text:
            return
        fingerprint = text.casefold()
        if fingerprint in seen_content:
            return
        seen_content.add(fingerprint)
        parts.append(f"{label}: {text}")

    add_part("Subject", ticket.subject)
    add_part("Description", ticket.description)
    add_part("Category", ticket.category)
    add_part("Priority", ticket.priority)

    for field, stored_value in relevant_dynamic_fields:
        if not field.is_active or field.field_type not in _SUPPORTED_FIELD_TYPES:
            continue
        field_identity = f"{field.field_name} {field.field_label}".replace("_", " ")
        if _SENSITIVE_FIELD_PATTERN.search(field_identity):
            continue
        if _NON_SEMANTIC_FIELD_PATTERN.search(field_identity):
            continue
        value = _clean_text(_format_dynamic_value(field.field_type, stored_value.field_value))
        label = _clean_text(field.field_label) or _clean_text(field.field_name.replace("_", " "))
        if value and label:
            add_part(label, value)

    solution = predicted_solution
    if solution is None:
        solution = ticket.predicted_solution
    cleaned_solution = _clean_text(solution)
    if cleaned_solution and not re.search(
        r"\bmore information is needed to suggest a useful next step\b",
        cleaned_solution,
        re.IGNORECASE,
    ):
        add_part("Existing solution", cleaned_solution)

    return _truncate_query(" | ".join(parts), max_query_chars)