from datetime import date, timedelta, timezone
from math import isfinite

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.dynamic_field import DynamicField
from app.models.ticket import Ticket, utc_now
from app.models.ticket_field_value import TicketFieldValue
from app.schemas.dynamic_field import (
    DynamicScalar,
    TicketFieldValueRead,
    TicketFieldValuesRead,
)


class InvalidTicketFieldValuesError(Exception):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors


class TicketFieldUpdateConflict(Exception):
    pass


def _validate_value(field: DynamicField, value: DynamicScalar | None) -> DynamicScalar | None:
    if value is None:
        if field.required:
            raise ValueError("A value is required.")
        return None

    if field.field_type in {"text", "textarea"}:
        if not isinstance(value, str):
            raise ValueError("A text value is required.")
        normalized_value = value.strip()
        if field.required and not normalized_value:
            raise ValueError("A non-empty value is required.")
        return normalized_value

    if field.field_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("A numeric value is required.")
        if not isfinite(value):
            raise ValueError("The numeric value must be finite.")
        return value

    if field.field_type == "dropdown":
        if not isinstance(value, str):
            raise ValueError("A dropdown option must be a string.")
        if field.options is None or value not in field.options:
            raise ValueError("The value must match one of the configured options.")
        return value

    if field.field_type == "date":
        if not isinstance(value, str):
            raise ValueError("A date value must use YYYY-MM-DD format.")
        try:
            date.fromisoformat(value)
        except ValueError as error:
            raise ValueError("A date value must use YYYY-MM-DD format.") from error
        return value

    if field.field_type == "checkbox":
        if not isinstance(value, bool):
            raise ValueError("A checkbox value must be true or false.")
        return value

    raise ValueError("The configured field type is unsupported.")


def _prepare_values(
    session: Session,
    custom_fields: dict[str, DynamicScalar | None],
    *,
    require_all: bool,
    apply_defaults: bool,
) -> list[tuple[DynamicField, DynamicScalar | None]]:
    fields = list(session.scalars(select(DynamicField)).all())
    active_by_name = {field.field_name: field for field in fields if field.is_active}
    errors = [
        f"Field '{field_name}' does not exist or is inactive."
        for field_name in custom_fields
        if field_name not in active_by_name
    ]
    prepared: list[tuple[DynamicField, DynamicScalar | None]] = []

    for field in active_by_name.values():
        if field.field_name in custom_fields:
            value = custom_fields[field.field_name]
        elif apply_defaults and field.default_value is not None:
            value = field.default_value
        elif field.required and require_all:
            errors.append(f"Field '{field.field_name}' is required.")
            continue
        else:
            continue

        try:
            prepared.append((field, _validate_value(field, value)))
        except ValueError as error:
            errors.append(f"Field '{field.field_name}': {error}")

    if errors:
        raise InvalidTicketFieldValuesError(errors)
    return prepared


def save_ticket_field_values(
    session: Session,
    ticket_id: int,
    custom_fields: dict[str, DynamicScalar | None],
    *,
    require_all: bool = False,
    apply_defaults: bool = False,
) -> None:
    if session.get(Ticket, ticket_id) is None:
        raise ValueError("Ticket must exist before saving custom fields.")

    prepared = _prepare_values(
        session,
        custom_fields,
        require_all=require_all,
        apply_defaults=apply_defaults,
    )
    for field, value in prepared:
        existing = session.scalar(
            select(TicketFieldValue).where(
                TicketFieldValue.ticket_id == ticket_id,
                TicketFieldValue.field_id == field.id,
            )
        )
        if value is None:
            if existing is not None:
                session.delete(existing)
            continue
        if existing is None:
            session.add(
                TicketFieldValue(
                    ticket_id=ticket_id,
                    field_id=field.id,
                    field_value=value,
                )
            )
        else:
            existing.field_value = value
            existing.updated_at = utc_now()


def get_ticket_field_values(
    session: Session, ticket_id: int
) -> TicketFieldValuesRead | None:
    if session.get(Ticket, ticket_id) is None:
        return None

    rows = session.execute(
        select(TicketFieldValue, DynamicField)
        .join(DynamicField, TicketFieldValue.field_id == DynamicField.id)
        .where(TicketFieldValue.ticket_id == ticket_id)
        .order_by(DynamicField.display_order.asc(), DynamicField.id.asc())
    ).all()
    values = [
        TicketFieldValueRead(
            field_id=field.id,
            field_name=field.field_name,
            field_label=field.field_label,
            field_type=field.field_type,
            field_value=value.field_value,
            created_at=value.created_at,
            updated_at=value.updated_at,
        )
        for value, field in rows
    ]
    return TicketFieldValuesRead(ticket_id=ticket_id, custom_fields=values)


def update_ticket_field_values(
    session: Session,
    ticket_id: int,
    custom_fields: dict[str, DynamicScalar | None],
) -> TicketFieldValuesRead | None:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        return None

    try:
        previous = ticket.updated_at
        if previous.tzinfo is None:
            previous = previous.replace(tzinfo=timezone.utc)
        updated = session.execute(
            update(Ticket)
            .where(Ticket.id == ticket_id, Ticket.updated_at == ticket.updated_at)
            .values(updated_at=max(utc_now(), previous + timedelta(microseconds=1)))
            .execution_options(synchronize_session=False)
        )
        if updated.rowcount != 1:
            raise TicketFieldUpdateConflict("The ticket changed while its fields were updated.")
        save_ticket_field_values(session, ticket_id, custom_fields)
        session.commit()
    except Exception:
        session.rollback()
        raise
    return get_ticket_field_values(session, ticket_id)