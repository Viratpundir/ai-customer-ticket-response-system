from datetime import timedelta, timezone

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.dynamic_field import DynamicField
from app.models.ticket import utc_now
from app.models.ticket_field_value import TicketFieldValue
from app.schemas.dynamic_field import DynamicFieldCreate, DynamicFieldUpdate


class DuplicateFieldNameError(Exception):
    pass


class InvalidFieldConfigurationError(Exception):
    def __init__(self, errors: list[dict[str, object]]) -> None:
        self.errors = errors


def _commit(session: Session, field: DynamicField) -> DynamicField:
    try:
        session.commit()
        session.refresh(field)
    except IntegrityError as error:
        session.rollback()
        raise DuplicateFieldNameError from error
    except Exception:
        session.rollback()
        raise
    return field


def create_field(session: Session, field_data: DynamicFieldCreate) -> DynamicField:
    existing = session.scalar(
        select(DynamicField.id).where(DynamicField.field_name == field_data.field_name)
    )
    if existing is not None:
        raise DuplicateFieldNameError

    field = DynamicField(**field_data.model_dump())
    session.add(field)
    return _commit(session, field)


def list_fields(session: Session, *, include_inactive: bool = False) -> list[DynamicField]:
    statement = select(DynamicField).order_by(
        DynamicField.display_order.asc(), DynamicField.id.asc()
    )
    if not include_inactive:
        statement = statement.where(DynamicField.is_active.is_(True))
    return list(session.scalars(statement).all())


def get_field(session: Session, field_id: int) -> DynamicField | None:
    return session.get(DynamicField, field_id)


def update_field(
    session: Session, field_id: int, field_data: DynamicFieldUpdate
) -> DynamicField | None:
    field = session.get(DynamicField, field_id)
    if field is None:
        return None

    values = {
        **{
            key: getattr(field, key)
            for key in DynamicFieldCreate.model_fields
        },
        **field_data.model_dump(exclude_unset=True),
    }
    try:
        validated_data = DynamicFieldCreate.model_validate(values)
    except ValidationError as error:
        errors = error.errors(
            include_context=False,
            include_input=False,
            include_url=False,
        )
        raise InvalidFieldConfigurationError(errors) from error

    duplicate = session.scalar(
        select(DynamicField.id).where(
            DynamicField.field_name == validated_data.field_name,
            DynamicField.id != field_id,
        )
    )
    if duplicate is not None:
        raise DuplicateFieldNameError

    stored_values = list(
        session.scalars(
            select(TicketFieldValue).where(TicketFieldValue.field_id == field_id)
        ).all()
    )
    if stored_values and validated_data.field_type != field.field_type:
        raise InvalidFieldConfigurationError(
            [{"msg": "Field type cannot change while ticket values exist."}]
        )
    if stored_values and validated_data.field_type == "dropdown":
        retained_options = set(validated_data.options or [])
        if any(value.field_value not in retained_options for value in stored_values):
            raise InvalidFieldConfigurationError(
                [{"msg": "Existing dropdown values must remain in the options."}]
            )

    for key, value in validated_data.model_dump().items():
        setattr(field, key, value)

    previous_updated_at = field.updated_at
    if previous_updated_at.tzinfo is None:
        previous_updated_at = previous_updated_at.replace(tzinfo=timezone.utc)
    field.updated_at = max(utc_now(), previous_updated_at + timedelta(microseconds=1))
    return _commit(session, field)


def deactivate_field(session: Session, field_id: int) -> bool:
    field = session.get(DynamicField, field_id)
    if field is None:
        return False

    field.is_active = False
    previous_updated_at = field.updated_at
    if previous_updated_at.tzinfo is None:
        previous_updated_at = previous_updated_at.replace(tzinfo=timezone.utc)
    field.updated_at = max(utc_now(), previous_updated_at + timedelta(microseconds=1))
    _commit(session, field)
    return True