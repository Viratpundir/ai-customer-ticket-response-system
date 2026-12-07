from datetime import timedelta, timezone
from uuid import uuid4

from sqlalchemy import case, func, or_, select, update
from sqlalchemy.orm import Session

from app.models.ticket import Ticket, utc_now
from app.schemas.ticket import FinalResponseSubmit, TicketCreate, TicketRead, TicketUpdate
from app.services.ticket_field_values import save_ticket_field_values
from app.services.suggestion_provenance import provenance_condition, provenance_for, response_suggestion_use


class FinalResponseConflict(Exception):
    pass


def create_ticket(session: Session, ticket_data: TicketCreate) -> Ticket:
    custom_fields = ticket_data.custom_fields
    ticket = Ticket(
        ticket_number=f"TKT-{uuid4().hex[:24].upper()}",
        status="open",
        predicted_solution=None,
        generated_response=None,
        final_response=None,
        **ticket_data.model_dump(exclude={"custom_fields"}),
    )
    try:
        session.add(ticket)
        session.flush()
        save_ticket_field_values(
            session,
            ticket.id,
            custom_fields,
            require_all=True,
            apply_defaults=True,
        )
        session.commit()
        session.refresh(ticket)
    except Exception:
        session.rollback()
        raise
    return ticket


def list_tickets(
    session: Session, *, skip: int, limit: int, search: str | None = None,
    status: str | None = None, priority: str | None = None, sort: str = "newest",
) -> tuple[list[Ticket], int]:
    conditions = []
    if search:
        conditions.append(or_(Ticket.ticket_number.icontains(search, autoescape=True), Ticket.subject.icontains(search, autoescape=True), Ticket.customer_name.icontains(search, autoescape=True)))
    if status:
        conditions.append(Ticket.status == status)
    if priority:
        conditions.append(Ticket.priority == priority)
    total = session.scalar(select(func.count()).select_from(Ticket).where(*conditions)) or 0
    priority_rank = case({"low": 1, "medium": 2, "high": 3, "critical": 4, "urgent": 5}, value=Ticket.priority, else_=0)
    ordering = {
        "newest": (Ticket.created_at.desc(), Ticket.id.desc()),
        "oldest": (Ticket.created_at.asc(), Ticket.id.asc()),
        "priority_high": (priority_rank.desc(), Ticket.created_at.desc(), Ticket.id.desc()),
        "priority_low": (priority_rank.asc(), Ticket.created_at.desc(), Ticket.id.desc()),
    }
    statement = select(Ticket).where(*conditions).order_by(*ordering[sort]).offset(skip).limit(limit)
    tickets = list(session.scalars(statement).all())
    return tickets, total


def update_ticket(
    session: Session, ticket_id: int, ticket_data: TicketUpdate
) -> Ticket | None:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        return None

    for field, value in ticket_data.model_dump(exclude_unset=True).items():
        setattr(ticket, field, value)
    previous_updated_at = ticket.updated_at
    if previous_updated_at.tzinfo is None:
        previous_updated_at = previous_updated_at.replace(tzinfo=timezone.utc)
    ticket.updated_at = max(
        utc_now(), previous_updated_at + timedelta(microseconds=1)
    )

    try:
        session.commit()
        session.refresh(ticket)
    except Exception:
        session.rollback()
        raise
    return ticket


def delete_ticket(session: Session, ticket_id: int) -> bool:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        return False

    try:
        session.delete(ticket)
        session.commit()
    except Exception:
        session.rollback()
        raise
    return True


def submit_final_response(
    session: Session, ticket_id: int, response_data: FinalResponseSubmit
) -> Ticket | None:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        return None

    if ticket.status == "resolved" and ticket.final_response == response_data.final_response:
        return ticket
    if ticket.status == "closed":
        raise FinalResponseConflict("A closed ticket cannot be resolved by submitting a response.")
    if ticket.final_response is not None and not response_data.replace_existing:
        raise FinalResponseConflict("Replacing a final response requires explicit confirmation.")
    if ticket.final_response is not None and response_data.expected_review_token is None:
        raise FinalResponseConflict("Replacing a final response requires the reviewed ticket version.")
    if response_data.expected_review_token is not None and response_data.expected_review_token != TicketRead.model_validate(ticket).review_token:
        raise FinalResponseConflict("The ticket changed after review.")
    previous_updated_at = ticket.updated_at
    if previous_updated_at.tzinfo is None:
        previous_updated_at = previous_updated_at.replace(tzinfo=timezone.utc)
    if response_data.expected_updated_at is not None:
        expected = response_data.expected_updated_at
        if expected.tzinfo is None:
            expected = expected.replace(tzinfo=timezone.utc)
        if expected.astimezone(timezone.utc) != previous_updated_at.astimezone(timezone.utc):
            raise FinalResponseConflict("The ticket changed after review.")
    new_updated_at = max(utc_now(), previous_updated_at + timedelta(microseconds=1))
    previous_response = Ticket.final_response.is_(None) if ticket.final_response is None else Ticket.final_response == ticket.final_response
    provenance = provenance_for(ticket)
    provenance.final_response = response_suggestion_use(ticket, provenance, response_data.final_response)

    try:
        updated = session.execute(
            update(Ticket)
            .where(
                Ticket.id == ticket_id, Ticket.updated_at == ticket.updated_at,
                Ticket.status == ticket.status, previous_response,
                Ticket.customer_name == ticket.customer_name, Ticket.subject == ticket.subject,
                Ticket.description == ticket.description, Ticket.category == ticket.category,
                Ticket.priority == ticket.priority, Ticket.predicted_solution == ticket.predicted_solution,
                Ticket.generated_response == ticket.generated_response,
                provenance_condition(ticket),
            )
            .values(final_response=response_data.final_response, status="resolved", updated_at=new_updated_at, solution_provenance=provenance.model_dump(mode="json"))
            .execution_options(synchronize_session=False)
        )
        if updated.rowcount != 1:
            raise FinalResponseConflict("The ticket changed while the response was submitted.")
        session.commit()
        session.refresh(ticket)
    except Exception:
        session.rollback()
        raise
    return ticket