from datetime import datetime, timezone
from typing import Any, TYPE_CHECKING

from sqlalchemy import DateTime, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

if TYPE_CHECKING:
    from app.schemas.ticket import MLSolutionPredictionRead, ResponseSuggestionUse


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    ticket_number: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    customer_name: Mapped[str] = mapped_column(String(200), nullable=False)
    subject: Mapped[str] = mapped_column(String(300), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False, default="general")
    priority: Mapped[str] = mapped_column(String(32), nullable=False, default="medium")
    predicted_solution: Mapped[str | None] = mapped_column(Text, nullable=True)
    solution_provenance: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    generated_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    @property
    def active_ml_prediction(self) -> "MLSolutionPredictionRead | None":
        from app.services.suggestion_provenance import active_ml_prediction
        return active_ml_prediction(self)

    @property
    def last_ml_suggestion(self) -> "MLSolutionPredictionRead | None":
        from app.services.suggestion_provenance import last_ml_suggestion
        return last_ml_suggestion(self)

    @property
    def rule_suggestion_matches_current_input(self) -> bool | None:
        from app.services.suggestion_provenance import provenance_for, rule_input_hash
        rule = provenance_for(self).last_rule_suggestion
        return rule.input_hash == rule_input_hash(self.subject, self.description, self.category) if rule else None

    @property
    def generated_response_suggestion(self) -> "ResponseSuggestionUse | None":
        from app.services.suggestion_provenance import provenance_for, response_hash
        use = provenance_for(self).generated_response
        return use if use and use.response_sha256 == response_hash(self.generated_response or "") else None