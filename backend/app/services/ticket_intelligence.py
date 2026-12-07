import re
from uuid import uuid4

from sqlalchemy.orm import Session

from app.models.ticket import Ticket, utc_now
from app.schemas.ticket import (
    CategoryPrediction,
    PriorityPrediction,
    ResponseDraft,
    SolutionSuggestion,
    RuleSuggestionReference,
    RuleSuggestionSnapshot,
    ResponseSuggestionUse,
)
from app.services.suggestion_provenance import (
    persist_suggestion, provenance_for, response_hash, rule_input_hash,
)

_CATEGORY_KEYWORDS = {
    "account_access": (
        "account", "login", "log in", "sign in", "password", "password reset",
        "locked out", "verification", "two factor", "2fa", "access",
    ),
    "billing": (
        "billing", "bill", "invoice", "charge", "charged", "payment", "refund",
        "subscription", "transaction", "overcharged",
    ),
    "technical_issue": (
        "error", "bug", "crash", "broken", "not working", "failure", "failed",
        "slow", "outage", "technical", "loading", "connection",
    ),
    "product_inquiry": (
        "product", "feature", "specification", "specs", "compatibility", "compatible",
        "availability", "recommend", "how does", "pricing information",
    ),
}
_CRITICAL_KEYWORDS = (
    "security breach", "account compromised", "compromised account", "data loss",
    "service outage", "system outage", "production down",
)
_HIGH_PRIORITY_KEYWORDS = (
    "cannot sign in", "unable to sign in", "cannot access", "payment failed",
    "charged twice", "blocked", "not working", "error", "broken", "outage",
)
_LOW_PRIORITY_KEYWORDS = (
    "feature request", "product suggestion", "how do i", "how can i",
    "general question", "cosmetic issue",
)


def _normalize(*values: str | None) -> str:
    text = " ".join(value or "" for value in values)
    return f" {re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()} "


def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(f" {keyword} " in text for keyword in keywords)


def classify_category(
    subject: str | None, description: str | None
) -> CategoryPrediction:
    text = _normalize(subject, description)
    scores = {
        category: sum(_contains_any(text, (keyword,)) for keyword in keywords)
        for category, keywords in _CATEGORY_KEYWORDS.items()
    }
    predicted_category = max(scores, key=scores.__getitem__)
    best_score = scores[predicted_category]

    if best_score == 0:
        return CategoryPrediction(
            predicted_category="general_inquiry", confidence_score=0.2
        )

    runner_up = max(
        (score for category, score in scores.items() if category != predicted_category),
        default=0,
    )
    confidence = min(
        0.95,
        0.55 + min(best_score - 1, 4) * 0.08 + min(best_score - runner_up, 3) * 0.05,
    )
    return CategoryPrediction(
        predicted_category=predicted_category,
        confidence_score=round(confidence, 2),
    )


def predict_priority(
    subject: str | None, description: str | None, category: str | None
) -> PriorityPrediction:
    text = _normalize(subject, description)
    if _contains_any(text, _CRITICAL_KEYWORDS):
        priority, confidence = "critical", 0.9
    elif _contains_any(text, _HIGH_PRIORITY_KEYWORDS):
        priority, confidence = "high", 0.82
    elif _contains_any(text, _LOW_PRIORITY_KEYWORDS):
        priority, confidence = "low", 0.72
    elif category in {"product_inquiry", "general_inquiry"}:
        priority, confidence = "low", 0.55
    else:
        priority, confidence = "medium", 0.55

    return PriorityPrediction(
        predicted_priority=priority,
        confidence_score=confidence,
    )


def suggest_solution(
    subject: str | None, description: str | None, category: str | None
) -> SolutionSuggestion:
    if not subject or not subject.strip() or not description or not description.strip():
        solution = (
            "More information is needed to suggest a useful next step. Please provide "
            "the affected product or account area, what you were trying to do, and "
            "any error message shown."
        )
        return SolutionSuggestion(predicted_solution=solution)

    solutions = {
        "account_access": (
            "Confirm the account identifier and exact sign-in error, then retry the "
            "normal sign-in or password-reset flow. Do not share passwords or "
            "verification codes. If access remains blocked, provide the error text "
            "so support can investigate."
        ),
        "billing": (
            "Compare the charge date and amount with the relevant invoice or "
            "transaction record. If the discrepancy remains, share the date, amount, "
            "and transaction reference so support can review it; do not send full "
            "payment credentials."
        ),
        "technical_issue": (
            "Note the affected feature, exact error text, and steps that reproduce "
            "the issue. Retry once if practical, then share those details so support "
            "can investigate."
        ),
        "product_inquiry": (
            "Share the product name or model and the specific capability, availability, "
            "or compatibility detail you need so support can provide an accurate answer."
        ),
        "general_inquiry": (
            "Provide any relevant product, account, or transaction details and the "
            "specific outcome you need so support can direct the request accurately."
        ),
    }
    return SolutionSuggestion(
        predicted_solution=solutions.get(category or "", solutions["general_inquiry"])
    )


def draft_customer_response(
    customer_name: str | None,
    subject: str | None,
    description: str | None,
    category: str | None,
    solution: str | None,
) -> ResponseDraft:
    name = customer_name.strip() if customer_name and customer_name.strip() else "there"
    greeting = f"Hello {name},"
    clean_subject = subject.strip() if subject and subject.strip() else "your support request"

    if not description or not description.strip():
        body = (
            "Thank you for contacting us about "
            f"{clean_subject}. To help us understand the issue, please share what you "
            "were trying to do and any error message you saw."
        )
    else:
        suggested_next_step = solution or suggest_solution(
            subject, description, category
        ).predicted_solution
        body = (
            "Thank you for letting us know about the issue with "
            f"{clean_subject}. I'm sorry for the trouble. Based on the details provided, "
            f"a suggested next step is: {suggested_next_step}\n\n"
            "If the issue continues, please reply with any relevant details requested "
            "above so the support team can review them."
        )

    return ResponseDraft(
        generated_response=f"{greeting}\n\n{body}\n\nRegards,\nCustomer Support"
    )


def _get_ticket(session: Session, ticket_id: int) -> Ticket | None:
    return session.get(Ticket, ticket_id)


def _save_ticket(session: Session, ticket: Ticket) -> None:
    try:
        session.commit()
        session.refresh(ticket)
    except Exception:
        session.rollback()
        raise


def classify_ticket(
    session: Session, ticket_id: int
) -> CategoryPrediction | None:
    ticket = _get_ticket(session, ticket_id)
    if ticket is None:
        return None

    prediction = classify_category(ticket.subject, ticket.description)
    ticket.category = prediction.predicted_category
    _save_ticket(session, ticket)
    return prediction


def predict_ticket_priority(
    session: Session, ticket_id: int
) -> PriorityPrediction | None:
    ticket = _get_ticket(session, ticket_id)
    if ticket is None:
        return None

    prediction = predict_priority(ticket.subject, ticket.description, ticket.category)
    ticket.priority = prediction.predicted_priority
    _save_ticket(session, ticket)
    return prediction


def generate_ticket_solution(
    session: Session, ticket_id: int
) -> SolutionSuggestion | None:
    ticket = _get_ticket(session, ticket_id)
    if ticket is None:
        return None

    suggestion, _ = _generate_rule_suggestion(session, ticket, response=False)
    return suggestion


def generate_ticket_response(
    session: Session, ticket_id: int
) -> ResponseDraft | None:
    ticket = _get_ticket(session, ticket_id)
    if ticket is None:
        return None

    _, draft = _generate_rule_suggestion(session, ticket, response=True)
    return draft


def _generate_rule_suggestion(
    session: Session, ticket: Ticket, *, response: bool,
) -> tuple[SolutionSuggestion, ResponseDraft | None]:
    try:
        category = classify_category(ticket.subject, ticket.description).predicted_category
        suggestion = suggest_solution(ticket.subject, ticket.description, category)
        provenance = provenance_for(ticket)
        rule = RuleSuggestionSnapshot(
            result_id=uuid4().hex, text=suggestion.predicted_solution,
            ruleset_id="support-category-rules", ruleset_version="1",
            input_hash=rule_input_hash(ticket.subject, ticket.description, category),
            category=category, created_at=utc_now(),
        )
        provenance.last_rule_suggestion = rule
        provenance.active = RuleSuggestionReference(rule_result_id=rule.result_id)
        draft = draft_customer_response(
            ticket.customer_name, ticket.subject, ticket.description, category, rule.text,
        ) if response else None
        if draft:
            provenance.generated_response = ResponseSuggestionUse(
                suggestion=provenance.active, suggestion_text=rule.text, rule_suggestion=rule,
                response_sha256=response_hash(draft.generated_response), recorded_at=utc_now(),
                relationship="template_input",
            )
        persist_suggestion(
            session, ticket, provenance, rule.text,
            extra_values={"category": category, **({"generated_response": draft.generated_response} if draft else {})},
        )
        _save_ticket(session, ticket)
    except Exception:
        session.rollback()
        raise
    return suggestion, draft