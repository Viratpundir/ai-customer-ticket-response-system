import re


def normalize_ticket(subject: str | None, description: str | None) -> str:
    if not isinstance(subject, str) or not isinstance(description, str):
        return ""
    if not subject.strip() or not description.strip():
        return ""
    return re.sub(r"\s+", " ", f"{subject.strip()} {description.strip()}").casefold()
