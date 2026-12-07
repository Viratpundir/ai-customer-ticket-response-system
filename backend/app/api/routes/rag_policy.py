from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.schemas.dynamic_field import FieldName
from app.services.ticket_retrieval_query import _NON_SEMANTIC_FIELD_PATTERN, _SENSITIVE_FIELD_PATTERN

router = APIRouter(prefix="/rag", tags=["RAG policy"])


class RAGContextPolicy(BaseModel):
    allowed_dynamic_field_names: list[FieldName]


@router.get("/context-policy", response_model=RAGContextPolicy)
def rag_context_policy(request: Request) -> RAGContextPolicy:
    names = request.app.state.settings.rag_allowed_dynamic_field_names
    return RAGContextPolicy(allowed_dynamic_field_names=[
        name for name in names
        if not _SENSITIVE_FIELD_PATTERN.search(name.replace("_", " "))
        and not _NON_SEMANTIC_FIELD_PATTERN.search(name.replace("_", " "))
    ])