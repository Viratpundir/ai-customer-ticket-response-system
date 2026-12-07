from sqlalchemy.engine import Engine

from app.db.base import Base
from app.models.document_chunk import DocumentChunk  # noqa: F401
from app.models.document_embedding import (  # noqa: F401
    CurrentDocumentEmbedding,
    DocumentEmbeddingRun,
    DocumentEmbeddingVersion,
)
from app.models.dynamic_field import DynamicField  # noqa: F401
from app.models.knowledge_document import KnowledgeDocument  # noqa: F401
from app.models.rag import TicketRAGRun, TicketRAGSource  # noqa: F401
from app.models.solution_prediction import SolutionPredictionRun  # noqa: F401
from app.models.ticket import Ticket  # noqa: F401
from app.models.ticket_field_value import TicketFieldValue  # noqa: F401


def initialize_database(engine: Engine) -> None:
    Base.metadata.create_all(bind=engine)