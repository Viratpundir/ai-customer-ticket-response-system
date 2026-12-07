from sqlalchemy.engine import Engine
from sqlalchemy import inspect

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
    schema = inspect(engine)
    if "tickets" in schema.get_table_names() and "solution_provenance" not in {
        column["name"] for column in schema.get_columns("tickets")
    }:
        raise RuntimeError(
            "Suggestion provenance migration required. Back up the database, then run "
            "python -m scripts.migrate_solution_provenance --database-url <database-url>."
        )
    Base.metadata.create_all(bind=engine)
    if "result_snapshot" not in {
        column["name"] for column in inspect(engine).get_columns("ticket_rag_runs")
    }:
        raise RuntimeError(
            "RAG snapshot migration required. Back up the database, then run "
            "python -m scripts.migrate_rag_snapshots --database-url <database-url>."
        )