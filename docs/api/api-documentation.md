# API Documentation

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs` while the backend is running locally.

## Ticket endpoints

- `POST /api/tickets`: create a ticket.
- `GET /api/tickets`: list/search/filter/paginate tickets.
- `GET /api/tickets/{ticket_id}`: read a ticket.
- `PATCH /api/tickets/{ticket_id}`: update ticket fields.
- `DELETE /api/tickets/{ticket_id}`: delete a ticket.
- `GET/PATCH /api/tickets/{ticket_id}/fields`: read/update dynamic field values.
- `POST /api/tickets/{ticket_id}/predict-solution`: run the trained local solution predictor.
- `POST /api/tickets/{ticket_id}/generate-rag-response`: generate a local RAG draft.
- `GET /api/tickets/{ticket_id}/rag-response`: restore the latest attempt, latest saved draft metadata and exact saved RAG result; legacy missing snapshots return metadata only.
- `POST /api/tickets/{ticket_id}/final-response`: save explicit human approval and resolve the ticket.

RAG generation can return a saved investigation draft instead of calling Ollama
when evidence is insufficient or unassessed. Use `abstention_reason`, not a guess
based on a null threshold. Raw candidates are not accepted evidence. Failure
responses retain `detail` and add a machine-readable `error_code`; HTTP status
alone does not identify a citation failure.

History preserves the original generated draft, accepted excerpts and
source-reference mapping separately from human final text. A stale approval
returns 409: refresh ticket/draft/history, preserve unsent edits and require
renewed review. Do not automatically retry final submission with a newer token.

## Knowledge endpoints

- `POST /api/knowledge/documents`: upload a PDF, TXT, or Markdown file.
- `POST /api/knowledge/documents/{document_id}/process`: extract and chunk text.
- `POST /api/knowledge/documents/{document_id}/embed`: generate local embeddings.
- `POST /api/knowledge/index/sync` or `/rebuild`: synchronize or rebuild FAISS.
- `POST /api/knowledge/search/text`: semantic text search.
- `GET /api/knowledge/search/config`: text-search limits and threshold configuration.

## Health endpoints

- `GET /api/health`
- `GET /api/llm/health`
- `GET /api/embeddings/health`
- `GET /api/ml/solution/health`
- `GET /api/knowledge/index/status`

There is no authentication or authorization API in this assessment implementation.
