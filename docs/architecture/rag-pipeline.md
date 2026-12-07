# RAG Pipeline

## Document ingestion

Uploaded PDF, TXT, and Markdown files are size-limited and validated. Text is extracted locally, normalized, and split into chunks. PDF page numbers are retained.

## Embeddings

The local SentenceTransformer provider uses CPU MiniLM and 384-dimensional normalized vectors. Long chunks are divided into overlapping model-token windows. Window vectors are averaged and normalized.

## Indexing

FAISS uses `IndexFlatIP`, where inner product is cosine similarity for normalized vectors. Rebuild/sync creates generation-specific files and atomically updates `manifest.json`. The process-local lock protects operations inside one backend process only.

## Retrieval

A ticket query is cleaned and truncated. Eligible current chunk embeddings are compared to the local index. Optional similarity threshold configuration controls whether evidence is assessed as sufficient.

The response separates diagnostic raw candidates from accepted evidence and
reports an explicit abstention reason. The threshold is unset by default:
unassessed or rejected candidates are not supporting evidence. A measured
synthetic test-only boundary is not production calibration.

## Response generation

The RAG orchestrator constructs bounded ticket and evidence context, marks document content untrusted, sends the prompt to local Ollama, and validates the returned JSON. Invalid or missing required citations cause retry or a safe failed response.

## Evidence handling

Source snapshots persist rank, filename, page, chunk, similarity, and included-in-prompt status. Citation presence is structural, not proof that the source entails the response.

The model returns source identifiers in `source_references`, not inline
citations. Only included identifiers are allowed; unknown/excluded IDs and
missing required citations cause rejection, not automatic citation attachment.

## Result persistence and review

Each saved terminal result atomically persists its original draft, status,
assessment reasons, accepted prompt excerpts and exact citation/source mapping
in a nullable JSON snapshot. The history GET endpoint returns the latest attempt
separately from the latest saved draft, so a later failure does not hide the
earlier result. The frontend hydrates this history after reload.

Older databases require the explicit additive snapshot migration after a
verified SQLite backup. Legacy runs without snapshots return available metadata,
not reconstructed drafts or invented citations. See the
[migration instructions](../../backend/README.md#persisted-rag-results-and-existing-database-upgrade).

Human edits remain separate from the original RAG result. Final submission
requires explicit approval and a current review token. Conflicts preserve
in-page edits, refresh server state and require renewed review; they never
automatically resubmit or approve content.

## Insufficient evidence

If no usable evidence or threshold assessment is available, the system uses a static investigation response and does not call Ollama for a procedural draft.
