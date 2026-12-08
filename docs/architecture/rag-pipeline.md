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

For supported demo components, the Ollama response schema restricts the draft
to the verified passage and requires nonempty component-scoped source IDs.
Schema constraints assist generation; they do not replace citation or quote
validation. A single bounded correction repeats that component's exact answer
and citation requirements. Invalid output after the correction still fails
closed; the server never fills in citations or converts a failed draft to success.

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

When audit persistence succeeds, raw draft-generation attempts and validation
outcomes are recorded internally in `generation_attempts` within the existing JSON
snapshot, including correction and failed-run records. Public generation/history
responses project only request ID, attempt number, validation success and error
code; raw replies, expected answers and allowed-source lists are internal only.
Original model text remains distinct from the application-composed review draft.
This does not add authentication or restrict the existing public ticket evidence.

Terminal-save failure triggers one recovery transaction. Recovery success retains
the original error and reports `audit_persisted: true`; recovery failure reports
HTTP 500 `audit_persistence_failed`, `audit_persisted: false` and a separate
`original_error_code`. Audit loss is logged, not disguised as successful preservation.
Earlier successful review drafts and approved final responses remain untouched.
Persisted history marks audit availability true only when the snapshot contains
attempt records; absent/legacy snapshots are unknown, not reconstructed.
No additional database column or migration is needed.

Supported-component preflight rejects empty or inconsistent accepted source
mappings before an Ollama schema is constructed or sent. Strict quote, source,
component and response validation remains independent of structured output.
Only Ollama 0.40.21 with llama3.2:3b was tested; no minimum compatible version is
claimed. Unsupported schema handling fails closed without fallback or more than
two generation attempts.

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
