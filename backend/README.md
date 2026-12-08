# AI Customer Ticket Response System

The system provides a FastAPI backend for customer support tickets, including ticket CRUD and a local rule-based ticket intelligence baseline that does not require a trained model. The complete backend/ML/RAG application requires the declared dependencies and local models. AI-generated content is stored for staff review and is never sent to customers automatically.

For the source-only NTT DATA email submission, use the
[complete fresh-directory setup](../docs/setup/assessment-zip-setup.md).
It includes pinned Windows/Python 3.12 constraints, explicit fresh SQLite
initialization, ML training, the public embedding-model revision, evaluated
sample ingestion and full local-integration commands. No cloud AI API is needed.

## Technology Stack

- Python 3.12 x64 for the documented constrained installation
- FastAPI and Pydantic v2
- SQLAlchemy 2.x and SQLite
- Uvicorn
- pytest and FastAPI TestClient
- Local rule-based classification, priority prediction, and response templates

## Project Structure

```text
backend/
├── app/
│   ├── api/routes/       # API route modules
│   ├── core/             # Settings and logging
│   ├── db/               # SQLAlchemy base, sessions, initialization
│   ├── models/           # Database models
│   ├── schemas/          # Pydantic schemas
│   ├── services/         # Business logic
│   └── main.py           # FastAPI app factory and entry point
├── tests/
├── .env.example
└── requirements.txt
```

## Phase 4.1 and 4.2: Dynamic Ticket Fields

Dynamic field definitions are stored in `dynamic_fields`; per-ticket values are stored separately in `ticket_field_values`. Startup creates these new tables additively. The existing `tickets` table and `TicketRead` response schema are unchanged. Existing tickets without custom values continue to work and return an empty custom-field list.

Supported types are `text`, `textarea`, `number`, `dropdown`, `date` (`YYYY-MM-DD`), and `checkbox`. Field names are lowercase identifiers such as `contact_channel`. Dropdowns require non-empty, unique options, and any default must match the configured type and options. Fields are returned by display order. Deleting a field deactivates it rather than removing its configuration, preserving historical values. Type changes and dropdown-option changes that invalidate stored values are rejected.

### Field Configuration API

| Method and path | Behavior |
| --- | --- |
| `POST /api/fields` | Create a field; duplicate names return `409` |
| `GET /api/fields` | List active fields in display order |
| `GET /api/fields?include_inactive=true` | Include deactivated fields |
| `GET /api/fields/{field_id}` | Retrieve a field by ID |
| `PATCH /api/fields/{field_id}` | Update configuration; invalid merged configurations return `422` |
| `DELETE /api/fields/{field_id}` | Deactivate the field; returns `204` |

Example dropdown configuration:

```json
{
	"field_name": "contact_channel",
	"field_label": "Contact channel",
	"field_type": "dropdown",
	"required": true,
	"options": ["email", "phone", "web"],
	"default_value": "email",
	"placeholder": "Choose a channel",
	"description": "How the customer contacted support",
	"is_active": true,
	"display_order": 10
}
```

### Ticket Field Values API

Ticket creation accepts an optional `custom_fields` object keyed by field name. Active required fields must be supplied or have a valid default. Values for unknown or inactive fields, and values that do not match field type or dropdown options, return `422`. Values are inserted or updated without changing the existing ticket response shape.

```json
{
	"customer_name": "Morgan Patel",
	"subject": "Account setting question",
	"description": "I need help with an account setting.",
	"category": "account_access",
	"priority": "medium",
	"custom_fields": {
		"contact_channel": "phone"
	}
}
```

Use `GET /api/tickets/{ticket_id}/fields` to retrieve values and `PATCH /api/tickets/{ticket_id}/fields` to upsert selected values:

```json
{
	"custom_fields": {
		"contact_channel": "web"
	}
}
```

The ticket-value table has a unique `(ticket_id, field_id)` constraint. Ticket deletion cascades to its values; field deletion is soft, and historical values remain readable. SQLite foreign-key enforcement is enabled by the existing engine factory for new connections.

## Phase 4.3: Local Knowledge Documents

Document metadata is stored in the additive `knowledge_documents` SQLite table. Uploaded files are stored under the configurable `KNOWLEDGE_STORAGE_DIR` (default `./data/knowledge`, resolved from the backend working directory). Files in `data/knowledge/` are excluded from version control and are not mounted as static assets. API responses intentionally omit the internal storage path.

Configure the local directory and upload limit in `.env`:

```dotenv
KNOWLEDGE_STORAGE_DIR=./data/knowledge
MAX_UPLOAD_SIZE_MB=10
```

The upload endpoint accepts a multipart `file` field with `.pdf`, `.txt`, or `.md` extensions. It enforces the configured byte limit while streaming, validates UTF-8/NUL-free text or PDF header/trailer markers, calculates SHA-256, and writes to a generated UUID filename. Identical content returns `409`; unsupported extensions return `415`, invalid content returns `400`, and oversized files return `413`. Upload failures clean up temporary files, and failed database commits remove the completed file. Deletion safely removes only a generated file directly beneath the configured storage root; metadata deletion succeeds even if that file is already missing.

| Method and path | Behavior |
| --- | --- |
| `POST /api/knowledge/documents` | Upload one multipart file; creates metadata with status `uploaded` |
| `GET /api/knowledge/documents` | List document metadata |
| `GET /api/knowledge/documents/{document_id}` | Retrieve metadata |
| `DELETE /api/knowledge/documents/{document_id}` | Remove the local file and metadata; returns `204` |

Use the interactive docs at `http://127.0.0.1:8000/docs` to upload a file with the `file` field. Processing states are `uploaded`, `processing`, `processed`, and `failed`. The sections below document local extraction, embeddings, vector indexing, and LLM/RAG processing.

## Phase 4.4: Text Extraction and Chunking

`POST /api/knowledge/documents/{document_id}/process` extracts and normalizes text locally, chunks it, and persists the new chunk set. PDF extraction uses the lightweight `pypdf` library and retains one-based page numbers. Encrypted PDFs that cannot be opened with an empty password, malformed PDFs, missing files, unsupported UTF-8 text, and documents with no extractable text are marked `failed` with an error message. TXT and Markdown use strict UTF-8 decoding; Markdown headings, paragraphs, and fenced-code indentation are preserved.

Chunking is configured with `DOCUMENT_CHUNK_SIZE_TOKENS` (default `500`) and `DOCUMENT_CHUNK_OVERLAP_TOKENS` (default `80`). These counts use a documented lightweight lexical approximation: Unicode word tokens and punctuation marks are counted separately with a regular expression. This is not a model tokenizer, so counts can differ from a future embedding model's tokenizer. The service favors paragraph, line, and sentence boundaries near the target while ensuring every next chunk advances and is non-empty. PDF pages are chunked separately so page references remain accurate.

Chunks are stored in the additive `document_chunks` table with document ID, sequential chunk index, text, optional page number, approximate token count, and creation time. The chunk API supplies the original filename as source metadata. Reprocessing commits a `processing` state and removes the old chunk set before extraction; success commits the replacement set and `processed` state, while recoverable extraction errors persist `failed` and an error. Re-running after a failure is safe and does not create duplicate stale chunks.

| Method and path | Behavior |
| --- | --- |
| `POST /api/knowledge/documents/{document_id}/process` | Process locally; returns document status and `chunks_created` |
| `GET /api/knowledge/documents/{document_id}/chunks` | Retrieve chunk text and source/page/index metadata for verification |

Example processing response:

```json
{
	"document": {
		"id": 12,
		"document_name": "account-guide.pdf",
		"original_filename": "account-guide.pdf",
		"file_type": "pdf",
		"file_size": 18420,
		"sha256_hash": "...",
		"processing_status": "processed",
		"error_message": null,
		"uploaded_at": "2026-12-03T12:00:00Z",
		"updated_at": "2026-12-03T12:01:00Z"
	},
	"chunks_created": 4
}
```

Expected extraction failures return the document with `processing_status: "failed"` and zero created chunks; unknown document IDs return `404`. The route does not expose local storage paths. Source documents are size-limited by the upload setting, text files are decoded incrementally, and PDF page extraction uses pypdf's file-based reader. No embeddings or models are downloaded or loaded.

## Phase 4.5: Local Embeddings

The optional embedding provider uses `sentence-transformers/all-MiniLM-L6-v2` on CPU and produces normalized 384-dimensional float32 vectors. The provider is created without loading weights; it loads only when an embedding request is made. It requires the model directory to exist and uses local-files-only loading, so application startup and embedding requests never download weights.

### Optional Installation and Model Setup

The base `requirements.txt` does not install PyTorch or embedding libraries. From the `backend` directory, install the CPU wheel and optional embedding requirements only when ready to use embeddings:

```powershell
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt -r requirements-embeddings.txt
```

Download the public model manually while online:

```powershell
.\.venv\Scripts\hf.exe download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir .\models\all-MiniLM-L6-v2 --include "*.json" --include "*.txt" --include "model.safetensors"
```

Set `.env` to the local path:

```dotenv
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_MODEL_REVISION=local
EMBEDDING_MODEL_PATH=./models/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
EMBEDDING_EXPECTED_DIMENSION=384
EMBEDDING_BATCH_SIZE=4
EMBEDDING_WINDOW_OVERLAP_TOKENS=32
```

For offline execution, set `HF_HUB_OFFLINE=1` in the process environment after downloading the files. The provider also passes `local_files_only=True` and a filesystem path; missing model files are recorded as a failed embedding run rather than triggering a download.

On Python 3.12/Windows, the PyTorch CPU wheel is about 121 MiB and the MiniLM weight file is about 87 MiB. Transformers, Sentence Transformers, and their runtime dependencies add more; reserve roughly 1–2 GB for the optional installation and local model files. The 22.7M-parameter model's float32 weights are roughly 87 MiB, with additional PyTorch/runtime and activation memory. The initial batch size is four; keep it small on 8 GB RAM and benchmark before increasing it.

### Embedding API and Versioning

| Method and path | Behavior |
| --- | --- |
| `POST /api/knowledge/documents/{document_id}/embed` | Generate missing/current vectors for persisted chunks and return a durable run status |
| `GET /api/knowledge/documents/{document_id}/embeddings` | List embedding versions and identify the current version per chunk; vector bytes are not returned |
| `GET /api/knowledge/documents/{document_id}/embedding-runs` | List processing status and errors |

The endpoint uses the actual local model tokenizer and model maximum input length. A long persisted chunk is split into overlapping token-ID windows that cover the complete source chunk without truncation. Tokenizers without the legacy `prepare_for_model` API use native overflow windows, retaining all source tokens without decoding and re-tokenizing window fragments. Window embeddings are averaged and the final vector is L2-normalized. Each vector is stored as compact little-endian float32 bytes.

The additive tables `document_embedding_versions`, `current_document_embeddings`, and `document_embedding_runs` keep historical vectors, identify exactly one current version per chunk, and record processing status. Versions are keyed by source-text hash and model/configuration fingerprint. Repeating an unchanged request reuses stored vectors; source, model artifact/revision, batch, or window configuration changes produce a new version while retaining history.

## Phase 4.6: Local FAISS Vector Search

The project uses `faiss-cpu==1.16.1` with a CPU-only `IndexFlatIP` and L2-normalized 384-dimensional vectors. Inner product therefore represents cosine similarity for indexed and query vectors. FAISS is optional with respect to application startup; the package is loaded lazily only when an index operation or search runs.

Configure storage and search defaults in `.env`:

```dotenv
FAISS_INDEX_DIR=./data/faiss
FAISS_SEARCH_DEFAULT_TOP_K=10
FAISS_SEARCH_MAX_TOP_K=100
FAISS_INDEX_BATCH_SIZE=128
```

Install the pinned package into the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Indexes use generation-specific directories under `FAISS_INDEX_DIR/generations/`. An atomic `manifest.json` points to the complete active generation containing `index.faiss`, `mapping.json`, and `metadata.json`. Files in `data/faiss/` are excluded from Git. Rebuilding reads only current embedding pointers in bounded SQLite batches. Sync also reconciles the index with SQLite and leaves historical embedding records unchanged.

| Method and path | Behavior |
| --- | --- |
| `POST /api/knowledge/index/rebuild` | Rebuild the exact current embedding set from SQLite |
| `POST /api/knowledge/index/sync` | Rebuild only when current mappings/configuration differ |
| `GET /api/knowledge/index/status` | Report availability, generation, compatibility, and vector count |
| `POST /api/knowledge/search` | Search a 384-dimensional normalized query vector; accepts optional `document_id` and `top_k` |
| `POST /api/knowledge/search/text` | Embed a text query locally and return current, eligible chunks using the configured RAG threshold |
| `GET /api/knowledge/search/config` | Report non-secret text-query length, top-K limits, and configured threshold |

Search example:

```json
{
  "query_vector": [0.0, 0.0],
  "top_k": 10,
  "document_id": null
}
```

The vector example above is invalid because a real query must contain exactly 384 finite, L2-normalized values. The text-search endpoint instead accepts `{"query": "VPN connection issue", "top_k": 5}` and uses the already-installed local embedding model. It checks current embedding pointers and does not rebuild or synchronize the index. If the configured threshold is unset, returned relevance is explicitly unassessed. Search scores are descending inner-product/cosine scores; they are not probabilities or evidence of factual correctness. Missing or corrupt index files are reported as unavailable and require deliberate recovery.

### Retrieval relevance gate

`RAG_RETRIEVAL_MIN_SIMILARITY` remains optional and unset by default. When set, the inclusive threshold filters eligible candidates; `RAG_RETRIEVAL_MIN_ACCEPTED_SOURCES` controls the minimum accepted count. RAG generation fails closed: unassessed, empty, rejected, or partial evidence returns an explicit `insufficient_evidence` response recommending investigation, without calling Ollama or returning citations. Accepted sources retain their original attribution. Prompts prohibit inventing policies, prices, timelines, procedures, or citations, but neither a similarity threshold nor prompt instructions guarantee factual correctness.

Text search preserves its existing `results` behavior for compatibility, including diagnostic candidates when no threshold is configured. Additive response fields make the distinction explicit:

- `raw_candidates`: eligible, ranked candidates within the requested top-K, before threshold filtering. These are diagnostic data, not supporting evidence.
- `accepted_evidence`: only candidates that passed configured relevance filtering; empty when relevance is unassessed.
- `evidence_sufficient`: whether the retrieval gate passed, including the minimum-source policy, not proof that the sources answer every claim. Partial evidence may contain accepted candidates while this flag remains false.

The five-document evaluation cases are in `evaluation/uploaded_knowledge_relevance_v1.json`. With the local API running, evaluate the current uploaded corpus without uploading, embedding, synchronizing, or generating:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_uploaded_knowledge --json-report "$env:TEMP\uploaded_knowledge_relevance_v1_report.json"
```

Generated reports describe the currently uploaded corpus and can contain uploaded filename stems and local runtime paths. Keep them outside the repository and review them before sharing. Only reviewed synthetic datasets and deliberately curated synthetic reports belong in source control.

The report includes the corpus digest, per-case ranked scores, metrics at K, threshold comparisons, and limitations. The initial 22 synthetic cases comprise ten answerable queries, six unrelated queries, and six ambiguous or unsupported-policy queries. All ten answerable queries ranked the expected topic first. However, the duplicate-charge query scored only `0.4523`, while an unsupported escalation-deadline query scored `0.5875`. A diagnostic threshold of `0.5` accepted one no-evidence case and missed one answerable case; `0.6` rejected all twelve no-evidence cases but missed three answerable cases. Neither is a recommended setting.

These are small, manually labeled, topic-level judgments over five synthetic documents and ten chunks, with no held-out production traffic. Unsupported-policy labels mean the requested substantive answer is unavailable, even when a related guide can support a refusal or clarification. The score overlap does not justify a reliable production threshold. Leave the setting unset until representative evaluation supports a reviewed choice; while unset, search remains usable for inspection but knowledge-backed LLM generation abstains.

The FAISS wheel is roughly 16–18 MiB. The index stores 384 float32 values per vector, or 1,536 bytes per vector, plus mapping and native index overhead. On an 8 GB machine, rebuild and sync use bounded database batches and exact CPU search; no embedding model is loaded for these operations.

## Phase 3 AI Architecture

`app/services/ticket_intelligence.py` implements a deterministic keyword baseline. Category classification counts keyword and phrase matches across the subject and description for `account_access`, `billing`, `technical_issue`, and `product_inquiry`; unmatched tickets use `general_inquiry`. The confidence score is a heuristic based on match count and separation from the next category. It is not a calibrated probability and has not been evaluated against a labeled dataset.

## Local ML Solution Prediction

The separate local solution predictor uses scikit-learn TF-IDF word bigrams and character n-grams, followed by cosine nearest-neighbor retrieval over synthetic labeled support examples. It returns a one-line reference solution and synthetic matched-example identifiers. The similarity is not a probability, confidence estimate, or accuracy. Scores below the provisional `0.25` threshold abstain and do not replace the ticket's existing suggestion. The model contains no real customer data and is not trained on production approvals.

Install the declared requirements in the backend virtual environment, then train once from the backend directory:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_solution_model
.\.venv\Scripts\python.exe -m scripts.train_solution_model --legacy-v1
.\.venv\Scripts\python.exe -m scripts.evaluate_solution_model
.\.venv\Scripts\python.exe -m scripts.evaluate_solution_model --compare-baseline
```

The default v2 dataset preserves the original 84 examples by checksum and adds 66, retaining all 12 classes. Seed-42 scenario grouping freezes 33 original examples for evaluation; only the other 117 fit either TF-IDF vectorizer or the candidate artifact. Duplicate/near-duplicate validation and paired baseline evaluation are described in the [ML pipeline](../docs/architecture/ml-pipeline.md).

The JSON candidate defaults to `models/solution_predictor/v2.json`, ignored by Git; training refuses to overwrite an existing artifact. The application default remains `v1.json`: keep it active. Fresh installs recreate that retained all-84 artifact using explicit `--legacy-v1`, with the original dataset/cutoff and legacy JSON format; it is not an independent evaluation model. Ordinary training remains grouped and does not promote v2. Use `--output` for a new path. Artifacts contain validated vocabulary and TF-IDF weights, not executable pickle data, and require the same scikit-learn version. A missing, corrupt, or incompatible model reports unavailable rather than silently using rules. Artifact-specific identities are returned by health and retained in immutable prediction runs.

On the identical 33-row scenario holdout at unchanged threshold 0.25, retraining the baseline on 51 original rows gives 81.82% accuracy / 0.7968 macro F1; expanding to 117 training rows gives 78.79% / 0.7837. Abstentions increase from 0 to 4, accepted mistakes decrease from 6 to 3, and both reject all six unrelated examples. The original 100% result on a 17-row row-stratified split is not comparable. The observed decline is documented rather than fixed by tuning the holdout or threshold. These synthetic results do not establish real-world generalization or calibrated confidence; abstentions count as evaluation misses.

| Method and path | Behavior |
| --- | --- |
| `GET /api/ml/solution/health` | Report local model availability without exposing its filesystem path |
| `POST /api/tickets/{ticket_id}/predict-solution` | Explicitly run ML; persist accepted or abstained prediction runs, replacing the active suggestion only on acceptance |
| `GET /api/tickets/{ticket_id}/solution-prediction` | Read the latest prediction and whether it still matches the ticket and saved suggestion |

The ticket-creation API commits independently without running ML. After UI creation succeeds, the frontend separately requests prediction using the returned ID. Prediction failure does not fail ticket creation; progress and outcomes appear in the detail view. **Predict ML solution** remains available for explicit retries and API-created tickets; reload does not start inference. **Suggest solution** remains explicitly rule-based. New rule results and the active origin are persisted separately from historical ML output, model version, timestamp and dataset metadata. Legacy null origin stays unknown. The generated RAG draft remains separate and requires human review. Ticket or suggestion changes during accepted ML inference return `409` instead of overwriting concurrent edits.

Automatic post-create UI prediction and durable active-source attribution are
[implemented](../docs/architecture/ticket-prediction-workflow-proposal.md).
The [RAG mode distinction](../README.md#rag-modes-and-verification-scope)
separates the unchanged safe default, historical isolated integration evidence
and the explicitly enabled [isolated experimental profile](../docs/assessment/demonstration-guide.md#isolated-experimental-profile).
`RAG_DEMO_MODE_ENABLED` defaults to `false`; enabling it also requires
`RAG_DEMO_PROFILE=synthetic-ten-v1` and independently prepared SQLite, knowledge
and FAISS storage. `python -m scripts.prepare_rag_demo --directory <new-outside-project-directory>`
uses SQLite backup and copies existing artifacts without migrating or changing
the source. It prints process-local settings and the existing Uvicorn command.
The profile pins the evaluated MiniLM artifact, ten guide contents, 15 chunks,
384-dimensional embeddings, top-K 5 and a separate `0.622269` cutoff; the
production threshold setting is never overwritten. Startup refuses missing
local models or mismatched corpus/index configuration. Corpus contents are
rechecked before retrieval. Mode/model/corpus, actual invocation, structural
citation validation and excluded candidates are retained in the existing JSON
RAG snapshot; historical snapshots without them remain explicitly unrecorded.
No new schema migration is required. Human approval remains separate.

Supported component drafts use Ollama structured JSON output constrained to
the verified answer passage and a nonempty array of that component's accepted
source IDs. This does not attach citations server-side: the model must emit
them, and the existing validators still reject missing, duplicate, fabricated
or wrong-component references. At most one correction is allowed per draft,
with a component-specific format correction rather than the general
clarification-only exception. Empty, duplicate, excluded or inconsistent accepted
source mappings are rejected before supported-component generation reaches Ollama.
Structured output was tested only with local **Ollama 0.40.21** and
**llama3.2:3b**. No minimum compatible version is established; older or unsupported
installations can reject the schema or produce invalid output, which fails closed
without a compatibility fallback.

When persistence succeeds, internal `generation_attempts` snapshots retain original
raw model replies, validation errors, component IDs and allowed sources, including
failures after retry exhaustion. Unauthenticated generation and history APIs expose
only request ID, attempt number, validation success and error code, never raw audit
replies, expected answers or allowed-source lists from attempt records. This is
redaction, not authentication: existing ticket drafts and knowledge evidence remain
publicly accessible as before.

A failed run whose audit recovery commits successfully reports `audit_persisted:
true` with its original error code. If recovery cannot save the audit, HTTP 500
reports `audit_persistence_failed`, `audit_persisted: false` and the separate
`original_error_code`; attempts must not be claimed preserved. Previous successful
review drafts and approved responses remain unchanged. History reports
`audit_persisted: true` only for snapshots containing attempt records; legacy or
missing snapshots have unknown (`null`) audit state. An empty list does not
reconstruct history or prove that no model calls occurred. No migration is needed.

The cutoff has zero observed irrelevant top-5 hits across the 46-case plain
and structured-query evaluations, but misses 21/30 and 20/30 answerable cases,
respectively. It supports only a narrow synthetic demonstration, not production
coverage or an unseen-query guarantee. Real local password, VPN, failed-payment
and refund-review demonstrations pass. Explicit demo-mode multipart requests now
receive independent component queries through the unchanged retrieval gate.
The local model selects a verbatim answer passage from that component's accepted
evidence; the application verifies the quote against its cited source before
separately cited generation. Component drafts must retain the selected answer
without adding unsupported steps. Unsupported parts receive application-owned
abstentions. Original validated model texts and their supplied citations
remain separate from the composed review draft in existing JSON snapshots; no
schema migration or automatic citation attachment is involved. Human approval
remains mandatory. Password/refund-date and both-supported reset-email/expired-link
real cases are covered. Review/investigation or explicit unresolved-outcome wording
sets an application-owned conservative investigation-flag floor, so a false model
advisory cannot silently suppress that flag. To reproduce the opt-in
real-model cases, supply a prepared `LOCAL_RAG_DEMO_SETTINGS` JSON path and set
`RUN_LOCAL_RAG_DEMO_TESTS=1` before running `tests/test_local_rag_demo.py`.

The historical `solution_prediction_runs` table upgrade was additive. The new
nullable provenance column below requires an explicit migration of existing
tickets tables; `create_all` never alters those columns automatically.

### Independent suggestion provenance and existing database upgrade

`tickets.solution_provenance` is one nullable JSON column. Its versioned typed
snapshot stores the active source/reference and latest rule output, ruleset,
effective category, input hash and UTC timestamp. ML outputs/model metadata stay
in their existing runs. Ticket reads additionally resolve `active_ml_prediction`,
`last_ml_suggestion` and rule input freshness. The existing prediction endpoint
still returns the latest attempt, including abstentions.

`POST /api/tickets/{id}/active-suggestion` accepts `suggestion` (a saved
`local_ml` prediction-run ID or `rule_based` result ID) and
`expected_review_token`. Cross-ticket, abstained, missing, stale-input or
concurrently changed selections return `409`; malformed requests return `422`.
Client ticket create/update bodies cannot set provenance or read projections.
Switches leave human responses untouched and invalidate stale approval even
when the suggestion text is identical.

Template-response input and final approval context retain separate references,
text and response hashes. Historical rule-use snapshots survive replacement of
the latest rule. Approval records the active suggestion at approval, not proof
that a human used it. A template's derived draft attribution is hidden once a
different draft replaces it. Existing RAG sources/history remain authoritative
for RAG drafts; no retrieval, generation or threshold behavior changed.

**Operational gate: the genuine local database has NOT been migrated. Do not
restart this version against it or run the command below without separate
migration approval.** Fresh installations create the nullable column directly.
Startup rejects an existing unmigrated tickets table before any schema creation.

Migration plan after separate approval:

1. Re-identify the configured database and stop all its writers.
2. Create a new, non-overwriting SQLite `Connection.backup` backup outside the
   repository. Open it read-only; verify `PRAGMA integrity_check`, record counts,
   size and hash. Stop if any backup check fails.
3. Rehearse on a disposable copy. Compare existing rows, columns, indexes and
   integrity before/after; run the migration twice to prove the second is a no-op.
4. Only then run from the backend directory with the explicitly reviewed URL:

   ```powershell
   .\.venv\Scripts\python.exe -m scripts.migrate_solution_provenance --database-url $ReviewedDatabaseUrl
   ```

5. Verify the only addition is nullable `solution_provenance JSON`, existing rows
   are unchanged with null provenance, and counts/indexes/integrity are intact.
   Restart and test reads and new synthetic operations only after those checks.

The migration has no backfill, drop, reset or downgrade. SQLite DDL rollback is
not promised. Disposable tests verify backup recovery into a separate database;
any genuine recovery/overwrite requires a separately reviewed plan and approval.
New snapshots preserve the latest rule, not every rule execution. ML history
remains persisted, but the UI exposes active/latest accepted output rather than
a complete history browser. List reads perform bounded per-ticket ML lookups.

Priority prediction uses explicit critical, high, and low urgency phrases plus the category as a fallback signal. It also returns a rule-strength heuristic, not a statistically calibrated confidence. When no strong signal is present it predicts `medium`. The existing manually entered priority is preserved unless the prediction endpoint is explicitly called. `urgent` remains accepted for compatibility with existing tickets; the predictor emits `critical` for its highest urgency level.

Solution suggestions are category-specific safe templates that request useful diagnostic or transaction details without asserting company policy or requiring secrets. The response draft uses the customer name, subject, ticket details, and suggestion. It avoids guarantees and remains in `generated_response` for human review; no messages are sent. If key details are absent, the service asks for clarification instead of inventing instructions.

### AI Endpoints

All endpoints use `POST /api/tickets/{ticket_id}/...`, return `404` when the ticket is missing, and persist their result:

`GET /api/tickets/{ticket_id}` returns the current ticket or `404`. Dynamic values remain available separately through `GET /api/tickets/{ticket_id}/fields`.

| Endpoint | Result |
| --- | --- |
| `/api/tickets/{ticket_id}/classify` | `predicted_category`, `confidence_score`; updates the ticket category |
| `/api/tickets/{ticket_id}/predict-priority` | `predicted_priority`, `confidence_score`; updates priority only on explicit request |
| `/api/tickets/{ticket_id}/generate-solution` | `predicted_solution`; stores the suggestion |
| `/api/tickets/{ticket_id}/generate-response` | `generated_response`; stores a draft and creates a solution first |

### Final Response Approval

`POST /api/tickets/{ticket_id}/final-response` accepts a human-approved response, saves it as `final_response`, marks the ticket `resolved`, and leaves the generated draft and predicted solution unchanged. The response is required, trimmed, limited to 10,000 characters, and rejects additional fields. An identical submission to an already-resolved ticket is idempotent. Replacing an existing response requires `replace_existing: true` and the `review_token` returned by a fresh ticket read as `expected_review_token`; stale review tokens or concurrent updates return `409`. Clients should also send `expected_updated_at`. Closed tickets cannot be resolved through this action. The frontend fetches the latest ticket before confirmation and preserves unsent editor text when it detects changes.

Example request:

```json
{
	"final_response": "Please retry the password reset flow and reply with any error shown."
}
```

Example classification response:

```json
{
	"predicted_category": "billing",
	"confidence_score": 0.94
}
```

Example priority response:

```json
{
	"predicted_priority": "high",
	"confidence_score": 0.82
}
```

Create a ticket with `POST /api/tickets` before invoking an AI endpoint:

```json
{
	"customer_name": "Jordan Lee",
	"subject": "Unexpected invoice charge",
	"description": "I was charged twice for my subscription.",
	"category": "general_inquiry",
	"priority": "medium"
}
```

### Limitations

- The keyword baseline is not a trained machine-learning model and may misclassify wording it does not recognize.
- Confidence scores indicate rule-match strength only; they are not accuracy estimates.
- The separate solution predictor is trained on synthetic examples; its metrics do not establish real-world generalization.
- The non-RAG response-template endpoint remains separate from local Ollama/RAG response generation.
- Review AI results before using them in customer communications; human approval is required for final responses.

## Phase 4.7: Local Ollama LLM

Ollama must remain a separate local process. The backend connects to `OLLAMA_BASE_URL` through HTTPX and does not load a model during FastAPI startup.

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
OLLAMA_CONNECTION_TIMEOUT_SECONDS=3
OLLAMA_GENERATION_TIMEOUT_SECONDS=90
OLLAMA_MAX_PROMPT_CHARS=12000
OLLAMA_MAX_OUTPUT_TOKENS=800
OLLAMA_TEMPERATURE=0.2
OLLAMA_TOP_P=0.9
OLLAMA_KEEP_ALIVE=5m
OLLAMA_NUM_CTX=4096
```

| Method and path | Behavior |
| --- | --- |
| `GET /api/llm/health` | Ollama version and configured-model availability |
| `GET /api/llm/models` | Local model names and metadata |
| `POST /api/llm/generate` | Generate text from a supplied prompt without ticket or RAG integration |

Example generation request:

```json
{
  "prompt": "Write a polite draft acknowledging a password-reset error.",
  "options": {
    "temperature": 0.2,
    "top_p": 0.9,
    "max_output_tokens": 800,
    "num_ctx": 4096
  }
}
```

The provider uses Ollama `/api/chat` with `stream=false`, bounded prompts/options, one in-flight generation, 5-minute keep-alive, and no cloud fallback. It returns only usable text and generation metadata; internal prompts and stack traces are not exposed. Missing models return `409`, unavailable Ollama returns `503`, timeouts return `504`, and malformed/server responses return `502`.

Automated tests mock HTTPX. For an explicit real-model check, set `OLLAMA_LIVE_SMOKE=1` and run:

```powershell
$env:OLLAMA_LIVE_SMOKE="1"
pytest tests/test_ollama_integration.py::test_real_llama32_3b_smoke -q
Remove-Item Env:OLLAMA_LIVE_SMOKE
```

The Ollama 3B model is approximately 2 GB on disk. On a 16 GB physical-memory system, retain capacity for FastAPI, FAISS, Python, Windows, and model runtime; generation uses CPU by default and 4096 context. No model weights are downloaded by application startup or ordinary tests.

## RAG Citation Validation

For sufficient evidence, RAG output that contains a company-specific claim or procedure must cite at least one allowed source included in the prompt. Citation-free output is limited to clarification-only questions or safe recommendations for further investigation; insufficient-evidence runs use the static investigation response without calling Ollama. Source IDs and metadata are generated and validated server-side, and cited IDs are mapped to source snapshot rows in the generation response. Invalid or missing required citations fail the run without replacing the existing draft.

Citation validation is structural, not semantic: the system checks that a cited ID belongs to an included source snapshot, but does not prove that the source entails every statement in the response. Similarity scores and citation presence are not proof of factual correctness. Human review remains required.

The prompt explicitly treats an existing ML-predicted solution as unverified, not citable evidence. Copying or paraphrasing a retrieved procedure still requires model-generated references: evidence labeled `[S1]` is cited as `"source_references":["S1"]`, not an inline citation or an empty array. The model must select only supplied IDs that support its claims; the server does not attach citations after generation. The optional real-Ollama orchestration regression requires a completed, cited procedure and verifies draft persistence without changing an approved final response. A model can still fail citation instructions; invalid output remains rejected after the bounded correction attempt.

Optional dynamic fields are excluded from RAG by default. An operator may set `RAG_ALLOWED_DYNAMIC_FIELD_NAMES` to a JSON array of reviewed non-sensitive field names; an agent must also explicitly select each allowed field. Recognized sensitive names are filtered even when configured. Name filtering and redaction are heuristic, not a guarantee: a benign-looking field, ticket text, or document can still contain unrecognized sensitive information. Do not configure sensitive fields, review content before generation, and do not treat this as a production privacy boundary.

## Sample Knowledge Base

The repository preserves ten synthetic Markdown documents directly in `../sample_knowledge/`. The five older numbered articles remain available as legacy examples. Five separately maintained baseline articles in `../sample_knowledge/evaluated_baseline/`, combined with the five non-numbered expanded root articles, reproduce the ten-document corpus used by the v2 evaluation. Upload only that specified set for evaluation, process each document, generate embeddings, and synchronize FAISS. Do not upload all fifteen articles recursively.

Five additional demonstration articles cover lost MFA devices, VPN diagnostic comparisons, payment reconciliation evidence, cancellation-state review, and escalation ownership/handoffs. These explicitly synthetic guides add diagnostic distinctions rather than real company policies, deadlines, prices, or guarantees.

Use isolated storage and a temporary database while testing these documents. Do not rebuild or synchronize a production FAISS index.

### Expanded retrieval and real-generation evaluation

`evaluation/uploaded_knowledge_relevance_v2.json` contains 46 explicitly labeled cases: 30 answerable questions and 16 ambiguous, unsupported-policy, or unrelated questions. Labels reference uploaded filename stems and zero-based chunk indices. The evaluation targets the maintained demonstration corpus identified above, which is not interchangeable with the older numbered repository samples.

Run the read-only evaluation against the local backend from the `backend` directory:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_uploaded_knowledge --dataset evaluation\uploaded_knowledge_relevance_v2.json --json-report "$env:TEMP\rag-retrieval-v2.json"
```

In the expanded local demonstration corpus (10 documents, 15 chunks, 15 real 384-dimensional embeddings/vectors), measured recall@1/3/5 was 0.551111/0.897778/0.980556; precision@1/3/5 was 0.630435/0.405797/0.273913. Answerable-query hit rate@5 was 30/30. Recall is averaged over answerable queries; precision and MRR include all 46 queries. Labels include supporting text in overlapping chunks, but topic-level labels and a small synthetic corpus limit these measurements.

A measured **test-only** boundary of 0.589976 accepted none of the 16 no-evidence queries, but rejected all relevant evidence for 12/30 answerable queries and admitted one irrelevant chunk on an otherwise answerable query. It is overfit to this dataset, not a production recommendation. `RAG_RETRIEVAL_MIN_SIMILARITY` remains unset by default; live RAG continues to abstain without an assessed threshold. Cosine similarity does not establish factual support or multipart completeness.

Opt-in tests copy the live SQLite database using SQLite backup, copy its FAISS index into temporary storage, and use the real local embedding model and Ollama. They never approve live tickets. Supply the matching evaluation report so the fixture can check the index generation and select its measured demonstration boundary:

```powershell
$env:RUN_LOCAL_RAG_REVIEW_TESTS="1"
$env:LOCAL_RAG_EVALUATION_REPORT="$env:TEMP\rag-retrieval-v2.json"
$env:LOCAL_RAG_REVIEW_REPORT="$env:TEMP\rag-review-results.json"
.\.venv\Scripts\python.exe -m pytest tests\test_local_rag_review.py -q -s
Remove-Item Env:RUN_LOCAL_RAG_REVIEW_TESTS, Env:LOCAL_RAG_EVALUATION_REPORT, Env:LOCAL_RAG_REVIEW_REPORT
```

The scenarios cover password reset, VPN troubleshooting, duplicate payments, unknown refund eligibility, and an unrelated query. They capture raw retrieval candidates, accepted evidence, real model output, call counts, saved drafts, and citation mappings. The password case explicitly submits an edited final response only in the isolated copy; generation alone leaves every final response unset. Separate cases verify that the same real corpus with an unset threshold never reaches Ollama. Structural citation checks and limited claim-pattern assertions still require manual factual review.

## Persisted RAG Results and Existing-Database Upgrade

New databases include a nullable JSON `ticket_rag_runs.result_snapshot` column.
It atomically stores each successful or safely abstained run's original draft,
assessments, explicit abstention reason, accepted evidence excerpts, source IDs
and validated citation mapping alongside the existing source rows. Human edits
remain in `tickets.final_response`; history does not reconstruct an old draft
from the ticket's current text.

For an existing database, stop its backend and back up the database first. From
the backend directory, run the explicit additive migration against the intended
database, then restart:

```powershell
.\.venv\Scripts\python.exe -m scripts.migrate_rag_snapshots --database-url "sqlite:///./data/tickets.db"
```

The migration adds only the nullable column, is idempotent and does not backfill
invented citations or alter ticket rows. Startup fails with an actionable message
if an existing RAG table still requires migration. Verify on a database copy
before upgrading genuine data.

`GET /api/tickets/{ticket_id}/rag-response` returns the latest attempt's persisted
status/error/timestamps, the latest saved draft run's metadata, and its complete
saved response when available. A later failed attempt does not hide an earlier
saved response. Older rows without snapshots return metadata and a null response;
their missing draft/citation details cannot be recovered reliably.

RAG and text-search responses expose `abstention_reason`; clients must not infer
the cause from a null threshold alone. An empty index, unassessed relevance,
below-threshold evidence, unusable excerpts and model-declared insufficiency are
distinct outcomes. RAG failures retain the existing `detail` message and add
`error_code`; HTTP status alone does not establish a citation failure.

Clients refresh complete ticket state after AI mutations. A final-response `409`
invalidates the preview, refreshes the ticket/draft and requires renewed review
without discarding unsent edits. No retry automatically approves a response.

## Setup

Run these commands in PowerShell from the `backend` directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

The default SQLite database is created at `backend/data/tickets.db` when the application starts. Set `DATABASE_URL` in `.env` to use another SQLite path, for example `sqlite:///./data/local.db`.

## Run the Backend

```powershell
uvicorn app.main:app --reload
```

The health endpoint is available at `http://127.0.0.1:8000/api/health`. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

## Run Tests

```powershell
pytest
```

Tests create temporary SQLite databases and do not use the configured application database.