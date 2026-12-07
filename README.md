# AI Customer Ticket Response System

A local support-workspace assessment implementation for ticket management, trained one-line solution prediction, local knowledge retrieval, and human-reviewed response drafts. It does not send customer responses automatically and is not production-secure.

**NTT DATA email-ZIP submission:** start with the
[complete Windows fresh-directory setup](docs/setup/assessment-zip-setup.md).
Deployment and Git history are not required for evaluator setup. The source-only submission excludes
databases, local environment files, model weights, FAISS indexes and dependencies.
All AI inference is local: **no cloud AI API or API key is required**.
Initial public package/model downloads need internet or a prepared offline bundle.

## Problem Statement

Support staff need a consistent place to record customer issues, find relevant local guidance, prepare a response draft, and retain an explicit human-approved resolution. This assessment system demonstrates that workflow using synthetic data and local AI components.

## Main Features

- Ticket creation, search, filters, sorting, detail reads, updates, status changes, and deletion.
- Configurable typed ticket fields stored separately from ticket columns.
- Trained local one-line solution prediction with provenance and abstention.
- Local document upload, extraction, chunking, embeddings, FAISS indexing, and semantic search.
- Ollama-backed grounded response drafts with source-evidence review.
- Explicit human editing and approval before a final response is saved.
- Persisted original RAG drafts, assessment reasons, accepted excerpts and citation mappings restored after reload.

## Technology Stack

- Backend: Python 3.12, FastAPI, Pydantic, SQLAlchemy, SQLite.
- ML: scikit-learn TF-IDF word/character features and cosine nearest-neighbor retrieval.
- Retrieval: Sentence Transformers MiniLM, FAISS CPU, local Ollama.
- Frontend: React 19, TypeScript, Vite, Tailwind CSS, TanStack Query, Vitest.

## Architecture

```mermaid
flowchart LR
    UI[React 19 frontend] --> API[FastAPI backend]
    API --> DB[(SQLite)]
    API --> ML[Trained TF-IDF predictor]
    API --> EMB[Local MiniLM embeddings]
    EMB --> FAISS[Local FAISS index]
    FAISS --> KB[Document chunks]
    KB --> API
    API -->|Assessed, sufficient evidence| OLLAMA[Local Ollama]
    OLLAMA --> API
    API --> UI
```

The backend stores tickets, dynamic field definitions and values, document metadata/chunks, embedding runs, FAISS generation metadata, RAG result/source snapshots, solution provenance, and approved final responses. The frontend provides ticket operations, knowledge management/search, dynamic-field administration, and local service status. MiniLM produces normalized 384-dimensional float32 vectors; FAISS inner-product search therefore measures cosine similarity, not factual correctness.

## Screenshots

These are genuine captures of the current application using **isolated synthetic tickets**, active ML v1, and the explicitly enabled synthetic RAG profile, not the genuine ticket database:

| Screen | Capture |
| --- | --- |
| Dashboard and actual service health | [Dashboard](documentation/screenshots/01-dashboard.png) |
| Synthetic ticket workspace | [Ticket listing](documentation/screenshots/02-tickets.png) |
| Automatic local ML prediction | [Ticket details](documentation/screenshots/03-ml-prediction.png) |
| Independent ML/rule provenance | [Suggestion provenance](documentation/screenshots/04-provenance.png) |
| Evaluated ten-guide corpus | [Knowledge library](documentation/screenshots/05-knowledge.png) |
| Real local generation and evidence | [RAG draft and citations](documentation/screenshots/06-rag-evidence.png) |
| Explicit human review and approval | [Human approval](documentation/screenshots/07-human-approval.png) |

See the [two-minute demonstration script](docs/assessment/two-minute-demo.md) and
[final verification scope and limitations](docs/assessment/final-verification.md).
The screenshot profile does not change standard-mode behavior or its unset threshold.

## Project Structure

```text
AI-CUSTOMER-TICKET-RESPONSE-SYSTEM/
├── README.md
├── ASSESSMENT_AUDIT.md
├── .env.example
├── .gitignore
├── docs/
│   ├── architecture/
│   ├── api/
│   ├── setup/
│   └── assessment/
├── backend/
│   ├── app/
│   ├── scripts/
│   ├── evaluation/
│   └── tests/
├── frontend/
│   ├── public/
│   └── src/
└── sample_knowledge/
```

Additional documentation:

- [System architecture](docs/architecture/system-architecture.md)
- [Backend architecture](docs/architecture/backend-architecture.md)
- [Frontend architecture](docs/architecture/frontend-architecture.md)
- [ML pipeline](docs/architecture/ml-pipeline.md)
- [Automatic ticket prediction and independent suggestion provenance](docs/architecture/ticket-prediction-workflow-proposal.md)
- [RAG pipeline](docs/architecture/rag-pipeline.md)
- [API documentation](docs/api/api-documentation.md)
- [Windows setup](docs/setup/windows-setup.md)
- [Assessment ZIP: complete setup and initialization](docs/setup/assessment-zip-setup.md)
- [Local AI setup](docs/setup/local-ai-setup.md)
- [Troubleshooting](docs/setup/troubleshooting.md)
- [Assessment requirements mapping](docs/assessment/requirements-mapping.md)
- [Demonstration guide](docs/assessment/demonstration-guide.md)
- [Repository inventory](docs/assessment/repository-inventory.md)

## Requirements

- Windows PowerShell
- Python 3.12 x64 for the documented constrained installation
- Node.js 24 LTS and npm (verified host: 24.16.0 / 11.13.0)
- Local Ollama
- Local CPU MiniLM model files
- Windows x64; recommend 16 GB RAM and 10 GB free disk for local dependencies/models (planning estimates)
- Native `curl.exe` for the optional multipart PowerShell example

Python 3.12 is the documented requirement: the pinned NumPy and SciPy versions require Python >=3.12, and the constrained Windows environment was verified on 3.12. Other Python versions are not certified by these instructions. Ollama and MiniLM inference remain local; the application does not use a cloud AI provider.

## Backend Setup

Run from the repository root:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt -r requirements-embeddings.txt
.\.venv\Scripts\python.exe -m pip check
Copy-Item .env.example .env
```

Do not copy or use an existing production `.env`, database, knowledge directory, FAISS directory, or model artifact. Use a unique isolated SQLite database and storage paths for assessment and testing.

### Database setup

By default, when started from `backend/`, the app creates `backend/data/tickets.db` and its tables with SQLAlchemy `create_all`. For a clean assessment run, set `DATABASE_URL`, `KNOWLEDGE_STORAGE_DIR`, and `FAISS_INDEX_DIR` to fresh temporary locations before starting the backend.

In a new extraction, initialize explicitly from `backend` if desired:

```powershell
if (Test-Path .\data\tickets.db) { throw "Use a fresh extraction; do not overwrite existing data." }
.\.venv\Scripts\python.exe -c "from app.core.config import get_settings; from app.db.session import create_database_engine; from app.db.init_db import initialize_database; engine=create_database_engine(get_settings().database_url); initialize_database(engine); engine.dispose(); print('Fresh database initialized.')"
```

No database server or prebuilt database is needed. A fresh database already has
the current schema and does not need the legacy migration below.

Existing databases created before RAG result snapshots need an explicit additive upgrade. Stop database writers, create and verify a consistent SQLite backup outside the repository, and rehearse the migration on a copy first. From the backend directory, supply the URL of the actual database:

```powershell
.\.venv\Scripts\python.exe -m scripts.migrate_rag_snapshots --database-url "sqlite:///./data/tickets.db"
```

This idempotently adds one nullable JSON column without updating existing ticket contents or inventing historical citations. Startup reports an actionable error if that upgrade is missing. `create_all` is not a general migration framework. See [the migration contract](backend/README.md#persisted-rag-results-and-existing-database-upgrade) before upgrading an existing database; do not delete or recreate it to bypass the check.

Existing older tickets tables also need the explicit nullable suggestion-provenance
upgrade. Phase 16 verified that upgrade with a retained backup and unchanged
original ticket content. Fresh databases already include it; startup refuses
missing columns instead of silently migrating.
See the [separately approved backup/rehearsal/migration plan](backend/README.md#independent-suggestion-provenance-and-existing-database-upgrade).

### Train the solution model

The included dataset is synthetic:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_solution_model
.\.venv\Scripts\python.exe -m scripts.train_solution_model --legacy-v1
.\.venv\Scripts\python.exe -m scripts.train_solution_model
```

The explicit `--legacy-v1` command reproduces the retained all-84 v1 artifact for the unchanged default application path. It is not an independent evaluation model. The ordinary command separately creates the **unpromoted** `models/solution_predictor/v2.json` candidate; both commands refuse overwrites. Do not select v2 for this demonstration. The expanded corpus contains 150 synthetic examples across 12 classes: 117 training and 33 frozen scenario-holdout rows. Both candidate vectorizers fit only training text. Comparable accuracy declined from 81.82% to 78.79%, so v1 remains active. See the [ML evaluation and limitations](docs/architecture/ml-pipeline.md), including the gardening-query false positive in both models. Reuse the constrained scikit-learn version for reproducible artifacts.

### Prepare the local embedding model

The application is configured for `sentence-transformers/all-MiniLM-L6-v2` in CPU mode.

```dotenv
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_MODEL_REVISION=local
EMBEDDING_MODEL_PATH=./models/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
EMBEDDING_EXPECTED_DIMENSION=384
```

Download the public evaluated revision from `backend` while online:

```powershell
$env:HF_HUB_OFFLINE="0"
.\.venv\Scripts\hf.exe download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir .\models\all-MiniLM-L6-v2 --include "*.json" --include "*.txt" --include "model.safetensors"
$env:HF_HUB_OFFLINE="1"
```

The application does not download model weights during ordinary startup.
Keep `EMBEDDING_MODEL_REVISION=local` as the application configuration label;
the download command pins the public artifact revision.

### Prepare Ollama

Install Ollama for Windows and start its desktop application, or run
`ollama serve` in a separate terminal if it is not already running. Then:

```powershell
ollama pull llama3.2:3b
ollama list
```

The tested local Ollama model is `llama3.2:3b`. Backend defaults also support local loopback configuration only:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
```

### Start the backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: `http://127.0.0.1:8000/docs`.

## Frontend Setup

Use a new PowerShell terminal opened at the extracted project root:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env
npm run dev -- --port 5173 --strictPort
```

Default frontend URL: `http://127.0.0.1:5173`. Vite loads `DEV_API_PROXY_TARGET`
from the copied environment file when `VITE_API_BASE_URL=/api`; an explicit
process-environment value takes precedence.

## Sample Knowledge Base

Synthetic Markdown documents are included in [sample_knowledge](sample_knowledge):

- Password recovery and account access
- VPN troubleshooting
- Billing and payment troubleshooting
- Refund policy
- Account support escalation
- Lost MFA devices and safe account recovery
- VPN diagnostic comparisons
- Payment reconciliation evidence
- Cancellation-state review
- Escalation ownership and handoff

These documents use fictional guidance and no real customer data. The five
older numbered articles are preserved unchanged. The five separately maintained
[evaluated baseline articles](sample_knowledge/evaluated_baseline) plus the five
non-numbered expanded root articles form the ten-document, fifteen-chunk corpus
used by the 46-case evaluation. Do not mix in the numbered legacy articles for
that evaluation: filenames, chunk labels and policy assumptions differ.

Demonstration workflow:

1. Start the backend and frontend against isolated storage.
2. Open Knowledge base.
3. Upload the ten evaluated articles specified above, not all fifteen recursively.
4. Process each document.
5. Generate embeddings for each document.
6. Synchronize the FAISS index.
7. Use Knowledge search or create a synthetic ticket and generate a RAG draft.

Do not synchronize, rebuild, or delete indexes in a production dataset.

After processing and embedding all ten articles, explicitly initialize FAISS:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/knowledge/index/sync
Invoke-RestMethod http://127.0.0.1:8000/api/knowledge/index/status
```

The [complete PowerShell ingestion loop](docs/setup/assessment-zip-setup.md#8-upload-process-embed-and-synchronize-the-evaluated-corpus)
uploads, processes and embeds each document through supported APIs with failure
checks. Expected defaults: 10 documents, 15 chunks/embeddings/vectors, dimension 384.
No database, model or index is assumed to be inside the submission.

## Assessment Workflow

1. Create a synthetic ticket.
2. For a UI-created ticket, review automatic local ML prediction progress and its separate result. Use **Predict ML solution** for an explicit retry or an API-created ticket.
3. Search and retrieve local document chunks.
4. Request a RAG draft. With the default unset threshold, expect a saved investigation draft without requesting Ollama generation, not a knowledge-backed answer.
5. Review citations and evidence.
6. Edit the draft as a human reviewer.
7. Explicitly confirm and save the final response.

The rule-based ticket actions remain distinct from the trained solution predictor. ML similarity and FAISS similarity are not probabilities or factual-correctness guarantees.

The UI starts automatic ML prediction only after successful creation, using the
returned ticket ID. Pending/running, success, abstention and failure are displayed
separately; prediction failure does not undo creation. Reload reads saved results
without repeating creation or inference. The manual action remains available.
This is browser-side orchestration, not automatic prediction inside the ticket
creation API or a durable worker. See the
[implemented workflow and provenance contract](docs/architecture/ticket-prediction-workflow-proposal.md).
New rule results, active source and retained ML output remain independently
identifiable after reload. Saved current-input suggestions can be selected
without another inference request; human approval stays explicit. Template-input
and active-at-approval references are distinct. Legacy provenance stays unknown.

### RAG modes and verification scope

| Scope | Status and behavior |
|---|---|
| Default safe RAG mode | Implemented. An unset relevance threshold leaves candidates unassessed; ticket RAG saves an investigation draft with no accepted citations and no Ollama generation. Health/model checks may still contact Ollama. |
| Current live application | The Phase 14 read-only configuration check confirmed that the threshold remains unset. This is a configuration observation, not a new successful live generation or complete service-health check. |
| Historical integration results | Completed isolated tests used a measured test-only boundary for real cited generation. They did not enable positive generation in the live application. |
| Isolated experimental demonstration | Explicitly opt-in `synthetic-ten-v1` profile with separate database, knowledge and index copies, pinned corpus/model checks and a separately evaluated cutoff. See the [launcher and limitations](docs/assessment/demonstration-guide.md#isolated-experimental-profile). Multipart requests use independent retrieval and verified answer passages, preserve original cited model drafts, and explicitly decline unsupported components. Both-supported and partial-evidence real scenarios are tested; this is not production calibration. |

### Evidence, citations and restored history

The API distinguishes diagnostic candidates from accepted evidence and reports
the actual abstention reason. Rejected or unassessed candidates do not enter the
LLM prompt as supporting evidence. The live threshold is intentionally unset:
the 46-case synthetic evaluation is not production calibration.

When generation is permitted, Ollama must return structured source identifiers
referencing only included evidence. Unknown, excluded or missing required
citations are rejected; the server does not attach citations after generation.
These checks do not prove semantic entailment or guarantee hallucination
prevention.

`GET /api/tickets/{id}/rag-response` restores the original saved draft, status,
timestamps, accepted excerpts and exact source/citation mapping separately from
later human edits. Legacy runs without snapshots expose metadata only. Approval
still requires explicit confirmation; stale conflicts preserve unsent editor
text, refresh current server state and require renewed review. Unsent editor
text itself is not autosaved across reloads.

## Assessment Compliance

The repository includes ticket workflows, a locally trained synthetic-data solution model, local knowledge processing and retrieval, local Ollama generation, typed dynamic fields, explicit human approval, test suites, evaluation data, sample knowledge documents, and installation documentation. The retained v1 model uses 84 synthetic labeled examples; the expanded corpus has 150, with its separate candidate fitted on 117 and 33 reserved for evaluation. Synthetic held-out results are not evidence of real-world generalization. See [ASSESSMENT_AUDIT.md](ASSESSMENT_AUDIT.md) and [requirements mapping](docs/assessment/requirements-mapping.md).

## Test Commands

Use an isolated database/storage directory before running tests:

```powershell
cd backend
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider

cd ..\frontend
npm run test
npm run typecheck
npm run lint
npm run build
```

Real-model integration tests are opt-in and require local MiniLM/Ollama files. They must not run against production data.

For the complete local integration run, first prepare the ten-document synthetic
demonstration corpus under the backend's default data/index paths, install the
local model files and start the loopback backend. The evaluator is read-only;
the real-corpus review fixtures copy the SQLite database/index into temporary
storage and never approve source tickets. Run from `backend`:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_uploaded_knowledge --dataset evaluation\uploaded_knowledge_relevance_v2.json --json-report "$env:TEMP\rag-retrieval-v2.json"
$env:RUN_LOCAL_OLLAMA_RAG_TEST="1"
$env:RUN_LOCAL_RAG_REVIEW_TESTS="1"
$env:RUN_LOCAL_E2E_RAG_TEST="1"
$env:OLLAMA_LIVE_SMOKE="1"
$env:LOCAL_RAG_EVALUATION_REPORT="$env:TEMP\rag-retrieval-v2.json"
$env:LOCAL_RAG_REVIEW_REPORT="$env:TEMP\rag-review-results.json"
.\.venv\Scripts\python.exe -m pytest -q -ra --tb=short
Remove-Item Env:RUN_LOCAL_OLLAMA_RAG_TEST, Env:RUN_LOCAL_RAG_REVIEW_TESTS, Env:RUN_LOCAL_E2E_RAG_TEST, Env:OLLAMA_LIVE_SMOKE, Env:LOCAL_RAG_EVALUATION_REPORT, Env:LOCAL_RAG_REVIEW_REPORT
```

The fixture's measured boundary is test-only and does not change the live
threshold. Keep generated reports local: they can include runtime paths and
uploaded filename stems. Missing real-integration prerequisites must be
reported, not replaced with mocks or described as a successful real run.

## Verified Assessment Results

The following results record completed acceptance/release checks, not tests
automatically rerun for each documentation edit or a statement that every
current live ticket can generate a cited answer.

- Backend: 389 passed, zero skipped, with all real-integration opt-ins enabled
- Frontend: 172 passed
- TypeScript typecheck: passed
- ESLint: passed
- Production build: passed
- Real local MiniLM/FAISS/Ollama integration: included in the backend run
- Ticket list at 1440 x 900, 768 x 1024 and 390 x 844: verified in both themes
- Original RAG draft/source restoration: verified after reload and application restart

Phase 12 repeated these checks in a fresh source-only directory with new Python
and npm dependencies, SQLite database, trained solution artifact, downloaded
MiniLM files, ten ingested articles and a 15-vector FAISS index. The copied
frontend environment template, real HTTP proxy, ticket creation, ML prediction,
safe RAG abstention, explicit edited-response submission and persistence passed.
The 46-case retrieval evaluation remains provisional, not a production threshold.

The host's existing Python, Node, native runtimes and shared Ollama installation
and model were reused; a fresh OS/Ollama installation or model pull was not
repeated. The backend reports 24 existing HTTP 422/413 deprecation warnings;
the build reports two upstream Zod/Rollup annotation warnings. npm installation
also warns about deprecated `whatwg-encoding` and the locked ESLint version.
An anonymous public-model download warns about unauthenticated Hub access;
no token is required. None of these checks certifies production readiness.

The viewport and reload/restart entries above refer to completed Phase 10
acceptance checks, not a repeated full browser audit in Phase 12.

## Configuration

Copy [backend/.env.example](backend/.env.example) and [frontend/.env.example](frontend/.env.example). The environment template documents database/storage paths, embedding, solution-model, FAISS, RAG, and Ollama settings. A RAG similarity threshold is intentionally unset until measured on representative real-world data.

## Troubleshooting

- Verify both `http://127.0.0.1:8000/api/health` and
  `http://127.0.0.1:5173/api/health` return JSON, not the frontend HTML page.
- If native imports fail, check Python x64, the constrained dependencies and
  the Microsoft Visual C++ x64 Redistributable.
- Missing weights, unprocessed documents and an unsynchronized index are
  truthful unavailable states; complete the initialization steps rather than
  replacing calls with mocks.
- An unset-threshold investigation draft is expected, not a connection failure.
  Do not enable an arbitrary threshold to force generation.
- Use [detailed troubleshooting](docs/setup/troubleshooting.md) for ports,
  CORS/proxy, Ollama, model and migration errors.

## Known Limitations

- Authentication and authorization are absent.
- FAISS locking is process-local, not cross-process.
- Legacy runs without complete snapshots cannot restore missing draft/citation details.
- Privacy filtering is heuristic, not a production privacy boundary.
- The retained solution model uses 84 synthetic examples; the separate expanded candidate trains on 117 of the 150-example corpus and has lower scenario-holdout accuracy.
- The test RAG threshold is not production-certified.
- Existing databases require backup and the explicit RAG-snapshot and suggestion-provenance migrations; unrelated schema upgrades still need separate migration review.
- Committed training/evaluation fixtures and sample knowledge are synthetic. Local databases, uploads, backups, model artifacts and generated operational reports must not be published.

See [ASSESSMENT_AUDIT.md](ASSESSMENT_AUDIT.md) for the release matrix and [backend/README.md](backend/README.md) for API-level documentation.
