# Repository Inventory

This inventory groups homogeneous file sets by directory to keep the review readable. Exact filenames are retained for top-level configuration, entry points, datasets, reports, and documentation. No source files were moved during organization.

| Existing path / file set | Purpose | Required | Type | Location dependency |
|---|---|---:|---|---|
| `README.md` | Project overview, setup, workflow, compliance, limitations | Yes | Documentation | Links to docs and component READMEs |
| `ASSESSMENT_AUDIT.md` | Verified requirement matrix and risk record | Yes | Documentation | References backend/frontend paths and API routes |
| `.gitignore` | Excludes local runtime artifacts and secrets | Yes | Configuration | Repository root controls all subdirectories |
| `.env.example` | Root index of component configuration | Useful | Configuration | Values are copied to backend/frontend templates; not loaded directly by app |
| `backend/.env.example` | Supported backend settings | Yes | Configuration | Loaded by Pydantic from backend working directory |
| `frontend/.env.example` | Vite API/proxy variables | Yes | Configuration | Read by Vite at frontend startup/build |
| `backend/requirements.txt` | Backend runtime/test dependencies | Yes | Configuration | Installed from backend working directory |
| `backend/requirements-embeddings.txt` | Optional Sentence Transformers dependencies | Yes for embeddings | Configuration | Installed after base requirements |
| `backend/app/main.py` | FastAPI app factory, lifecycle, router registration | Yes | Source | Uvicorn imports `app.main:app`; depends on component modules |
| `backend/app/api/routes/*.py` | HTTP endpoints for tickets, fields, knowledge, search, health, ML, Ollama | Yes | Source | Imported/registered in `app/main.py`; public paths documented in OpenAPI |
| `backend/app/core/*.py` | Runtime settings and logging | Yes | Source/configuration | Imported by app and service setup |
| `backend/app/db/*.py` | SQLAlchemy base, engine/session, table registration | Yes | Source | Imported by lifecycle and API dependencies |
| `backend/app/models/*.py` | Ticket, dynamic field, knowledge, embedding, RAG, and prediction persistence models | Yes | Source | Imported by routes/services and `db/init_db.py`; directory must stay importable |
| `backend/app/schemas/*.py` | Pydantic request/response contracts | Yes | Source | Imported by API routes and services |
| `backend/app/services/*.py` | Ticket logic, local AI, ingestion, retrieval, RAG, and index implementation | Yes | Source | Imported by routes; tests import service modules directly |
| `backend/scripts/train_solution_model.py` | Train and persist local JSON solution candidate | Yes for ML setup | Script | Loads the v2 extension; fits only its 117 training rows; default output under ignored `backend/models/` |
| `backend/scripts/evaluate_solution_model.py` | Reproduce held-out solution-model metrics | Yes for evaluation | Script | Loads the solution dataset from `backend/evaluation/` |
| `backend/scripts/evaluate_rag_retrieval.py` | Run retrieval evaluation | Useful | Script | Loads the RAG evaluation dataset and writes requested report output |
| `backend/scripts/evaluate_uploaded_knowledge.py` | Read-only evaluation of the currently uploaded synthetic corpus | Useful | Script | Requires the local API and matching filename/chunk labels; keep generated reports outside the repository |
| `backend/scripts/migrate_rag_snapshots.py` | Explicit additive/idempotent nullable snapshot-column upgrade | Required for older databases | Script | Supply the verified database URL after backup/rehearsal; does not rewrite legacy records |
| `backend/requirements*.txt`, `backend/constraints-windows-py312.txt` | Base/embedding dependencies and tested Windows/Python 3.12 version constraints | Yes | Dependency configuration | CPU torch is installed from its official index; no weights are included |
| `backend/evaluation/solution_training_v1.json` | Immutable original 84 synthetic solution examples | Yes | Sample/evaluation data | Checksummed base required by the v2 extension |
| `backend/evaluation/solution_training_v2.json` | 66 additions and frozen scenario-group holdout metadata | Yes | Sample/evaluation data | Default ML train/evaluation dataset; 150 total, 117 training, 33 evaluation |
| `backend/evaluation/rag_retrieval_v1.json` | Synthetic retrieval evaluation cases | Yes | Sample/evaluation data | Default path in RAG evaluation script/service |
| `backend/evaluation/uploaded_knowledge_relevance_v1.json`, `backend/evaluation/uploaded_knowledge_relevance_v2.json` | Maintained 22-case and expanded 46-case uploaded-corpus labels | Yes for uploaded-corpus evaluation | Synthetic evaluation fixtures | Filename stems and chunk indices must match the demonstration corpus; not production calibration |
| `backend/evaluation/reports/rag_retrieval_v1_report.json` | Reproducible retrieval evaluation output | Useful | Generated evaluation report | Paired with the Markdown report; no runtime import dependency |
| `backend/evaluation/reports/rag_retrieval_v1_report.md` | Human-readable retrieval evaluation | Useful | Evaluation documentation | Paired with JSON report; no runtime import dependency |
| `backend/tests/test_*.py` | Backend unit, API, model, and isolated integration coverage | Yes | Test | Pytest discovers tests under `backend/tests`; imports `app` package |
| `backend/README.md` | Detailed backend APIs, models, ingestion, and configuration | Yes | Documentation | Commands assume backend working directory |
| `frontend/package.json` | Scripts and dependency manifest | Yes | Configuration | npm commands run from `frontend/` |
| `frontend/package-lock.json` | Locked frontend dependency graph | Yes | Configuration | Required by `npm ci` |
| `frontend/vite.config.ts` | Vite plugins, aliases, dev proxy, Vitest configuration | Yes | Configuration/source | Uses `frontend/src`, `DEV_API_PROXY_TARGET`, and test setup path |
| `frontend/tsconfig.json`, `frontend/eslint.config.js`, `frontend/components.json` | TypeScript, lint, and UI tooling configuration | Yes | Configuration | Tooling reads these at frontend root |
| `frontend/index.html`, `frontend/public/favicon.svg` | Browser entry document and static favicon | Yes | Source/assets | Vite build inputs |
| `frontend/src/main.tsx`, `frontend/src/App.tsx` | React bootstrap and routing | Yes | Source | Vite entry; route components are lazy-loaded |
| `frontend/src/app/*.tsx`, `frontend/src/hooks/*.ts`, `frontend/src/lib/*.ts` | Theme provider, shared hooks, and utilities | Yes | Source | Imported by app/features via `@/` alias |
| `frontend/src/components/layout/*`, `frontend/src/components/ui/*` | Shared layout and reusable controls | Yes | Source | Imported by feature pages |
| `frontend/src/features/dashboard/*` | Dashboard and system health UI | Yes | Source/tests | Routed from `App.tsx`; query hooks call service clients |
| `frontend/src/features/tickets/*` | Ticket list/create/detail, ML, RAG evidence, and approval UI | Yes | Source/tests | Routed from `App.tsx`; uses ticket/RAG services and API types |
| `frontend/src/features/knowledge/*` | Document, embedding, index, and semantic-search UI | Yes | Source/tests | Routed from `App.tsx`; uses knowledge service clients |
| `frontend/src/features/fields/*`, `frontend/src/features/settings/*` | Dynamic-field and system/settings UI | Yes | Source/tests | Routed from `App.tsx` |
| `frontend/src/services/*.ts` | Typed HTTP clients | Yes | Source | Imported by feature pages and hooks |
| `frontend/src/types/api.ts` | Frontend API DTO contracts | Yes | Source | Imported across service and feature layers |
| `frontend/src/test/setup.ts` and `frontend/src/**/*.test.ts(x)` | Vitest setup and frontend tests | Yes | Test | Vitest configuration points to setup; tests import feature components |
| `frontend/README.md`, `frontend/BACKEND_DEPENDENCIES.md` | Frontend setup and backend contract notes | Useful | Documentation | References frontend npm commands and API behavior |
| `sample_knowledge/*.md` | Ten synthetic ingestion/demo documents | Yes for demonstration | Sample data | Uploaded through UI/API; not auto-loaded by backend |
| `sample_knowledge/evaluated_baseline/*.md` | Five maintained synthetic baseline guides matching the uploaded-corpus evaluation labels | Yes for v2 reproduction | Sample data | Combine with the five non-numbered expanded root guides; preserve, but do not mix in, numbered legacy samples |
| `docs/architecture/*.md` | System, backend, frontend, ML, and RAG explanations | Yes | Documentation | Linked from root README |
| `docs/api/api-documentation.md` | API overview and local OpenAPI link | Useful | Documentation | Endpoint paths reflect `API_PREFIX=/api` |
| `docs/setup/*.md` | Windows, local AI, and troubleshooting instructions | Yes | Documentation | Commands use current backend/frontend directory layout |
| `docs/assessment/*.md` | Requirements map, demo guide, this inventory | Yes | Documentation | Linked from root README/audit where applicable |
| `backend/.gitignore`, `frontend/.gitignore` | Component-specific ignore rules | Useful | Configuration | Supplement root ignore rules |
| Root `LICENSE` | No file present; no license selected | No, decision required | Missing documentation/legal file | Do not invent a license; choose one before public release |

## Generated or Local-Only Paths

The following exist or may be created locally and are intentionally not proposed for commit: `backend/.venv/`, `frontend/node_modules/`, `frontend/dist/`, Python caches, pytest caches, `backend/data/` (including SQLite databases, uploads, and FAISS generations), and `backend/models/` (downloaded MiniLM weights and generated solution-model artifacts). Local `.env` files are ignored.

Database sidecars/backups, logs and standalone temporary files are also ignored.
Generated uploaded-corpus reports can contain runtime paths and uploaded filename
stems; keep them outside the repository. Do not publish actual verification
ticket records or operational exports. Maintained synthetic test definitions,
training/evaluation datasets and sample articles are distinct from runtime
records. Preserve `.env.example` templates and the frontend dependency lockfile.

## Organization Decision

Backend code remains under `backend/app` because Python imports, Uvicorn entry points, scripts, and tests depend on that package location. Frontend code remains under `frontend/src` because Vite aliases, entry points, route imports, and test configuration depend on it. The existing evaluation data remains beside the scripts' configured default paths. No empty ML or root `scripts/` scaffolding was introduced.
