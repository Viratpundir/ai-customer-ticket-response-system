# AI Customer Ticket Response System

A local support-workspace assessment implementation for ticket management, trained one-line solution prediction, local knowledge retrieval, and human-reviewed response drafts. It does not send customer responses automatically and is not production-secure.

## Problem Statement

Support staff need a consistent place to record customer issues, find relevant local guidance, prepare a response draft, and retain an explicit human-approved resolution. This assessment system demonstrates that workflow using synthetic data and local AI components.

## Main Features

- Ticket creation, search, filters, sorting, detail reads, updates, status changes, and deletion.
- Configurable typed ticket fields stored separately from ticket columns.
- Trained local one-line solution prediction with provenance and abstention.
- Local document upload, extraction, chunking, embeddings, FAISS indexing, and semantic search.
- Ollama-backed grounded response drafts with source-evidence review.
- Explicit human editing and approval before a final response is saved.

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
    API --> OLLAMA[Local Ollama]
    OLLAMA --> API
    API --> UI
```

The backend stores tickets, dynamic field definitions and values, document metadata/chunks, embedding runs, FAISS generation metadata, RAG source snapshots, solution provenance, and approved final responses. The frontend provides ticket operations, knowledge management/search, dynamic-field administration, and local service status.

## Screenshots

Screenshots are not currently committed. A demonstration can capture the dashboard, ticket list/detail, AI evidence viewer, knowledge library/search, dynamic fields, and system-status views against isolated synthetic data.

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
- [RAG pipeline](docs/architecture/rag-pipeline.md)
- [API documentation](docs/api/api-documentation.md)
- [Windows setup](docs/setup/windows-setup.md)
- [Local AI setup](docs/setup/local-ai-setup.md)
- [Troubleshooting](docs/setup/troubleshooting.md)
- [Assessment requirements mapping](docs/assessment/requirements-mapping.md)
- [Demonstration guide](docs/assessment/demonstration-guide.md)
- [Repository inventory](docs/assessment/repository-inventory.md)

## Requirements

- Windows PowerShell
- Tested Python: 3.12
- Node.js and npm
- Local Ollama
- Local CPU MiniLM model files
- Sufficient disk and memory for Python, PyTorch, embeddings, and Ollama

Python 3.11 may work, but 3.12 is the tested and recommended version. Ollama and MiniLM inference remain local; the application does not use a cloud AI provider.

## Backend Setup

Run from the repository root:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-embeddings.txt
Copy-Item .env.example .env
```

Do not copy or use an existing production `.env`, database, knowledge directory, FAISS directory, or model artifact. Use a unique isolated SQLite database and storage paths for assessment and testing.

### Database setup

By default, when started from `backend/`, the app creates `backend/data/tickets.db` and its tables with SQLAlchemy `create_all`. This creates missing tables but does not migrate incompatible existing tables. For a clean assessment run, set `DATABASE_URL`, `KNOWLEDGE_STORAGE_DIR`, and `FAISS_INDEX_DIR` to fresh temporary locations before starting the backend. Back up existing data and plan migrations before upgrading an existing deployment.

### Train the solution model

The included dataset is synthetic:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_solution_model
.\.venv\Scripts\python.exe -m scripts.train_solution_model
```

Training creates `models/solution_predictor/v1.json` and refuses to overwrite an existing artifact. The model is a TF-IDF word/character nearest-neighbor predictor, not a rule template. It must not be described as production-calibrated. Reuse the same scikit-learn version for subsequent loads.

### Prepare the local embedding model

The application is configured for `sentence-transformers/all-MiniLM-L6-v2` in CPU mode.

```dotenv
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_MODEL_REVISION=local
EMBEDDING_MODEL_PATH=./models/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
EMBEDDING_EXPECTED_DIMENSION=384
```

Download or copy the model into `backend/models/all-MiniLM-L6-v2/` using the same local-files-only workflow described in [backend/README.md](backend/README.md). Set `HF_HUB_OFFLINE=1` for offline runs. The application does not download model weights during ordinary startup.

### Prepare Ollama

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

```powershell
cd ..\frontend
npm ci
Copy-Item .env.example .env
npm run dev
```

Default frontend URL: `http://127.0.0.1:5173`. The Vite proxy target is configured by `DEV_API_PROXY_TARGET` when `VITE_API_BASE_URL=/api`.

## Sample Knowledge Base

Synthetic Markdown documents are included in [sample_knowledge](sample_knowledge):

- Password recovery and account access
- VPN troubleshooting
- Billing and payment troubleshooting
- Refund policy
- Account support escalation

These documents use fictional guidance and no real customer data.

Demonstration workflow:

1. Start the backend and frontend against isolated storage.
2. Open Knowledge base.
3. Upload each sample `.md` file.
4. Process each document.
5. Generate embeddings for each document.
6. Synchronize the FAISS index.
7. Use Knowledge search or create a synthetic ticket and generate a RAG draft.

Do not synchronize, rebuild, or delete indexes in a production dataset.

## Assessment Workflow

1. Create a synthetic ticket.
2. Optionally run the separately labeled local ML prediction.
3. Search and retrieve local document chunks.
4. Generate a grounded Ollama draft.
5. Review citations and evidence.
6. Edit the draft as a human reviewer.
7. Explicitly confirm and save the final response.

The rule-based ticket actions remain distinct from the trained solution predictor. ML similarity and FAISS similarity are not probabilities or factual-correctness guarantees.

## Assessment Compliance

The repository includes ticket workflows, a locally trained synthetic-data solution model, local knowledge processing and retrieval, local Ollama generation, typed dynamic fields, explicit human approval, test suites, evaluation data, sample knowledge documents, and installation documentation. The model uses 84 synthetic labeled examples; reported held-out results are not evidence of real-world generalization. See [ASSESSMENT_AUDIT.md](ASSESSMENT_AUDIT.md) and [requirements mapping](docs/assessment/requirements-mapping.md).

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

## Verified Release Results

- Backend: 357 passed, 4 skipped
- Frontend: 152 passed
- TypeScript typecheck: passed
- ESLint: passed
- Production build: passed
- Real local MiniLM/FAISS/Ollama integration: 2 passed
- Desktop, tablet, and mobile layout routes: manually checked
- Clean temporary installation: passed

## Configuration

Copy [backend/.env.example](backend/.env.example) and [frontend/.env.example](frontend/.env.example). The environment template documents database/storage paths, embedding, solution-model, FAISS, RAG, and Ollama settings. A RAG similarity threshold is intentionally unset until measured on representative real-world data.

## Known Limitations

- Authentication and authorization are absent.
- FAISS locking is process-local, not cross-process.
- RAG citation IDs are available in generated responses but are not reloadable through a history API.
- Privacy filtering is heuristic, not a production privacy boundary.
- The solution model is trained on 84 synthetic examples.
- The test RAG threshold is not production-certified.
- Existing databases require backup and migration review; startup uses `create_all` and does not perform destructive migrations.
- No real-customer data was used.

See [ASSESSMENT_AUDIT.md](ASSESSMENT_AUDIT.md) for the release matrix and [backend/README.md](backend/README.md) for API-level documentation.
