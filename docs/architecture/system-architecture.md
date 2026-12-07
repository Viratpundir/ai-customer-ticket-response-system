# System Architecture

## Components

```mermaid
flowchart LR
    Browser[React frontend] -->|HTTP /api| API[FastAPI]
    API --> SQLite[(SQLite)]
    API --> ML[TF-IDF solution predictor]
    API --> Embeddings[Local MiniLM]
    Embeddings --> FAISS[FAISS index]
    FAISS --> Retrieval[Chunk retrieval]
    Retrieval --> API
    API --> Ollama[Local Ollama]
    Ollama --> API
```

The frontend uses React 19, React Router, and TanStack Query. FastAPI owns ticket CRUD, dynamic fields, knowledge processing, embeddings, retrieval, RAG orchestration, and human approval. SQLite persists application records. ML and embeddings run locally; Ollama runs as a separate local process.

## Ticket workflow

A ticket is created with customer details, subject, description, category, priority, and optional dynamic values. The ticket-detail workflow can classify or predict priority using the existing rule baseline, predict a local ML solution, generate a RAG draft, and submit a final human-approved response.

## RAG workflow

A document is uploaded, extracted, chunked, embedded locally, and synchronized into a generation-specific FAISS index. A ticket query retrieves eligible chunks. The orchestrator constructs bounded context, requests JSON from Ollama, validates source IDs, and persists the draft and source snapshots. A reviewer edits and approves the final response.

## Persistence boundaries

- SQLAlchemy models persist tickets, fields, documents, chunks, embeddings, FAISS metadata, RAG runs, and solution provenance.
- Local files persist uploaded documents, model weights, and FAISS generations.
- No message is sent to a customer automatically.

## Known architecture limitations

- The FAISS process lock is local to one Python process.
- There is no authentication or authorization layer.
- Startup uses additive `create_all`; it does not migrate incompatible existing tables.
- Citation history is persisted as source snapshots but exact LLM citation identifiers are not exposed through a reloadable RAG-history API.
