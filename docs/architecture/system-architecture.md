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
    API -->|Assessed, sufficient evidence| Ollama[Local Ollama]
    Ollama --> API
```

The frontend uses React 19, React Router, and TanStack Query. FastAPI owns ticket CRUD, dynamic fields, knowledge processing, embeddings, retrieval, RAG orchestration, and human approval. SQLite persists application records. ML and embeddings run locally; Ollama runs as a separate local process.

## Ticket workflow

A ticket is created with customer details, subject, description, category, priority, and optional dynamic values. The ticket-detail workflow can classify or predict priority using the existing rule baseline, predict a local ML solution, generate a RAG draft, and submit a final human-approved response.

## RAG workflow

A document is uploaded, extracted, chunked, embedded locally, and synchronized into a generation-specific FAISS index. A ticket query retrieves eligible chunks. The orchestrator accepts only assessed evidence, constructs bounded context, requests JSON from Ollama when permitted, validates source IDs, and persists the original result and source snapshots. Unset or insufficient evidence produces a saved investigation draft without calling Ollama. A reviewer explicitly edits and approves a separate final response.

## Persistence boundaries

- SQLAlchemy models persist tickets, fields, documents, chunks, embeddings, FAISS metadata, RAG runs, and solution provenance.
- Local files persist uploaded documents, model weights, and FAISS generations.
- No message is sent to a customer automatically.
- The RAG history endpoint restores original drafts, accepted excerpts and exact citation/source mappings independently of human final text.

## Known architecture limitations

- The FAISS process lock is local to one Python process.
- There is no authentication or authorization layer.
- Fresh tables use `create_all`; older RAG tables require the explicit additive snapshot migration after a verified backup. There is no general migration framework.
- Legacy runs without snapshots cannot reconstruct missing original drafts or citation IDs.
- The live retrieval threshold is unset; synthetic evaluation is not production calibration.
