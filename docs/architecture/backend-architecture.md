# Backend Architecture

## Package layout

- `app/api/routes/`: FastAPI routes and HTTP status handling.
- `app/core/`: application settings and logging.
- `app/db/`: SQLAlchemy engine, session, and table initialization.
- `app/models/`: SQLAlchemy persistence models.
- `app/schemas/`: Pydantic request/response models.
- `app/services/`: business logic and local AI integrations.

## Startup

`app/main.py` creates the FastAPI application, initializes the SQLAlchemy engine during lifespan startup, creates tables with `Base.metadata.create_all`, and initializes local embedding/Ollama clients. Embedding weights are loaded lazily on first embedding use.

## Main domains

- Tickets and final-response approval
- Dynamic field definitions and values
- Knowledge documents and chunks
- Embedding versions and runs
- FAISS index generations
- Local solution prediction
- Ticket RAG orchestration
- Ollama health and text generation

## Database rules

SQLite foreign keys are enabled by the database engine. Additive tables are created automatically, but incompatible existing tables are not migrated. Existing databases require backup and migration review.
