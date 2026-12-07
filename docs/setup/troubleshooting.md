# Troubleshooting

## Backend does not start

- Confirm Python 3.12 is selected for the backend virtual environment.
- Confirm `backend/.env` uses an isolated database/storage path.
- Run `pip install -r requirements.txt` before optional embedding dependencies.
- Confirm no existing incompatible SQLite table is reused without backup and migration review.

## Embeddings are unavailable

- Confirm `EMBEDDING_MODEL_PATH` points to the local MiniLM directory.
- Confirm `sentence-transformers` dependencies are installed.
- Confirm files exist and `HF_HUB_OFFLINE=1` is set for offline use.
- `/api/embeddings/health` reports observable files/dependencies only; it does not load weights.

## Ollama is unavailable

- Confirm Ollama is running at a loopback address.
- Confirm the configured model is installed.
- Check `/api/llm/health` and `ollama list`.

## FAISS is unavailable

- Confirm embeddings exist and point to the current model/configuration.
- Synchronize or rebuild only in isolated storage.
- Check `/api/knowledge/index/status`.
- Status validates structure/compatibility, not retrieval quality or freshness against every future content change.

## Port conflict

Change only the local backend/frontend ports and matching Vite proxy target. Do not change API routes or production configuration during assessment demonstrations.
