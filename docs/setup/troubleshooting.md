# Troubleshooting

For the assessment ZIP, start with the [ordered fresh-directory guide](assessment-zip-setup.md).

## Frontend receives HTML or cannot reach the API

- Copy `frontend\.env.example` to `frontend\.env` and restart Vite.
- Keep `VITE_API_BASE_URL=/api` and the loopback `DEV_API_PROXY_TARGET`.
  Vite explicitly loads this value from its environment file; shell overrides
  take precedence.
- Verify `/api/health` directly on port 8000 and through port 5173. Both must
  return JSON. `/health` without the backend prefix is not registered.
- If using other ports, change the proxy target to match. Absolute cross-origin
  API URLs also require an allowed loopback frontend origin.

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

## Corpus evaluation rejects source labels

Use the five maintained `sample_knowledge\evaluated_baseline` articles and the
five non-numbered expanded root articles, with default chunking. Do not substitute
the older numbered samples or upload all fifteen. Do not rewrite labels or
reuse another index generation's evaluation report to make a test pass.

## Investigation draft instead of an Ollama answer

The live threshold is intentionally unset. Unassessed evidence must produce a
safe investigation draft without an LLM call. This is not an Ollama outage.
Use the isolated real-integration tests for cited generation; do not invent a
production threshold. Missing or unknown citations remain errors.

## Dependency or native DLL failure

Use Python 3.12 x64, Node 24 LTS, the backend Windows constraints and `npm ci`.
Run the explicit virtualenv Python rather than an unrelated global interpreter.
Install the Microsoft Visual C++ x64 Redistributable if native DLLs are missing.
CPU PyTorch comes from the official CPU index; MiniLM needs a separate public
model download. Missing internet/offline wheels or weights must be reported,
not described as a completed clean installation.
