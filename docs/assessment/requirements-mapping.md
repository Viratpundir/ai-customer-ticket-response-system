# Requirements Mapping

| Assessment area | Implementation | Verification |
|---|---|---|
| Ticket CRUD and fields | Ticket and dynamic-field models/routes/services; React ticket pages | Backend and frontend test suites |
| One-line ML solution | Trained TF-IDF/nearest-neighbor JSON model | Synthetic split, API, and live smoke tests |
| Local knowledge retrieval | MiniLM, SQLite chunk pointers, FAISS, text-search route | Unit/integration and real local tests |
| RAG response draft | Ticket RAG orchestrator, local Ollama, source snapshots | RAG API and real Ollama tests |
| Human review | Editable draft, review token, conditional final response | Frontend and backend approval tests |
| Stale review and duplicate protection | Full-ticket read-back, invalidated previews, preserved in-page edits and renewed confirmation | Concurrent-update, retry and idempotency tests |
| RAG persistence and migration | Original JSON result/source snapshots; history GET; explicit nullable-column upgrade | Legacy/additive/idempotent migration tests and page reload/process restart |
| Conservative evidence gate | Separate raw candidates and accepted evidence; explicit abstention reasons | Unset/rejected/partial/empty evidence and no-LLM-call tests |
| Dynamic fields | Text, textarea, dropdown, number, date, checkbox definitions and values | Dynamic-field backend/frontend tests |
| Local-only AI | Local ML, embeddings, FAISS, and Ollama | Health and opt-in integration tests |
| Missing-model handling | 503/abstention/fallback behavior | Backend tests |
| Documentation and samples | README, audit, synthetic datasets, sample knowledge | Clean install and repository review |

This mapping does not claim real-world accuracy, production privacy, authentication, or production security.

MiniLM embeddings are normalized 384-dimensional float32 vectors searched with
FAISS inner-product cosine similarity. Local Ollama is called only when evidence
is assessed and sufficient; citation identifiers must map to included sources.
Structural citation checks do not establish semantic entailment. The live
threshold remains unset because synthetic evaluation is not production
calibration. Human approval is always explicit; legacy missing snapshots cannot
be reconstructed safely.

See the [assessment audit](../../ASSESSMENT_AUDIT.md) and
[local setup/migration instructions](../../README.md#backend-setup).
