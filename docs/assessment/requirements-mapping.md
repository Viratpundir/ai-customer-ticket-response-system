# Requirements Mapping

| Assessment area | Implementation | Verification |
|---|---|---|
| Ticket CRUD and fields | Ticket and dynamic-field models/routes/services; React ticket pages | Backend and frontend test suites |
| One-line ML solution | Trained TF-IDF/nearest-neighbor JSON model | Synthetic split, API, and live smoke tests |
| Local knowledge retrieval | MiniLM, SQLite chunk pointers, FAISS, text-search route | Unit/integration and real local tests |
| RAG response draft | Ticket RAG orchestrator, local Ollama, source snapshots | RAG API and real Ollama tests |
| Human review | Editable draft, review token, conditional final response | Frontend and backend approval tests |
| Dynamic fields | Text, textarea, dropdown, number, date, checkbox definitions and values | Dynamic-field backend/frontend tests |
| Local-only AI | Local ML, embeddings, FAISS, and Ollama | Health and opt-in integration tests |
| Missing-model handling | 503/abstention/fallback behavior | Backend tests |
| Documentation and samples | README, audit, synthetic datasets, sample knowledge | Clean install and repository review |

This mapping does not claim real-world accuracy, production privacy, authentication, or production security.
