# Assessment Audit

This document records verified implementation and known limitations. It is not a production-readiness certification.

## Submission Status

- Backend regression: 357 passed, 4 skipped, 23 deprecation warnings.
- Frontend regression: 152 passed.
- TypeScript typecheck: passed.
- ESLint: passed.
- Production build: passed with two upstream Zod/Rollup annotation warnings.
- Real local MiniLM/FAISS/Ollama integration: 2 passed.
- Clean temporary installation: passed.
- Desktop, tablet, and mobile routes: manually checked without document-level horizontal overflow.

## Requirement Matrix

| Requirement | Implementation and endpoints | Verification | Known limitation |
|---|---|---|---|
| Ticket create, list, detail, update, status, delete | `backend/app/api/routes/tickets.py`; `frontend/src/features/tickets/TicketsPage.tsx`; `TicketDetailPage.tsx` | Backend and frontend CRUD suites | No authentication or tenant isolation |
| Fields: customer, subject, description, category, priority, solution, response, status, dates | Ticket model/schema and ticket forms | Ticket, detail, approval, and frontend tests | Direct database edits are outside API review-token protection |
| Trained one-line solution | `backend/app/services/solution_model.py`; `POST /api/tickets/{id}/predict-solution` | 84 synthetic examples; 67/17 held-out split | Synthetic-only; 1.0 split metrics do not establish real-world generalization |
| Save prediction and provenance | `solution_prediction_runs`; prediction health/read endpoints | Prediction API and stale-model tests | Rule-based suggestion is separate and can supersede ML provenance |
| Local knowledge search | `POST /api/knowledge/search/text`; Knowledge search UI | Search API and frontend tests | Relevance threshold is not production-calibrated |
| Retrieve embedded chunks | MiniLM provider, document embeddings, FAISS, `POST /api/knowledge/search` | Isolated real MiniLM/FAISS tests | FAISS status validates structure/compatibility, not freshness or correctness |
| Local RAG generation | `POST /api/tickets/{id}/generate-rag-response`; RAG orchestrator/prompt/context | RAG API, prompt, orchestrator, and real Ollama tests | Model may hallucinate; citation structural validation does not prove factual entailment |
| Draft review/edit/approval | Ticket AI workspace; final-response editor/dialog | Frontend, transaction, review-token, and live integration tests | Citation history cannot reload after a page refresh |
| Save final response | `POST /api/tickets/{id}/final-response` | Idempotency, replacement, stale-review, and live reload tests | No external customer-message delivery |
| Dynamic fields | `DynamicField` and `TicketFieldValue`; `GET/PATCH /api/fields`; ticket field endpoints | Dynamic-field backend/frontend suites | Cross-process field-definition concurrency is not certified |
| Local-only ML/embeddings/retrieval/LLM | Local JSON model, MiniLM, FAISS, Ollama | Local integration and health tests | Requires separately installed local model files/process |
| Missing data and model failures | RAG fallback, ML 503/abstention, Ollama health/error handling | Backend failure tests | Real-world service degradation has not been load-tested |
| README/setup/datasets | Root and backend/frontend READMEs; synthetic datasets and sample KB directory | Clean temporary installation | No migration framework; local Git initialized without commit or remote |

## ML Assessment

The solution model is genuinely trained locally on [solution_training_v1.json](backend/evaluation/solution_training_v1.json). It uses TF-IDF word/character vectors and cosine nearest-neighbor retrieval.

Reported synthetic held-out result:

- Training examples: 67
- Held-out examples: 17
- Top-1/top-3 accuracy: 1.0
- MRR@3: 1.0
- Coverage: 1.0
- Abstention rate: 0.0
- Unrelated examples accepted: 0 of 6

These figures come from similar synthetic examples and do not establish real-world accuracy or calibrated confidence.

## RAG Assessment

The RAG pipeline retrieves local FAISS chunks and supplies the ticket, saved solution, and approved dynamic fields to local Ollama. Company-specific claims require citations to included source snapshots. Insufficient evidence uses a static investigation response.

Citation validation checks that cited IDs map to included source snapshots. It does not prove semantic entailment. Source snapshots persist, but exact citation identifiers are not reloadable through a RAG-history API yet.

## Security And Reliability

- Authentication, authorization, tenant isolation, and external delivery are absent.
- Upload validation rejects unsupported types, empty/invalid text/PDF content, duplicate hashes, oversized files, and unsafe storage paths.
- Dynamic-field and ticket retrieval redaction are heuristic.
- Prompt instructions treat ticket/document text as untrusted data, but prompt injection and model hallucination remain risks.
- Unexpected API failures return generic 500 responses.
- SQLite foreign keys are enabled.
- FAISS locking is process-local.
- Startup uses `create_all`; incompatible existing tables require backup and migration review.
- No production security, privacy, availability, or load certification is claimed.

## Remaining Items

- Add authentication and authorization before multi-user deployment.
- Add cross-process FAISS locking and multi-worker tests.
- Persist exact citation identifiers and source mappings in an additive RAG history migration.
- Expose and validate a complete upload-limit configuration endpoint if needed.
- Evaluate retrieval and generation using representative real approval data.
- Add migration tooling before changing existing database schemas.
- Review the proposed initial Git file set before staging; add a remote only with approval.

## Test Commands

```powershell
cd backend
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider

cd ..\frontend
npm run test
npm run typecheck
npm run lint
npm run build
```

Use temporary database and storage paths for all validation. Never use production data or indexes.