# Assessment Audit

This document records verified implementation and known limitations. It is not a production-readiness certification.

## Submission Status

Delivery is a source-only NTT DATA email ZIP, not a hosted deployment.
Current acceptance scope, screenshots, model-selection safeguards and limitations
are recorded in [final verification](docs/assessment/final-verification.md).
The final delivery report records the verified published commit and archive hashes.

The following is historical Phase 12 evidence, not the current release count.
After approval, source commit
`4c3336c4ca73396a84f744ff0280931182712c6e` was pushed to the existing `main`
branch and the 215-file ZIP was created and fresh-extraction verified on
7 December 2026. That archive is the historical Phase 12 submission snapshot;
it does not contain subsequent project changes. Phase 19 creates a new archive
from the final committed source, with no genuine runtime data.

The results below are historical acceptance/release evidence. Phase 12 reran
automated checks in a fresh source-only directory. Full viewport and
process-restart evidence comes from completed Phase 10 checks, not a new
Phase 14 browser or live-generation run.

- Backend regression with all real-integration opt-ins: 389 passed, zero skipped, 24 deprecation warnings.
- Frontend regression: 172 passed, including three environment/proxy regression tests.
- TypeScript typecheck: passed.
- ESLint: passed.
- Production build: passed with two upstream Zod/Rollup annotation warnings.
- Real local MiniLM/FAISS/Ollama integration: included in the full backend run.
- Fresh application verification installed new constrained Python/npm dependencies,
  initialized empty SQLite, trained the synthetic solution model, downloaded pinned
  MiniLM files, processed ten shipped articles and built 15 real 384D FAISS vectors.
- The copied frontend environment file and real proxy worked without a shell proxy
  override. Fresh ticket creation, ML prediction, safe default RAG abstention,
  explicit edited-response submission, resolution and persisted RAG history passed.
- The 46-case retrieval evaluation remains provisional; the live threshold is unset.
- Existing Python/Node/native tools and the shared Ollama installation/model were
  reused. This is not a clean Windows installation or a repeated Ollama model pull.
- npm installation warned about deprecated `whatwg-encoding` and the locked ESLint
  version. The anonymous public-model download emitted a non-fatal unauthenticated
  Hub warning; it did not require a cloud AI account or key.
- Ticket list: 1440 x 900, 768 x 1024 and 390 x 844 verified in both themes without document-level horizontal overflow; all columns/actions remain accessible.
- Original RAG results and explicit human approval were verified across page reload and application restart using isolated synthetic data. The genuine local schema upgrade was separately backed up and verified without changing existing ticket contents.

## Requirement Matrix

| Requirement | Implementation and endpoints | Verification | Known limitation |
|---|---|---|---|
| Ticket create, list, detail, update, status, delete | `backend/app/api/routes/tickets.py`; `frontend/src/features/tickets/TicketsPage.tsx`; `TicketDetailPage.tsx` | Backend and frontend CRUD suites | No authentication or tenant isolation |
| Fields: customer, subject, description, category, priority, solution, response, status, dates | Ticket model/schema and ticket forms | Ticket, detail, approval, and frontend tests | Direct database edits are outside API review-token protection |
| Trained one-line solution | `backend/app/services/solution_model.py`; `POST /api/tickets/{id}/predict-solution` | Retained all-84 v1 active; 150-example corpus candidate evaluated on a frozen 33-row scenario holdout | Candidate not promoted; comparable accuracy/F1 declined; both models have a documented gardening false positive |
| Save prediction and provenance | `solution_prediction_runs`; nullable `tickets.solution_provenance`; selection/read projections | Prediction, switching, stale-review and migration tests; separately approved Phase 16 migration verified | Historical ML metadata survive; new rule origin persists. Legacy snapshots stay unknown |
| Local knowledge search | `POST /api/knowledge/search/text`; Knowledge search UI | Search API and frontend tests | Relevance threshold is not production-calibrated |
| Retrieve embedded chunks | MiniLM provider, document embeddings, FAISS, `POST /api/knowledge/search` | Isolated real MiniLM/FAISS tests | FAISS status validates structure/compatibility, not freshness or correctness |
| Local RAG generation | `POST /api/tickets/{id}/generate-rag-response`; RAG orchestrator/prompt/context | RAG API, prompt, orchestrator, and real Ollama tests | Model may hallucinate; citation structural validation does not prove factual entailment |
| Draft review/edit/approval | Ticket AI workspace; final-response editor/dialog | Frontend, transaction, review-token, conflict/retry and live integration tests | Unsent editor text is preserved during in-page conflicts, not autosaved across reloads |
| RAG history restoration | `GET /api/tickets/{id}/rag-response`; nullable JSON result snapshot plus source rows | Snapshot/legacy/migration tests and real reload/restart verification | Old missing metadata is not reconstructed; existing databases require explicit migration |
| Evidence abstention | Explicit reasons and separate raw candidates/accepted evidence | Empty, unassessed, rejected, partial and runtime failure tests | Synthetic evaluations do not establish a production threshold; default remains unset |
| Save final response | `POST /api/tickets/{id}/final-response` | Idempotency, replacement, stale-review, and live reload tests | No external customer-message delivery |
| Dynamic fields | `DynamicField` and `TicketFieldValue`; `GET/PATCH /api/fields`; ticket field endpoints | Dynamic-field backend/frontend suites | Cross-process field-definition concurrency is not certified |
| Local-only ML/embeddings/retrieval/LLM | Local JSON model, MiniLM, FAISS, Ollama | Local integration and health tests | Requires separately installed local model files/process |
| Missing data and model failures | RAG fallback, ML 503/abstention, Ollama health/error handling | Backend failure tests | Real-world service degradation has not been load-tested |
| README/setup/datasets | Root and backend/frontend READMEs; synthetic datasets and sample KB directory | Release source/ignore review and documented local prerequisites | Snapshot migration is specific and additive, not a general migration framework |

## ML Assessment

The solution model is genuinely trained locally on [solution_training_v1.json](backend/evaluation/solution_training_v1.json). It uses TF-IDF word/character vectors and cosine nearest-neighbor retrieval.

Historical row-split result, not comparable to the later scenario-grouped evaluation:

- Training examples: 67
- Held-out examples: 17
- Top-1/top-3 accuracy: 1.0
- MRR@3: 1.0
- Coverage: 1.0
- Abstention rate: 0.0
- Unrelated examples accepted: 0 of 6

These figures come from similar synthetic examples and do not establish real-world accuracy or calibrated confidence.

Phase 18 preserves the original 84 examples and adds 66 in a checksummed extension.
The comparable baseline fits 51 original rows and the candidate fits 117, with the
same 33 original scenario-holdout rows. Accuracy is 81.82% versus 78.79%; macro F1
is 0.7968 versus 0.7837. Both reject the six frozen unrelated examples but falsely
accept an additional gardening paraphrase. v1 remains active; v2 is unpromoted.
See the [complete ML methodology](docs/architecture/ml-pipeline.md) and
[portable paired metrics](backend/evaluation/reports/solution_model_v2_paired_report.json).

## RAG Assessment

The RAG pipeline retrieves normalized 384-dimensional MiniLM embeddings from local FAISS and distinguishes raw candidates from accepted evidence. Only sufficiently assessed evidence can enter a local Ollama prompt alongside bounded ticket context and explicitly selected, operator-allowed dynamic fields. A saved ML suggestion is unverified and is not citable evidence. Unset, rejected, partial or unusable evidence uses a static investigation response without requesting Ollama generation; the backend reports the actual reason.

Citation validation checks that structured cited IDs map to included source snapshots; unknown/excluded IDs and missing required citations are rejected. The server does not attach citations to satisfy a test. It does not prove semantic entailment or guarantee hallucination prevention.

The original per-run draft, assessment reasons, accepted excerpts and exact citation/source mapping persist atomically in a nullable JSON snapshot and are restored through the history API. Later failures do not hide the last saved draft. Legacy runs without snapshots expose only available metadata. Human edits/final responses remain separate and require explicit approval.

The expanded uploaded-knowledge evaluation contains 46 synthetic cases, including 30 answerable and 16 no-evidence questions, over ten documents/fifteen chunks. A measured boundary is used only in isolated generation tests; it is overfit, rejects valid evidence and is not enabled in the live configuration.

### Current behavior versus proposed work

- **Default safe mode, implemented:** an unset threshold does not promote raw
  candidates to evidence and does not request Ollama generation. Ollama health
  and model-list checks are separate from generation.
- **Current live configuration:** Phase 14 read-only inspection confirmed the
  threshold remains unset; no generation was requested to make this observation.
- **Historical integration evidence:** real positive/cited generation passed in
  isolated fixtures with a test-only measured boundary. Those results are not a
  current live generation result or production calibration.
- **Explicit isolated demonstration mode, implemented:** default disabled;
  pinned synthetic corpus and 0.622269 cutoff, independently gated multipart
  evidence, validated model-provided citations and real local inference tests.
  Unsupported components receive application-owned abstention; no automatic approval.
- **Automatic post-create ML:** implemented in the UI after the create response;
  prediction failures do not undo creation. Manual prediction remains available,
  and reload reads saved results without reissuing inference.
- **Durable rule provenance:** [implemented in Phase 16](docs/architecture/ticket-prediction-workflow-proposal.md);
  the nullable JSON migration was separately approved and verified in Phase 16.
  Older evaluator databases still require a backup/rehearsal; fresh schemas need
  no migration. Draft input and approval
  context are distinct; neither is proof a human copied a suggestion.

## Security And Reliability

- Authentication, authorization, tenant isolation, and external delivery are absent.
- Upload validation rejects unsupported types, empty/invalid text/PDF content, duplicate hashes, oversized files, and unsafe storage paths.
- Dynamic-field and ticket retrieval redaction are heuristic.
- Prompt instructions treat ticket/document text as untrusted data, but prompt injection and model hallucination remain risks.
- Unexpected API failures return generic 500 responses.
- SQLite foreign keys are enabled.
- FAISS locking is process-local.
- Startup creates fresh tables and rejects missing RAG-snapshot or suggestion-provenance columns. Explicit additive/idempotent migrations require verified SQLite backups and rehearsal; they do not backfill invented history. Other incompatible schemas still require separate migration review.
- Runtime databases/backups, uploads, indexes, model artifacts, environments, dependencies, logs and generated uploaded-corpus reports are not publication assets. Keep custom runtime/output paths outside the repository or explicitly ignored.
- CORS allows configured loopback browser origins; it is not an authentication boundary. Keep the unauthenticated API bound to loopback.
- No production security, privacy, availability, or load certification is claimed.

## Remaining Items

- Add authentication and authorization before multi-user deployment.
- Add cross-process FAISS locking and multi-worker tests.
- Expose and validate a complete upload-limit configuration endpoint if needed.
- Evaluate retrieval and generation using representative real approval data.
- Introduce versioned migration tooling before unrelated or more complex schema upgrades.
- The Phase 12 source review/publication is complete. Any subsequent release
  requires a fresh diff review and explicit authorization before staging,
  committing, pushing or replacing the submission archive.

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

For all real-integration opt-ins, corpus/model prerequisites and temporary report
paths, follow the [complete verification commands](README.md#test-commands).
Real-corpus fixtures use temporary database/index copies. Do not mutate source
tickets or publish runtime data, reports or local backup files.