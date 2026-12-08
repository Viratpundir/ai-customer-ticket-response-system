# Final assessment verification

## Phase 19.2 narrow corrective candidate

This uncommitted local correction removes raw attempt replies, expected answers
and allowed-source lists from public generation/history schemas while preserving
complete internal snapshots. Audit recovery failure now has a distinct HTTP 500
`audit_persistence_failed` outcome with `audit_persisted: false` and the original
generation/validation error code separately; earlier review drafts and approved
responses remain intact. Empty/inconsistent supported-component source mappings
fail preflight without calling Ollama.

Structured-output compatibility is limited to the tested local Ollama 0.40.21
installation and llama3.2:3b; no minimum version or unsupported-installation
compatibility is inferred. Validation and the two-attempt bound remain unchanged.
The separate Phase 19.2 external report records verification and candidate ZIP
evidence. Neither earlier ZIP nor the published commit is replaced.

- Focused corrections: **15 passed** (mocked fault injection and source preflight).
- Complete isolated source backend: **509 passed, zero failures/errors/skips**,
  with all live opt-ins enabled.
- Frontend: **192 passed**; TypeScript, ESLint and production build passed.
- Real demo: password, VPN, payment, refund review, unrelated abstention,
  partial support and three independent both-supported multipart tickets passed.

## Phase 19.1 local review candidate

The citation-reliability correction is verified locally but **not committed or
pushed**. The published Phase 19 commit and previous ZIP remain unchanged
pending approval.

- Complete backend: **496 passed, zero failures/errors/skips**, with all real
  Ollama opt-ins enabled.
- Frontend: **190 passed**; TypeScript, ESLint and production build passed.
- Real password, VPN, payment, refund, unrelated and supported-plus-unsupported
  cases passed; the both-supported multipart scenario passed on **three
  independent synthetic tickets**, not a retry-until-green test.
- Component draft decoding requires the accepted verbatim quote and nonempty
  component-scoped source references. Original model replies, rejected attempts
  and bounded correction outcomes persisted in the successful verification runs.
  Independent review subsequently identified public raw-audit exposure and an
  unreported audit-loss path; Phase 19.2 addresses those separately above.
- Citation/quote validation, default mode, both thresholds, active v1 and human
  approval remain unchanged. Invalid output still fails closed.
- The external Phase 19.1 report identifies the exact candidate ZIP, source
  diff, extraction/hash verification and proposed commit for review.

The historical Phase 19 results below are retained for transparency; its
extracted-copy blocker is resolved in this local candidate, not retroactively
erased from the published/archive history.

## Source regression before publication

Phase 19 verifies the combined Phase 14-19 implementation, not the historical
Phase 12 archive. The final delivery report separately identifies the pushed
commit, ZIP path, counts, CRC/hash checks and extracted-copy test results.

| Check | Current source result |
| --- | --- |
| Complete backend suite | **489 passed, zero failures/errors/skips**, 25 existing deprecation warnings |
| Complete frontend suite | **190 passed, zero failures/skips** |
| TypeScript | Passed |
| ESLint | Passed |
| Production build | Passed; two existing upstream annotation warnings |
| ML dataset/provenance/serialization | Passed, including exact legacy-v1 reproduction and refusal to overwrite |
| Real local RAG opt-ins | Enabled and passed, distinct from mocked unit tests |
| Genuine screenshots | Seven current UI captures, using isolated synthetic ticket displays |

## Independent extracted-copy acceptance: not fully complete

The subsequent fresh ZIP runtime reproduced both model artifacts exactly,
ingested all ten guides and created 15 real 384-dimensional embeddings/vectors.
Frontend regression remained **190 passed**, with type checking, lint and build
passing. The final extracted backend run was **488 passed, 1 failed, zero
errors/skips**. The earlier 489-pass source run above is not a guarantee that
stochastic real inference always succeeds.

`test_real_isolated_demo[supported_multipart]` failed with HTTP 502 and
`missing_required_citations`: real Ollama omitted required source references.
The application rejected the invalid output rather than attaching citations,
accepting unsupported text or approving a response. Password, VPN, payment,
refund, unrelated and supported-plus-unsupported multipart cases passed.
This live both-supported multipart reliability issue remains an assessment
acceptance blocker; it has not been hidden, skipped or tuned away.

The initial extracted run also had 13 fixture errors because a historical
retrieval report referred to the old FAISS generation. Regenerating the report
read-only against the fresh index resolved those errors without changing the
generation-identity assertion, retrieval thresholds or application source.
The final external delivery report records both failed runs and the exact ZIP
integrity and byte-identical executable-source verification.

The backend suite covers CRUD, fresh initialization, explicit older-schema
migrations, dynamic fields, ML/rule provenance, stale-review guards, evidence
gating, citation failures, component-scoped multipart answers, immutable
snapshots, original model drafts and human approval.

Real-local tests include password/VPN/payment/refund generation, unrelated and
unset-threshold abstention, partial and both-supported multipart requests, three
independent refund-review consistency runs and end-to-end human approval.
These tests used actual installed MiniLM, FAISS and Ollama, not cloud AI.
Mocked failure/security regressions are not presented as real model inference.

## Actual browser demonstration

The current frontend was exclusively proxied to an isolated backend. Copied
tickets were removed through that copy's API before synthetic screenshots.
UI creation automatically persisted an ML v1 prediction. An explicit rule action
preserved ML history independently. Real Ollama generation produced a password
draft with model-provided citation S1 and accepted password-guide evidence.
The draft remained unapproved until human editing and confirmation returned
HTTP 200 and resolved the synthetic ticket. The original snapshot remained
separate. An unrelated RAG request abstained without generation or citations.

See [screenshot provenance and captures](../../documentation/screenshots/README.md)
and the [two-minute script](two-minute-demo.md). Some screenshots crop the actual
relevant panel; no UI mockups or edited text overlays were used.

## Active ML and reproducible setup

- **Retained all-84 v1 remains active**, model version `1`, dataset
  `synthetic-support-solutions-v1`.
- The separate 150-example corpus candidate fits 117 rows with 33 fixed
  scenario-holdout rows; it is **not promoted**.
- Comparable baseline/candidate accuracy is 81.82%/78.79%; macro F1 is
  0.7968/0.7837. This decline was not tuned away.
- Both models falsely accept a post-hoc gardening paraphrase despite rejecting
  the six frozen unrelated examples. RAG gardening abstention is a separate gate.
- No trained artifacts or local weights are published. Fresh setup uses
  `python -m scripts.train_solution_model --legacy-v1` to reproduce the original
  artifact, then ordinary training optionally creates the unpromoted candidate.
- Legacy reproduction is narrowly guarded to the original dataset/cutoff and
  explicitly makes no independent held-out performance claim.
- `.gitattributes` preserves the exact checksummed synthetic dataset/guide bytes.
  The Git audit found that default line-ending normalization would otherwise
  change those bytes and invalidate ML/corpus pins in a fresh package. Working
  fixture bytes and their existing pins are unchanged; publication preserves them.

Full methodology and the known OOD limitation:
[ML pipeline](../architecture/ml-pipeline.md).
Exact reproducible results:
[paired evaluation JSON](../../backend/evaluation/reports/solution_model_v2_paired_report.json).

## Safe/default and demo modes

Default demo mode remains disabled. Production `RAG_RETRIEVAL_MIN_SIMILARITY`
remains unset; unassessed candidates never silently become accepted evidence.
The explicit isolated synthetic profile keeps cutoff **0.622269**, ten guides,
MiniLM 384 dimensions and `llama3.2:3b`.
Human editing/approval, original drafts, source snapshots and citation validation
remain separate. Unsupported multipart components receive explicit application
abstention; support for one component cannot authorize another.

## Evaluator prerequisites and scope

The documented host is Windows x64, Python **3.12** (tested 3.12.10),
Node **24 LTS** (tested 24.16.0), npm 11.13.0 and local Ollama with
`llama3.2:3b`. Install the constrained Python dependencies, CPU PyTorch,
Sentence Transformers/FAISS dependencies and pinned public MiniLM files;
frontend dependencies use `npm ci`.

Follow [fresh source-only setup](../setup/assessment-zip-setup.md). Start FastAPI
from `backend` on port 8000 and Vite from `frontend` on port 5173; the copied
frontend template proxies `/api` to the backend. Open `/docs` for API operations.
Do not copy genuine databases, backups, environments, model directories or indexes.

A fresh source extraction is verified independently in delivery. Existing
Python/Node installations, local Python dependencies and the shared Ollama/model
installation may be reused and are disclosed in the delivery report. This is
**not** certification of a fresh Windows installation or a new Ollama/model pull.

## Remaining limitations

Not production-ready: no authentication, authorization or tenant isolation;
heuristic redaction; process-local FAISS locking; synthetic, developer-visible
evaluation; uncalibrated ML/retrieval scores; stochastic local generation.
Citation validity and verbatim component quotes establish provenance, not
universal relevance, factual entailment, completeness or prompt-injection immunity.
Cold model loading can exceed the presentation timer; never fabricate a live result.
No deployment or external customer-message delivery is performed.

The genuine database and verified backup remain local and checksum-preserved.
The release excludes secrets, runtime databases/backups, virtual environments,
node_modules, weights, FAISS indexes, logs/caches and machine-specific paths.
