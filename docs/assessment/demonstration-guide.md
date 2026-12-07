# Demonstration Guide

## Preparation

Use isolated database and storage paths. Upload only synthetic knowledge documents. Do not perform destructive operations against existing data.

Use exactly these ten maintained guides:

| Guide | File |
|---|---|
| Password recovery | [password_recovery.md](../../sample_knowledge/evaluated_baseline/password_recovery.md) |
| VPN troubleshooting | [vpn_troubleshooting.md](../../sample_knowledge/evaluated_baseline/vpn_troubleshooting.md) |
| Billing and payments | [billing_and_payments.md](../../sample_knowledge/evaluated_baseline/billing_and_payments.md) |
| Refund handling | [refund_policy.md](../../sample_knowledge/evaluated_baseline/refund_policy.md) |
| Account escalation | [account_escalation.md](../../sample_knowledge/evaluated_baseline/account_escalation.md) |
| MFA device recovery | [mfa_device_recovery.md](../../sample_knowledge/mfa_device_recovery.md) |
| VPN diagnostic comparison | [vpn_diagnostic_comparison.md](../../sample_knowledge/vpn_diagnostic_comparison.md) |
| Payment reconciliation | [payment_reconciliation_evidence.md](../../sample_knowledge/payment_reconciliation_evidence.md) |
| Cancellation-state review | [cancellation_state_review.md](../../sample_knowledge/cancellation_state_review.md) |
| Escalation handoff | [escalation_ownership_handoff.md](../../sample_knowledge/escalation_ownership_handoff.md) |

Do not upload the five numbered legacy root guides or all fifteen files
recursively. Their filenames/chunks and policy assumptions differ from the
evaluated corpus. With documented processing defaults, the ten maintained
guides produce 15 chunks/embeddings/vectors at dimension 384. Follow the
[supported ingestion steps](../setup/assessment-zip-setup.md#8-upload-process-embed-and-synchronize-the-evaluated-corpus).

## Mode and evidence scope

- **Default safe mode is implemented:** the threshold is unset, so ticket RAG
  saves an investigation draft without accepted citations or Ollama generation.
  Health/model checks can still contact Ollama.
- **Current live configuration:** the Phase 14 read-only check confirmed that
  the threshold is still unset; this guide does not change it.
- **Historical positive generation:** completed isolated integration tests used
  a measured test-only boundary. A recording/result must be labeled historical,
  not presented as a fresh live UI answer.
- **Isolated experimental mode is explicitly opt-in.** It uses only pinned
  synthetic artifacts in separately copied storage. It never sets the live
  production threshold. Multipart drafts distinguish supported and unsupported
  components using independent retrieval and verified answer passages;
  do not represent it as fully verified or production-ready.

## Isolated experimental profile

Leave the genuine backend and its threshold configuration unchanged. In a
separate PowerShell terminal, from `backend` with its virtual environment
activated and the existing source configuration selected:

```powershell
$demo = Join-Path $env:LOCALAPPDATA ("AI-Customer-Ticket-Response-System\rag-demo\" + (Get-Date -Format "yyyyMMdd-HHmmss"))
python -m scripts.prepare_rag_demo --directory $demo
```

The command requires the already processed ten-guide corpus, its real 15-vector
FAISS index, the evaluated local MiniLM artifact and an existing database with
the separately approved provenance column. It never migrates a source database,
uploads duplicates, rebuilds an index or downloads a model. It refuses to reuse
an existing destination. Copied document paths are rebound only in the copy.

Run the printed process-local environment assignments in that separate terminal.
Before the printed Uvicorn command, additionally set the demo frontend origin:

```powershell
$env:CORS_ALLOWED_ORIGINS='["http://127.0.0.1:5187"]'
python -m uvicorn app.main:app --host 127.0.0.1 --port 8017
```

In another terminal, from `frontend`:

```powershell
$env:VITE_API_BASE_URL='http://127.0.0.1:8017/api'
npm run dev -- --host 127.0.0.1 --port 5187 --strictPort
```

Do not edit the genuine application's environment file. The printed settings
explicitly enable `RAG_DEMO_MODE_ENABLED=true`,
`RAG_DEMO_PROFILE=synthetic-ten-v1` and the evaluated top-K limit of 5.
Startup verifies exact corpus/chunks/model artifact and installed
`llama3.2:3b`; missing prerequisites fail clearly without cloud fallback.
The RAG panel reports current mode/model and the independently saved run's
mode, evidence, invocation and citation-validation status. Old snapshots are
labelled unrecorded rather than reclassified as demonstrations.

The experimental cutoff is `0.622269`, independent of
`RAG_RETRIEVAL_MIN_SIMILARITY`. The initially considered `0.607636` admitted
two irrelevant chunks under actual structured queries and was rejected.
The final cutoff has zero observed irrelevant top-5 hits and zero no-evidence
false acceptances across both representations of the existing 46 cases, but
misses 21/30 plain and 20/30 structured answerable queries. These are repeated
representations of the same small synthetic dataset, not 92 independent cases
or a general safety guarantee.

Use the reproducible [synthetic scenarios](../../backend/evaluation/rag_demo_scenarios_v1.json)
only in isolated storage. Password recovery, VPN, failed-payment reconciliation
and refund review produce real cited drafts; unrelated gardening abstains
without calling Ollama. Generation never approves a response.

In explicit demo mode, syntactically separated requests (question boundaries,
newlines, and explicit coordinating phrases) receive independent queries through
the same retrieval/corpus/threshold/context checks. The combined query is diagnostic,
not a veto on individual components. No component borrows acceptance from another.
Each eligible component gets one local extractive assessment bound by the
application to its input request, not a model-assigned request ID. Its answer quote
must occur verbatim in its own cited, accepted source. Invented/excluded source IDs,
wrong-source quotes, and malformed assessments fail closed without saving a draft.
At most eight explicit components are allowed.
This bounded parser is not universal semantic decomposition: implicit requests or
unrecognized phrasing may remain a single component.

Supported components receive separate local generation using only their selected
answer passage and must return valid model-provided citations. The component
response must match that passage (after existing whitespace normalization);
uncited content and added procedures are rejected, not silently rewritten. Unsupported
components receive a clearly labeled application-owned statement that the
requested outcome cannot be confirmed from available knowledge and requires human
investigation. No dates, approvals, policies, or citations are invented. The UI
separates this composed review draft from preserved original validated model text
and shows partial coverage. Both remain in existing immutable result snapshots;
explicit human editing/approval remains a separate action.

There is one local passage-assessment call per independently eligible component,
then up to two existing bounded generation attempts per supported component.
A component failing its retrieval gate makes no model call, even if another
component passes. If every component fails, no model is called.
The real password/refund-date case now explicitly declines refund timing while
retaining cited password guidance. The real both-supported reset-email/expired-link
case also retains both documented answers. Component retrieval scores and selected
quotes are saved in existing JSON snapshots, with stable source IDs across shared
chunks; neither existing records nor SQL schema are rewritten.

An application-owned conservative flag floor also marks review/investigation or
explicit unresolved-outcome wording for human investigation regardless of the
model's advisory boolean. It does not change model text/citations or approve a
response. Deterministic false/true model-flag regressions and independent-database
real refund runs cover this consistency rule.

Local passage selection remains a semantic model judgment. A verbatim quote and
valid citation prove provenance, not relevance or completeness for every possible
request. Synthetic-corpus calibration and explicit human review remain essential.
Do not substitute a recorded result or weaker assertion for live verification.

## Flow

1. Open the dashboard and confirm backend, Ollama, FAISS, embedding, and solution-model status.
2. Upload exactly the ten guides above into the isolated library if not already present; inspect existing document IDs rather than uploading duplicates.
3. Process the documents and generate embeddings.
4. Synchronize the isolated FAISS index.
5. Create a synthetic password-reset, VPN, billing, refund, or escalation ticket.
6. Observe automatic local ML prediction after UI creation and review its separate provenance. Use **Predict ML solution** for an explicit retry or an API-created ticket.
7. Request a RAG response explicitly. In standard mode with the threshold unset, verify an investigation draft with no LLM generation. In the separately launched experimental profile, supported scenarios can generate a cited draft.
8. Review the mode, assessment reason, accepted/excluded evidence and source attribution. Accepted evidence/citations must remain empty when unassessed. Never present an experimental run as standard-mode success.
9. Edit the response and open human approval confirmation.
10. Confirm or cancel without external delivery.
11. Reopen the ticket to verify persisted human text and resolved status.
12. Reload and restart the isolated backend, then reopen the ticket: verify the original RAG draft, assessment/timestamps and exact saved source/citation mapping remain separate from the human final response.

This flow includes preparation and restart verification; it is not a two-minute
presentation. Post-create UI prediction is implemented independently of ticket
creation success; its failure must not create another ticket. The existing
manual prediction action and explicit approval requirement are unchanged.

## Speaking points

- The solution model is trained on synthetic labeled examples.
- Similarity is not probability or factual confidence.
- The retrieval threshold should be calibrated on representative real data.
- Citation validation is structural, not semantic entailment proof.
- Existing databases need the explicit additive snapshot migration after a verified backup. Legacy missing metadata must be labelled unavailable, never invented.
- Stale review must refresh the ticket and require renewed confirmation while preserving in-page edits.
- Authentication, authorization, and production privacy controls are outside the assessment implementation.
