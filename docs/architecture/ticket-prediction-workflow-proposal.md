# Ticket prediction and provenance: implementation proposal

**Status: UI prediction workflow implemented in Phase 15; independent suggestion
provenance implemented in Phase 16.** This document retains the Phase 14 design
and its boundaries. The additive provenance migration is implemented and tested
on disposable databases, but has NOT been applied to the genuine database.
Operational migration requires separate approval. No demonstration profile exists.

## Scope and current behavior

- [TicketCreateForm](../../frontend/src/features/tickets/TicketCreateForm.tsx)
  creates a ticket, caches it and starts an independent prediction before navigating.
- [Backend creation](../../backend/app/services/tickets.py) commits the ticket
  independently, with no ML suggestion.
- [TicketAIActions](../../frontend/src/features/tickets/TicketAIActions.tsx)
  reads existing prediction metadata and offers a manual prediction action.
- [Shared prediction coordination](../../frontend/src/features/tickets/solution-prediction.ts)
  uses a cache-owned mutation with per-ticket coordination, disabled automatic
  retries, shared progress/error state and guarded full-ticket refresh.
- [Solution prediction](../../backend/app/services/solution_prediction.py)
  saves model/dataset provenance for accepted and abstained runs. Accepted
  writes use a concurrency guard; unavailable models are explicit errors.
- [Rule actions](../../backend/app/services/ticket_intelligence.py) can replace
  the shared active suggestion and mark ML runs non-current. Historical ML
  records are retained. New rule snapshots and active-source references persist
  independently; legacy null snapshots remain unknown.

Default RAG behavior, evidence/citation validation and explicit human approval
are out of scope. The live threshold stays unset. Historical positive isolated
integration tests are not a currently available demonstration profile. A future
profile needs separate approval, isolated storage, corpus/model checks and
fresh evaluation; this proposal supplies no live cutoff or activation command.

## A. Implemented automatic prediction after UI ticket creation

### Trigger and ownership

1. Keep `POST /api/tickets` unchanged. Only a successful creation response with
   its returned ticket ID may initiate the secondary operation.
2. Cache that returned ticket, acknowledge creation and navigate normally.
   Start exactly one independent prediction mutation from the successful
   create event, using `POST /api/tickets/{returned_id}/predict-solution`.
   Do not derive the ID from list order, ticket number or a subsequent search.
3. Extract the manual prediction's request/cache/notification behavior into a
   shared prediction coordinator/hook used by create and detail actions.
   Cache-owned completion handlers update the shared QueryClient and
   notifications even if the create form unmounts. Do not rely on a
   per-`mutate` callback attached to the disappearing form, or component-local
   progress state that disappears during navigation.
4. The creation mutation must not return/await an uncaught prediction promise.
   The independent mutation owns prediction errors. Never retry ticket creation,
   roll back/delete the created ticket, or report "creation failed" because
   inference or a post-save refresh failed.
5. Disable automatic prediction retries. Do not trigger it from detail mount,
   `useEffect`, list refresh, route re-entry, reload or absence of a saved result.
   A failed/abstained attempt is not a reason to run inference again on reload.

This is UI-created-ticket automation, not API-wide automation or a durable
worker. Closing the browser between creation and the secondary request can
leave a created ticket without a prediction; the manual action is the recovery.
Do not claim exactly-once execution across browser crashes/tabs.

### Coordination, states and refresh

Reuse the existing per-ticket mutation identity from
[query-keys.ts](../../frontend/src/features/tickets/query-keys.ts).
**Mutation keys do not deduplicate or lock requests.** Add a synchronous
in-flight check before starting inference, with no asynchronous gap before
registering the mutation. Both automatic/manual entry points must use it.
Expose shared pending state to competing ticket actions and review controls;
do not rely only on the detail component's local `isPending`. Use operation
metadata to distinguish prediction from other mutations sharing the ticket key.
Backend concurrency protection remains necessary for other tabs/clients.

| State | Visible behavior |
|---|---|
| Running | "Ticket created; predicting a local ML solution." Show progress on the detail page; block competing prediction/suggestion mutations and stale approval. |
| Accepted | Show the backend's text, model/version, method, dataset reference, score, threshold and timestamp. Do not invent frontend provenance. |
| Abstained | "Local model abstained; the saved suggestion was not changed." Retain the previous active text and show the recorded attempt. |
| Failed | "Ticket created; prediction unavailable" with the actual reported error. A 409 requires refreshed ticket state and explicit retry, not an automatic overwrite/retry. |
| Saved, refresh failed | State that inference was saved but the latest ticket could not be loaded. Offer a GET refresh, not another prediction or ticket creation. |

Observe mutation state through the shared cache so navigation does not lose
progress. On reload, read persisted prediction state; an interrupted request
can be reported as not yet confirmed, never replayed automatically.

On completion, update the existing prediction query and GET the full current
ticket. Refresh detail/list/review state and any RAG history whose currentness
depends on ticket input. Do not approximate the new timestamp/review token
with a partial local text patch. Existing unsent reviewer edits must survive
refresh and require renewed confirmation if server content changed.

Keep the manual **Predict ML solution** action for retries and tickets created
through other clients. Never make a rule suggestion the fallback for a failed
ML request. Preserve model/version and all provenance from the existing API.

### Implementation surface

- A small shared frontend prediction coordinator handles create success
  orchestration and detail-page progress/action coordination.
- Existing service calls, query keys, ticket-cache and error notification patterns
  are reused; there is no worker, backend-create coupling or schema change.
- API-wide automation would be a separate contract and reliability decision.

## B. Implemented independent suggestion provenance

### Compatibility and persisted structure

Retain `Ticket.predicted_solution` as the active-suggestion compatibility field.
Use [SolutionPredictionRun](../../backend/app/models/solution_prediction.py)
for historical ML text and model name/version/method, dataset version/hash,
similarity/threshold, matched examples, timestamp and input hash. Do not duplicate
or rewrite that history when rules run. Prediction-run currentness may change.

One **nullable typed JSON snapshot**, `Ticket.solution_provenance`, has the core
contract below. See the [Pydantic schema](../../backend/app/schemas/ticket.py)
for the complete implemented response-use fields:

```typescript
type ActiveSuggestion =
  | { source: "unknown" }
  | { source: "local_ml"; prediction_run_id: number }
  | { source: "rule_based"; rule_result_id: string };

interface SolutionProvenance {
  schema_version: 1;
  active: ActiveSuggestion;
  last_rule_suggestion: {
    result_id: string;
    text: string;
    ruleset_id: string;
    ruleset_version: string;
    input_hash: string;
    category: string;
    created_at: string;
  } | null;
}
```

Rule IDs/version and UTC
timestamps must be generated by the backend for new results, not fabricated for
old tickets. Hash the inputs actually used by rules, including effective category;
do not blindly reuse the ML hash, which covers subject/description only.

### Atomic update and read rules

1. A rule solution/response call saves its active text and rule snapshot,
   sets explicit rule origin, and invalidates ML-current flags in one
   transaction. Retain the latest rule snapshot when ML later becomes active.
2. Accepted ML saves its run, active text and run reference atomically.
   Verify that the reference belongs to this ticket. Flush for a run ID within
   the transaction; roll everything back if the active-ticket CAS fails.
3. ML abstention saves an attempted run but leaves the active text/origin and
   last rule snapshot unchanged. Latest attempt is not necessarily active ML.
4. Extend write guards to cover the captured ticket version/update time, not
   only text equality: equal text with different provenance is still a change.
   Assign a new validated JSON value rather than mutating untracked nested JSON.
5. Expose a nullable read-only typed `solution_provenance` on ticket reads.
   For an active ML reference, also resolve a read-only `active_ml_prediction`
   projection from the same ticket's existing run and a `last_ml_suggestion`
   projection for the latest accepted output; do not treat the latest
   abstained attempt as the active result. Keep the existing latest-prediction
   endpoint's semantics. Clients must not set provenance through ticket updates.
   Display input staleness separately from origin: an old ML/rule result can
   retain its known source without being a current recommendation.
6. Require the rule reference to match the saved rule result, and active text
   to match its referenced result. Matching text alone cannot establish source.
   The UI distinguishes active source, latest ML attempt, historical ML output
   and latest rule output, even when strings are identical.
7. Include active-origin changes in server timestamp/review-token protection.
   Refresh must require renewed review even if the suggestion text is identical;
   never bypass explicit approval or overwrite a human final response.
8. Legacy null snapshots stay unavailable/unknown. Existing authoritative ML
   currentness checks may still be displayed as such; never backfill invented
   rules, timestamps or model metadata by comparing strings.

No separate rule-history table is proposed: this stores the latest rule result,
not an immutable history of every rule call. Per-run evaluation-report metrics
are also not currently stored; dataset references are not metric snapshots.
The existing prediction endpoint exposes the latest attempt, not a complete ML
history browser; this design adds active-result resolution, not history browsing.

The snapshot also captures template-draft input and active source at final
approval, including text and a response hash. Rule-use snapshots retain the
referenced rule even after the latest rule is replaced. Approval context is
not a claim that a human copied the suggestion. The derived
`generated_response_suggestion` is exposed only while its hash matches the
saved draft, so a later RAG draft is not attributed to the old template.
RAG generation/retrieval code is unchanged.

`POST /api/tickets/{id}/active-suggestion` accepts a saved ML/rule reference and
the current review token. It rejects cross-ticket, abstained, missing or
stale-input results. Selecting changes neither final responses nor historical
model metadata. Re-selecting the same current reference is a no-op; equal text
with a different source still changes version/review token.

The [explicit migration](../../backend/scripts/migrate_solution_provenance.py)
adds only the nullable JSON column, is idempotent, and does not backfill records.
Startup refuses an unmigrated tickets table before creating tables. See the
[operational migration gate](../../backend/README.md#independent-suggestion-provenance-and-existing-database-upgrade).
The separately approved Phase 16 migration was verified with the retained backup and unchanged original tickets. Fresh databases already contain the column; older evaluator databases still require explicit backup, rehearsal and migration.

## C. Regression requirements

### Automatic workflow (implemented regression coverage)

- One successful creation -> one prediction with the returned ID. Creation
  failure -> no prediction. Pending/double clicks must not create duplicates.
- Accepted, abstained, unavailable, network-error and 409 cases: creation stays
  successful, the saved ticket remains accessible, manual retry stays available.
- Navigation/unmount retains completion/error handling and shared progress.
  Strict Mode, reload, back navigation and detail-only visits do not POST again.
- Automatic/manual overlap is blocked within a client; concurrent external edits
  preserve backend CAS failure and refresh behavior.
- Saved prediction plus failed GET refresh is labeled correctly; retry refresh
  does not invoke inference. Refresh updates full ticket/review state without
  discarding human edits or allowing stale approval.

### Provenance (implemented regression coverage)

- Both rule endpoints preserve all historical ML text/model/dataset/timestamp
  fields; active source and distinct results survive reload/restart.
- Equal rule/ML text does not imply the same origin. Accepted ML, abstention
  after prior success, and source changes during inference preserve invariants.
- Invalid/cross-ticket run IDs, inconsistent rule references and client-supplied
  metadata are rejected. Legacy null metadata is not invented.
- Origin-only changes invalidate review; concurrent source swaps cannot pass a
  text-only CAS. Transactions roll back snapshot/run/text writes together.
- Nullable additive migration preserves records/indexes, is idempotent and is
  tested only on temporary data until separately authorized.

Retain existing manual-action, identical-text provenance, abstention, missing
model, concurrency, citation and approval regression tests. Add focused cases in
the current ticket management and prediction test files rather than weakening
existing assertions. Rerun complete suites/typecheck/lint/build when behavior
changes; no RAG setting, citation rule or threshold change is part of this design.

## Approval boundary

Phase 14 changed documentation only; Phase 15 implemented automatic UI prediction.
Phase 16 implements independent provenance and selection, with migration tests
on disposable databases. Any genuine migration still needs separate approval.
A future isolated demo, dataset expansion, Git publication, deployment and a new
submission ZIP remain out of scope. Existing real-integration tests run only in
isolated storage and do not change the live RAG threshold.
