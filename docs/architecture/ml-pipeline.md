# Local ML Pipeline

## Dataset

[solution_training_v1.json](../../backend/evaluation/solution_training_v1.json) retains all 84 original synthetic examples and 12 classes unchanged. The versioned [v2 extension](../../backend/evaluation/solution_training_v2.json) pins its SHA-256 and adds 66 examples, for 150 total. Categories and reference solutions are inherited from v1, not relabeled for balance. Neither file contains real customer or approved-response data.

The extension manually groups tickets by underlying scenario (for example, expired reset links versus missing reset email). Before adding examples or observing grouped metrics, seed 42 selected one original scenario family per class from sorted group names. Those 12 families contain 33 frozen evaluation examples. All additions belong to non-held-out families; paired models use exactly the same evaluation IDs. This is a developer-authored synthetic holdout, not a blinded external benchmark.

Validation rejects duplicate IDs, normalized duplicate text, additions to held-out families, changed base bytes, and near duplicates assigned to different families. A stateless character-hashing cosine audit flags pairs at 0.80; it does not fit the prediction vocabulary. The two flagged existing pairs share families/partitions; no new pair crosses that threshold. Manual semantic grouping complements, but cannot be proven complete by, lexical detection.

## Training

The default training script evaluates v2 and fits only its 117 training examples; the 33 holdout rows are never fitted or persisted in the candidate. Both TF-IDF vocabularies and IDF weights are learned only from training text. The unchanged architecture combines:

- Word TF-IDF bigrams
- Character TF-IDF n-grams
- Cosine nearest-neighbor prediction
- A provisional similarity threshold of 0.25

Run from the backend directory:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_solution_model --compare-baseline
.\.venv\Scripts\python.exe -m scripts.train_solution_model
```

Explicit evaluation of an ungrouped legacy dataset retains the old row-stratified split for reproducibility, labeled as a paraphrase-leakage risk. The training command still saves only that split's training rows.

## Evaluation

The evaluation reports accuracy, macro precision/recall/F1, weighted F1, per-class scores, a confusion matrix with a separate abstention column, top-3 accuracy, MRR@3, coverage, unrelated-example acceptance, per-query scores and similarity distributions. Abstention counts as a miss; similarity is not calibrated confidence.

The paired baseline retrains the original architecture on 51 original training rows; it does not score the retained all-84 deployment artifact on rows that artifact has already seen.

| Same 33-row scenario holdout, cutoff 0.25 | Original training subset (51) | Expanded training subset (117) |
| --- | ---: | ---: |
| Accuracy | 81.82% (27/33) | 78.79% (26/33) |
| Macro precision | 0.8194 | 0.8194 |
| Macro recall | 0.8542 | 0.7847 |
| Macro F1 | 0.7968 | 0.7837 |
| Abstention | 0/33 | 4/33 |
| Incorrect accepted predictions | 6 | 3 |
| Unrelated accepted | 0/6 | 0/6 |

The decline is retained, not tuned away. Refitting on expanded text changes word/character vocabularies from 761/2028 to 2702/4616 features. Holding the original 51 neighbor rows fixed while using expanded features reproduces all four newly sub-threshold maximum scores: 0.1990, 0.1636, 0.2434 and 0.2443. Two replace previous mistakes, two replace correct answers, and one other mistake becomes correct. The fixed threshold is unchanged. The candidate is **not automatically promoted**.

The old 17-row row-split result of 100% is not comparable to this scenario holdout. Small per-class supports (some one row), developer-visible synthetic data and imperfect semantic grouping prohibit claims of improved real-world performance. Future tuning requires a separate development partition and a new untouched final test, not reuse of this holdout.

Rejecting all six frozen unrelated examples is not universal out-of-domain detection. A post-hoc probe, "Growing tomatoes / How do I water my vegetable garden?", is falsely accepted as account configuration by the retained original artifact (0.3319), paired baseline (0.3411) and candidate (0.3117). This existing limitation is recorded separately, not added to training or used to tune the threshold. It reinforces the decision not to promote the candidate or claim calibrated rejection.

## Persistence

The model is stored as validated JSON, not pickle. The new default output is `backend/models/solution_predictor/v2.json`; training refuses to overwrite any existing artifact. The application still defaults to the retained `v1.json` and does not switch automatically. **Keep v1 active.** Fresh installations reproduce it explicitly with `python -m scripts.train_solution_model --legacy-v1`, not by promoting v2. This narrowly guarded option fits the original all-84 legacy dataset and emits its original JSON shape/version; it makes no independent evaluation claim. A checksum regression verifies byte-identical reproduction under the constrained scikit-learn version. Ordinary v2 fitting and its holdout guards are unchanged.

New model identities fingerprint dataset checksum, ordered training IDs, architecture, threshold and scikit-learn version. The verified candidate is `2-1966b5085f8a762d`, dataset `synthetic-support-solutions-v2`. Legacy version `1` artifacts remain loadable. Health responses and persisted prediction runs use the loaded artifact's identity, not a global version constant. Old runs retain their metadata when models switch.

## Prediction behavior

Every successful prediction operation persists an accepted or abstained ML run
with its model/dataset metadata, score, threshold and timestamp. Only acceptance
replaces the shared active ticket suggestion. Abstention records the attempt
while leaving the existing suggestion unchanged; an unavailable model is an
error, not a fabricated abstention record. Ticket or suggestion changes during
accepted inference can cause conflict responses.

The creation API does not invoke ML within its transaction. After successful UI
creation, the frontend independently calls prediction with the returned ID.
Pending/running, successful, abstained and failed states survive navigation through
shared client-cache state. Failure does not undo creation. Reload reads persisted
results without repeating inference, and the manual action remains available.
Client error/progress state is not a durable background-job record.

Rule-based solution and response endpoints can replace the shared active
suggestion and mark ML runs non-current. Historical ML text, model version,
timestamp and dataset metadata remain in those runs. A matching string alone
does not establish ML provenance, and legacy saved rule origin may be unknown.

The nullable `tickets.solution_provenance` snapshot independently records the
latest rule result, active ML/rule reference, template input and approval context.
The immutable ML output/model metadata stay in `solution_prediction_runs`.
Ticket reads resolve active and latest accepted ML separately from the latest
attempt (which can abstain). Legacy null snapshots stay unknown.

The UI can select saved, current-input suggestions without rerunning inference.
Selection uses the review token and ticket-version/provenance concurrency guards;
equal text with a different source still requires renewed human review.
Template input and active-at-approval are recorded separately; approval context
does not prove a human copied that suggestion. No RAG behavior changed.

See the [implemented workflow and provenance contract](ticket-prediction-workflow-proposal.md)
and [explicit database upgrade](../../backend/README.md#independent-suggestion-provenance-and-existing-database-upgrade).
Training and evaluation do not migrate or write to the genuine database; database upgrades remain separate, explicitly approved operations.
