# Local ML Pipeline

## Dataset

[solution_training_v1.json](../../backend/evaluation/solution_training_v1.json) contains synthetic labeled support examples. It is not real customer or approved-response data.

## Training

The training script evaluates a stratified 80/20 split with seed 42, then trains the deployment model on all examples. The implementation combines:

- Word TF-IDF bigrams
- Character TF-IDF n-grams
- Cosine nearest-neighbor prediction
- A provisional similarity threshold of 0.25

## Evaluation

The evaluation reports top-1 accuracy, top-3 accuracy, MRR@3, coverage, abstention rate, and unrelated-example acceptance. The synthetic split does not establish real-world generalization or calibrated confidence.

## Persistence

The model is stored as validated JSON, not pickle. The default output is `backend/models/solution_predictor/v1.json`. Training refuses to overwrite an existing artifact. Loading requires a compatible scikit-learn implementation.

## Prediction behavior

The endpoint persists a prediction and provenance only when the similarity meets the threshold. Abstention leaves an existing ticket suggestion unchanged. Ticket or suggestion changes during inference can cause conflict responses.
