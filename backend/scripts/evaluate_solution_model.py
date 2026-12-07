import argparse
import json
from pathlib import Path

from app.services.solution_model import (
    DEFAULT_THRESHOLD, SolutionModelError, audit_dataset, evaluate_model, grouped_baseline, load_dataset,
)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate the local synthetic solution predictor on a held-out split.")
    parser.add_argument("--dataset", type=Path, default=root / "evaluation" / "solution_training_v2.json")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--compare-baseline", action="store_true", help="Retrain v1 on the same frozen scenario holdout, never evaluate its all-data artifact.")
    args = parser.parse_args()
    try:
        version, digest, examples, unrelated = load_dataset(args.dataset)
        report = evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest, threshold=args.threshold)
        if args.compare_baseline:
            old_version, old_digest, original, old_unrelated = load_dataset(args.dataset.parent / "solution_training_v1.json")
            baseline = evaluate_model(
                grouped_baseline(original, examples), old_unrelated,
                dataset_version=old_version, dataset_sha256=old_digest, threshold=args.threshold,
            )
            if baseline["evaluation_ids"] != report["evaluation_ids"]:
                raise ValueError("Paired evaluation must use identical frozen examples.")
            report = {"baseline": baseline, "expanded": report, "duplicate_audit": audit_dataset(examples)}
    except (SolutionModelError, ValueError):
        print("Model evaluation failed; verify the dataset and threshold.")
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())