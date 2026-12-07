import argparse
import json
from pathlib import Path

from app.services.solution_model import DEFAULT_THRESHOLD, SolutionModelError, evaluate_model, load_dataset


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate the local synthetic solution predictor on a held-out split.")
    parser.add_argument("--dataset", type=Path, default=root / "evaluation" / "solution_training_v1.json")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    try:
        version, digest, examples, unrelated = load_dataset(args.dataset)
        report = evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest, threshold=args.threshold)
    except (SolutionModelError, ValueError):
        print("Model evaluation failed; verify the dataset and threshold.")
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())