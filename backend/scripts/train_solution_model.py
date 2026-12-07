import argparse
import json
from pathlib import Path

from app.services.solution_model import (
    DEFAULT_THRESHOLD,
    SolutionModelError,
    evaluate_model,
    load_dataset,
    save_model,
    train_model,
)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train a local model from synthetic support examples.")
    parser.add_argument("--dataset", type=Path, default=root / "evaluation" / "solution_training_v1.json")
    parser.add_argument("--output", type=Path, default=root / "models" / "solution_predictor" / "v1.json")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    try:
        version, digest, examples, unrelated = load_dataset(args.dataset)
        report = evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest, threshold=args.threshold)
        model = train_model(examples, dataset_version=version, dataset_sha256=digest, threshold=args.threshold)
        save_model(model, args.output)
    except FileExistsError:
        print("Model artifact already exists; choose a new output path.")
        return 2
    except (SolutionModelError, ValueError, OSError):
        print("Model training failed; verify the dataset, threshold, and output path.")
        return 2
    print(json.dumps(report, indent=2))
    print(f"Model artifact created: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())