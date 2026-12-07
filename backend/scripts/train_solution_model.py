import argparse
import json
from pathlib import Path

from app.services.solution_model import (
    DEFAULT_THRESHOLD,
    MODEL_VERSION,
    SolutionModelError,
    evaluate_model,
    load_dataset,
    save_model,
    train_model,
    split_examples,
)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train a local model from synthetic support examples.")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--legacy-v1", action="store_true", help="Reproduce the retained all-84 v1 artifact, not an independent evaluation model.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    try:
        name = "v1" if args.legacy_v1 else "v2"
        dataset = args.dataset or root / "evaluation" / f"solution_training_{name}.json"
        output = args.output or root / "models" / "solution_predictor" / f"{name}.json"
        version, digest, examples, unrelated = load_dataset(dataset)
        if args.legacy_v1:
            if digest != "5ff42e2d59ee767e55f4a22bde28dec5eb2fe6d3c927c76e9090a9f15699e32d" or args.threshold != DEFAULT_THRESHOLD:
                raise ValueError("Legacy reproduction requires the unchanged original dataset and threshold.")
            training = examples
            report = {"purpose": "Legacy all-84 reproduction; not independent held-out performance.", "dataset_version": version, "training_examples": len(training)}
        else:
            report = evaluate_model(examples, unrelated, dataset_version=version, dataset_sha256=digest, threshold=args.threshold)
            training, _ = split_examples(examples)
        model = train_model(training, dataset_version=version, dataset_sha256=digest, threshold=args.threshold)
        if args.legacy_v1:
            model.model_version = MODEL_VERSION
        save_model(model, output)
    except FileExistsError:
        print("Model artifact already exists; choose a new output path.")
        return 2
    except (SolutionModelError, ValueError, OSError):
        print("Model training failed; verify the dataset, threshold, and output path.")
        return 2
    print(json.dumps(report, indent=2))
    print(f"Model artifact created: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())