"""Recalculate published metrics from saved predictions without loading models."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def metrics(labels, predictions, probabilities=None):
    if labels.ndim != 1 or labels.shape != predictions.shape or not len(labels):
        raise ValueError("Invalid prediction shape")
    if not np.isin(labels, [0, 1]).all() or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Expected binary labels and predictions")
    correct = int(np.count_nonzero(labels == predictions))
    f1 = []
    for label in (0, 1):
        true_positive = np.count_nonzero((labels == label) & (predictions == label))
        denominator = np.count_nonzero(labels == label) + np.count_nonzero(predictions == label)
        f1.append(2 * true_positive / denominator if denominator else 0.0)
    scores = {
        "n": len(labels),
        "correct": correct,
        "accuracy": correct / len(labels),
        "macro_f1": sum(f1) / 2,
    }
    if probabilities is not None:
        if probabilities.shape != labels.shape or not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise ValueError("Invalid positive class probabilities")
        scores["brier"] = float(np.mean((probabilities.astype(float) - labels) ** 2))
    return scores


def check(source, actual, expected):
    for field in ("n", "correct", "accuracy", "macro_f1", "brier"):
        if field in expected:
            if field not in actual or abs(actual[field] - float(expected[field])) > 1e-8:
                raise ValueError(f"{source}: {field}: expected {expected[field]}, got {actual.get(field)}")


def verify_root_pairs():
    folder = RESULTS / "root_pairs"
    runs = list((folder / "runs").glob("*/predictions.csv"))
    with (folder / "runs.csv").open(newline="", encoding="utf-8") as stream:
        expected = {(row["method"], row["seed"]): row for row in csv.DictReader(stream)}
    for path in runs:
        method, selection_seed, *_ = path.parent.name.split("__")
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        labels = np.array([int(row["label"]) for row in rows])
        predictions = np.array([int(row["prediction"]) for row in rows])
        check(path, metrics(labels, predictions), expected.pop((method, selection_seed[2:])))
    if expected:
        raise ValueError(f"Missing root pair predictions for {list(expected)}")
    return len(runs)


def verify_sam():
    count = 0
    for series in ("late_sam", "sam_replication", "sam_timing", "selection_sam"):
        archives = list((RESULTS / series / "evaluation").glob("*.npz"))
        if not archives:
            raise ValueError(f"No prediction archives for {series}")
        for path in archives:
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            with np.load(path, allow_pickle=False) as data:
                for split, expected in metadata["scores"].items():
                    name = split.removesuffix("_clean")
                    mask = data[f"{name}_clean"] if split.endswith("_clean") else slice(None)
                    labels = data[f"{name}_labels"][mask]
                    predictions = data[f"{name}_prediction"][mask]
                    probabilities = data[f"{name}_p_positive"][mask]
                    check(f"{path} / {split}", metrics(labels, predictions, probabilities), expected)
        count += len(archives)
    return count


def verify_dynasent():
    archives = list((RESULTS / "dynasent_sam" / "runs").glob("*/*/predictions.npz"))
    if not archives:
        raise ValueError("No DynaSent prediction archives")
    for path in archives:
        metadata = json.loads(path.with_name("metadata.json").read_text(encoding="utf-8"))
        with np.load(path, allow_pickle=False) as data:
            for subset, expected in metadata["scores"].items():
                mask = data["clean"] if subset == "clean" else slice(None)
                actual = metrics(data["labels"][mask], data["prediction"][mask], data["p_positive"][mask])
                check(f"{path} / {subset}", actual, expected)
    return len(archives)


def main():
    count = verify_root_pairs() + verify_sam() + verify_dynasent()
    print(f"Verified published metrics from {count} saved prediction files.")


if __name__ == "__main__":
    main()
