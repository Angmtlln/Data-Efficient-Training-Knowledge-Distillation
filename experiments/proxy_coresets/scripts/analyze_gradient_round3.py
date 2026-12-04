"""Validate and summarize the exported gradient-selection experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT.parents[1] / "results" / ROOT.name
EXPORT = RESULTS_DIR / "gradient_round3_results"
OUTPUT = RESULTS_DIR / "gradient_round3_analysis"
METHODS = ("grad_random", "grad_len8", "grad_glister", "grad_craig")
RUN_COLUMNS = ["val_acc", "val_f1", "test_acc", "test_f1", "best_epoch", "train_time_s"]


def validate_partition():
    selection = np.load(EXPORT / "data/gradient_selection_val_idx.npy")
    evaluation = np.load(EXPORT / "data/gradient_epoch_val_idx.npy")
    if (selection.shape != (1000,) or evaluation.shape != (1000,)
            or not np.array_equal(np.sort(np.concatenate((selection, evaluation))), np.arange(2000))):
        raise ValueError("invalid validation partition")


def collect_runs(scores, results):
    budget = int(len(scores) * 0.1)
    proxy_indices = np.load(RESULTS_DIR / "svp_results/results/subsets/random_s0.npy")
    rows = []
    for method in METHODS:
        for seed in range(3):
            name = f"{method}_s{seed}"
            matches = results.loc[(results.subset == name) & (results.seed == seed)]
            if len(matches) != 1 or int(matches.n_train.iloc[0]) != budget:
                raise ValueError(f"invalid run {name}")

            indices = np.load(EXPORT / f"results/subsets/{name}.npy")
            if (len(indices) != budget or len(np.unique(indices)) != len(indices)
                    or np.any((indices < 0) | (indices >= len(scores)))):
                raise ValueError(f"invalid subset {name}")

            if method == "grad_craig":
                weights = np.load(EXPORT / f"results/subsets/{name}_weights.npy")
            else:
                weights = np.ones(len(indices))
            if (weights.shape != (len(indices),) or not np.isfinite(weights).all()
                    or (weights < 0).any() or not np.isclose(weights.mean(), 1)):
                raise ValueError(f"invalid weights {name}")

            run = matches.iloc[0]
            subset = scores.iloc[indices]
            rows.append(dict(
                method=method,
                seed=seed,
                **{column: run[column] for column in RUN_COLUMNS},
                positive_share=subset.label.mean(),
                weighted_positive_share=np.average(subset.label, weights=weights),
                label_issue_share=subset.label_issue.mean(),
                weighted_label_issue_share=np.average(subset.label_issue, weights=weights),
                mean_words=subset.n_words.mean(),
                zero_weights=int((weights == 0).sum()),
                weight_max=weights.max(),
                weight_effective_n=weights.sum() ** 2 / (weights @ weights),
                proxy_overlap=len(np.intersect1d(indices, proxy_indices)),
            ))
    return pd.DataFrame(rows)


def read_timings():
    data = EXPORT / "data"
    return {
        "proxy": json.loads((data / "gradient_proxy_info.json").read_text(encoding="utf-8")),
        "glister": json.loads((data / "grad_glister_info.json").read_text(encoding="utf-8")),
        "craig": [
            json.loads((data / f"grad_craig_s{seed}_info.json").read_text(encoding="utf-8"))
            for seed in range(3)
        ],
    }


def main():
    scores = pd.read_parquet(ROOT / "data/scores.parquet").sort_values("pool_idx").reset_index(drop=True)
    if not np.array_equal(scores.pool_idx, np.arange(len(scores))):
        raise ValueError("pool indices do not align")
    validate_partition()

    results = pd.read_csv(EXPORT / "results/results.csv")
    results = results.loc[results.tag == "gradient_round3"]
    full = results.loc[(results.subset == "full") & (results.seed == 0)]
    if len(full) != 1 or int(full.n_train.iloc[0]) != len(scores):
        raise ValueError("full run missing")

    runs = collect_runs(scores, results)
    metrics = [
        "val_acc", "val_f1", "test_acc", "test_f1", "train_time_s", "positive_share",
        "label_issue_share", "weighted_label_issue_share", "weight_effective_n",
    ]
    summary = runs.groupby("method")[metrics].agg(["mean", "std", "count"])
    timings = read_timings()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUTPUT / "runs_and_features.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv")
    full.to_csv(OUTPUT / "full.csv", index=False)
    (OUTPUT / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print("Saved analysis to", OUTPUT)


if __name__ == "__main__":
    main()
