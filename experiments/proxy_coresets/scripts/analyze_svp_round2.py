"""Summarize round-two exported results and subset properties."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT.parents[1] / "results" / ROOT.name
EXPORT = RESULTS_DIR / "svp_round2_results"
OUTPUT = RESULTS_DIR / "svp_round2_analysis"
METHODS = [
    "random_t4",
    "svp_kcenter",
    "svp_kcenter_cls_norm",
    "svp_kcenter_l3",
    "svp_uncertainty",
    "svp_forget_epoch",
    "svp_forget_l3",
]
RUN_COLUMNS = ["val_acc", "val_f1", "test_acc", "test_f1", "best_epoch", "train_time_s"]


def collect_runs(scores, results):
    budget = int(len(scores) * 0.1)
    rows = []
    for method in METHODS:
        for seed in range(3):
            name = f"{method}_s{seed}"
            matches = results.loc[results.subset == name]
            if len(matches) != 1 or int(matches.seed.iloc[0]) != seed:
                raise ValueError(f"Expected one matching result for {name}")

            indices = np.load(EXPORT / f"results/subsets/{name}.npy")
            if (len(indices) != budget or len(np.unique(indices)) != len(indices)
                    or (indices < 0).any() or (indices >= len(scores)).any()):
                raise ValueError(f"Invalid subset {name}")

            run = matches.iloc[0]
            subset = scores.iloc[indices]
            rows.append(dict(
                method=method,
                seed=seed,
                **{column: run[column] for column in RUN_COLUMNS},
                positive_share=subset.label.mean(),
                label_issue_share=subset.label_issue.mean(),
                mean_words=subset.n_words.mean(),
                oof_gold_prob=subset.oof_gold_prob.mean(),
            ))
    return pd.DataFrame(rows)


def save_comparison(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    labels = [
        "Random T4", "CLS", "CLS normalized", "MiniLM-L3", "Uncertainty",
        "Forgetting epoch", "Forgetting MiniLM-L3",
    ]
    colors = ["#73869a", "#79a1b0", "#5a93a5", "#218879", "#c97769", "#be9a67", "#a96861"]
    positions = np.arange(len(METHODS))
    for ax, column, title, xlabel, scale in (
        (axes[0], "test_acc", "GLUE validation: accuracy", "Accuracy", 1),
        (axes[1], "label_issue_share", "Potential label issues (existing flag)", "Share, %", 100),
    ):
        means = summary[(column, "mean")].to_numpy() * scale
        std = summary[(column, "std")].to_numpy() * scale
        ax.barh(positions, means, xerr=std, color=colors, capsize=3)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel(xlabel)

    axes[0].set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(OUTPUT / "comparison.png", dpi=180)
    plt.close(fig)


def main():
    scores = pd.read_parquet(ROOT / "data/scores.parquet").sort_values("pool_idx").reset_index(drop=True)
    if not np.array_equal(scores.pool_idx, np.arange(len(scores))):
        raise ValueError("Scores must be indexed by pool_idx")

    results = pd.read_csv(EXPORT / "results/results.csv")
    runs = collect_runs(scores, results)
    metrics = [
        "val_acc", "val_f1", "test_acc", "test_f1", "train_time_s",
        "positive_share", "label_issue_share", "mean_words", "oof_gold_prob",
    ]
    summary = runs.groupby("method")[metrics].agg(["mean", "std", "count"]).loc[METHODS]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUTPUT / "runs_and_features.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv")
    save_comparison(summary)
    print(f"Saved results in {OUTPUT}")


if __name__ == "__main__":
    main()
