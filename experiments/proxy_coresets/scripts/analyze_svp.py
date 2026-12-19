"""Summarize the exported Colab SVP run without changing the original results."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT.parents[1] / "results" / ROOT.name
EXPORT = RESULTS_DIR / "svp_results"
OUTPUT = RESULTS_DIR / "svp_analysis"


def subset_features(scores):
    proxy = pd.read_parquet(EXPORT / "data/svp_proxy_scores.parquet").sort_values("pool_idx")
    pool_indices = np.arange(len(scores))
    if (not np.array_equal(scores.pool_idx, pool_indices)
            or not np.array_equal(scores.pool_idx, proxy.pool_idx)):
        raise ValueError("Scores and pool indices do not align")

    scores["proxy_gold_prob"] = proxy.gold_prob_cheap.to_numpy()
    probability = scores.proxy_gold_prob.clip(1e-12, 1 - 1e-12)
    scores["proxy_entropy"] = -(
        probability * np.log(probability) + (1 - probability) * np.log1p(-probability)
    )

    budget = int(len(scores) * 0.1)
    rows = []
    for strategy in ("random", "svp_kcenter", "svp_uncertainty"):
        for seed in range(3):
            indices = np.load(EXPORT / f"results/subsets/{strategy}_s{seed}.npy")
            if (len(indices) != budget or len(np.unique(indices)) != len(indices)
                    or (indices < 0).any() or (indices >= len(scores)).any()):
                raise ValueError(f"invalid subset {strategy} {seed}")

            subset = scores.iloc[indices]
            rows.append(dict(
                strategy=strategy,
                seed=seed,
                n=len(indices),
                positive_share=subset.label.mean(),
                words_mean=subset.n_words.mean(),
                label_issue_share=subset.label_issue.mean(),
                oof_gold_prob_mean=subset.oof_gold_prob.mean(),
                proxy_correct_share=(subset.proxy_gold_prob > 0.5).mean(),
                proxy_entropy_mean=subset.proxy_entropy.mean(),
            ))
    return pd.DataFrame(rows)


def save_comparison(summary, features):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (accuracy_ax, issues_ax) = plt.subplots(1, 2, figsize=(11, 4.2))

    strategy_order = ["random", "kcenter", "svp_kcenter", "svp_uncertainty"]
    means = summary.loc[strategy_order, ("test_acc", "mean")]
    std = summary.loc[strategy_order, ("test_acc", "std")]
    accuracy_ax.bar(
        range(4), means, yerr=std, capsize=4, color=["#8e9aaf", "#5a7898", "#459989", "#c87765"],
    )
    accuracy_ax.set_xticks(
        range(4), ["Random", "K-center\n(MiniLM)", "SVP\nk-center", "SVP\nuncertainty"],
    )
    accuracy_ax.set_ylim(0, 1)
    accuracy_ax.set_ylabel("Accuracy")
    accuracy_ax.set_title("GLUE validation (n = 872), mean ± SD")

    issue_order = ["random", "svp_kcenter", "svp_uncertainty"]
    issues = features.groupby("strategy").label_issue_share.agg(["mean", "std"]).loc[issue_order] * 100
    issues_ax.bar(
        range(3), issues["mean"], yerr=issues["std"], capsize=4, color=["#8e9aaf", "#459989", "#c87765"],
    )
    issues_ax.set_xticks(range(3), ["Random", "SVP k-center", "SVP uncertainty"])
    issues_ax.set_ylabel("Potential label issues (%)")
    issues_ax.set_title("Existing label-issue flag, mean ± SD")

    fig.tight_layout()
    fig.savefig(OUTPUT / "comparison.png", dpi=180)
    plt.close(fig)


def main():
    scores = pd.read_parquet(ROOT / "data/scores.parquet").sort_values("pool_idx").reset_index(drop=True)
    features = subset_features(scores)

    results = pd.read_csv(EXPORT / "results/results.csv")
    archived_runs = results.subset.str.match(r"^(random|kcenter|svp_kcenter|svp_uncertainty)_s[012]$")
    results = results.loc[archived_runs].copy()
    results["strategy"] = results.subset.str.replace(r"_s\d+$", "", regex=True)
    metrics = ["val_acc", "val_f1", "test_acc", "test_f1", "train_time_s"]
    summary = results.groupby("strategy")[metrics].agg(["mean", "std", "count"])

    OUTPUT.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT / "subset_features.csv", index=False)
    results.to_csv(OUTPUT / "runs.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv")
    save_comparison(summary, features)
    print("Saved", OUTPUT)


if __name__ == "__main__":
    main()
