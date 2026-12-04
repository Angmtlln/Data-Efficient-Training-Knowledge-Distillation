"""Validate the saved runs from series 01–03 and rebuild their comparison tables."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/enn-report-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/enn-report-cache")

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import t
from sklearn.metrics import accuracy_score, f1_score

from plot_results import plot_results

ROOT = Path(__file__).resolve().parents[1]
PARTS = {"part1": 15, "part2": 39, "part3": 30}
EARLY_SEEDS = [17, 42, 101]
FOLLOWUP_SEEDS = [202, 303, 404]
FOLLOWUP_COMPARISONS = [
    ("forget_dose05", "forget_random"),
    ("forget_dose10", "forget_random"),
    ("forget_all", "forget_random"),
    ("forget_dose05", "forget_matched_zero"),
    ("forget_dose10", "forget_matched_zero"),
    ("forget_all", "forget_matched_zero"),
    ("grad_nobias_mix25", "grad_raw_mix25"),
    ("grad_nobias_mix25", "grad_randomref_nobias_mix25"),
    ("grad_raw_mix25", "skill_matched_random_v2"),
    ("grad_nobias_mix25", "skill_matched_random_v2"),
    ("neg_embedding_mix25", "skill_matched_random_v2"),
]


def digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_snapshot(dataset, results, part):
    snapshot = read_json(results / "inputs" / part / "snapshot.json")
    for split in ("pool", "val", "test"):
        rows = dataset[split]
        values = list(zip(rows["orig_idx"], rows["sentence"], rows["label"]))
        require(
            digest(values) == snapshot["splits"][split]["sha256"],
            f"{part}: {split} differs from the saved dataset snapshot.",
        )
    return snapshot["splits"]["pool"]["sha256"]


def test_slices(texts):
    return {
        "negation": texts.str.contains(r"\b(?:not|never|no)\b|n't", case=False).to_numpy(),
        "contrast": texts.str.contains(r"\b(?:but|although|however|yet)\b", case=False).to_numpy(),
    }


def verify_run(run_dir, selections_dir, part, test_labels, masks, pool_sha, pool_size):
    run = read_json(run_dir / "metrics.json")
    identity = read_json(run_dir / "identity.json")
    require(
        not run["pilot"] and run["split"] == "test" and run["global_step"] == 615,
        f"{run_dir}: expected a completed 615-step run on the test split.",
    )
    seed = run["training_seed"]
    require(
        seed == identity["seed"] == run["selection_seed"],
        f"{run_dir}: training and selection seeds differ.",
    )

    predictions = pd.read_csv(run_dir / "predictions.csv")
    require(
        len(predictions) == 872 and np.array_equal(predictions.label, test_labels),
        f"{run_dir}: prediction labels differ from the dataset.",
    )
    probabilities = predictions.p_positive
    require(
        probabilities.between(0, 1).all()
        and np.array_equal((probabilities > 0.5).astype(int), predictions.prediction),
        f"{run_dir}: invalid probabilities or inconsistent predictions.",
    )
    predicted_labels = predictions.prediction
    scores = {
        "accuracy": accuracy_score(test_labels, predicted_labels),
        "macro_f1": f1_score(test_labels, predicted_labels, average="macro"),
        "positive_f1": f1_score(test_labels, predicted_labels),
    }
    for name, value in scores.items():
        require(abs(value - run["metrics"][name]) < 1e-12, f"{run_dir}: {name} has changed.")

    method = run["name"]
    selection_path = selections_dir / f"{method}__s{seed}.json"
    selection = read_json(selection_path)
    selection_sha = selection.pop("sha256")
    require(
        digest(selection) == selection_sha == run["selection_sha256"] == identity["selection_sha256"],
        f"{selection_path}: selection does not match the recorded run.",
    )
    indices = selection["indices"]
    require(
        len(set(indices)) == len(indices) == 6534 and min(indices) >= 0 and max(indices) < pool_size,
        f"{selection_path}: expected 6,534 distinct pool indices.",
    )
    require(selection["pool_sha256"] == pool_sha, f"{selection_path}: pool hash differs.")

    row = dict(
        part=part,
        name=method,
        seed=seed,
        run_id=run_dir.name,
        **scores,
        seconds=run["last_session_seconds"],
    )
    row["best_val_accuracy"] = max(
        event["eval_accuracy"] for event in run["log_history"] if "eval_accuracy" in event
    )
    for name, mask in masks.items():
        row[f"{name}_n"] = int(mask.sum())
        row[f"{name}_accuracy"] = float(np.mean(predicted_labels[mask] == test_labels[mask]))
        row[f"{name}_complement_accuracy"] = float(
            np.mean(predicted_labels[~mask] == test_labels[~mask])
        )
    return row, set(indices), identity["config"]


def control_method(part, method):
    if part == "part1":
        return "random"
    if part == "part2":
        return "pair_random" if method.startswith("pair_") else "skill_random"
    return "forget_matched_zero" if method.startswith("forget_") else "skill_matched_random_v2"


def summarize_runs(runs, selections):
    summaries = []
    for (part, method), group in runs.groupby(["part", "name"]):
        expected_seeds = FOLLOWUP_SEEDS if part == "part3" else EARLY_SEEDS
        require(sorted(group.seed) == expected_seeds, f"{part}/{method}: unexpected seeds.")
        control = control_method(part, method)
        controls = runs[(runs.part == part) & (runs.name == control)].set_index("seed")
        delta = (group.set_index("seed").accuracy - controls.accuracy) * 100
        margin = t.ppf(0.975, 2) * delta.std() / np.sqrt(3)
        delta_mean = delta.mean()
        summaries.append(dict(
            part=part,
            name=method,
            n=3,
            accuracy_pct=group.accuracy.mean() * 100,
            sd_pp=group.accuracy.std() * 100,
            macro_f1_pct=group.macro_f1.mean() * 100,
            positive_f1_pct=group.positive_f1.mean() * 100,
            baseline=control,
            delta_pp=delta_mean,
            delta_t95_low=delta_mean - margin,
            delta_t95_high=delta_mean + margin,
            negation_pct=group.negation_accuracy.mean() * 100,
            contrast_pct=group.contrast_accuracy.mean() * 100,
            distinct_subsets=len({frozenset(selections[part, method, int(seed)]) for seed in group.seed}),
        ))
    return pd.DataFrame(summaries)


def followup_comparisons(runs, selections):
    followups = runs[runs.part == "part3"].set_index(["name", "seed"])
    records = []
    for method, control in FOLLOWUP_COMPARISONS:
        for seed in FOLLOWUP_SEEDS:
            delta = followups.loc[(method, seed), "accuracy"] - followups.loc[(control, seed), "accuracy"]
            shared = selections["part3", method, seed] & selections["part3", control, seed]
            records.append(dict(
                method=method, baseline=control, seed=seed, delta_pp=100 * delta, shared_rows=len(shared)
            ))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    dataset = load_from_disk(str(args.dataset))
    output = args.results / "analysis"
    output.mkdir(exist_ok=True)
    labels = np.array(dataset["test"]["label"])
    masks = test_slices(pd.Series(dataset["test"]["sentence"]))
    pool_size = len(dataset["pool"])

    rows, selections, configs = [], {}, []
    for part, expected_runs in PARTS.items():
        pool_sha = verify_snapshot(dataset, args.results, part)
        run_files = sorted((args.results / "raw" / part / "runs").glob("*/metrics.json"))
        require(len(run_files) == expected_runs, f"{part}: expected {expected_runs} completed runs.")
        for path in run_files:
            row, indices, config = verify_run(
                path.parent, args.results / "selections" / part, part, labels, masks, pool_sha, pool_size,
            )
            rows.append(row)
            selections[part, row["name"], row["seed"]] = indices
            configs.append(config)

    require(all(config == configs[0] for config in configs), "Training configs differ.")
    runs = pd.DataFrame(rows)
    summary = summarize_runs(runs, selections)
    runs.to_csv(output / "all_runs.csv", index=False)
    summary.to_csv(output / "all_summary.csv", index=False)
    followup_comparisons(runs, selections).to_csv(output / "followup_comparisons.csv", index=False)
    plot_results(summary, output)
    verification = dict(
        runs=len(rows),
        conditions=len(summary),
        seeds_old=EARLY_SEEDS,
        seeds_new=FOLLOWUP_SEEDS,
        test_rows=len(labels),
        test_slices={name: int(mask.sum()) for name, mask in masks.items()},
        metrics_recomputed=["accuracy", "macro_f1", "positive_f1"],
        config=configs[0],
        notes="SD is not a confidence interval. Paired t intervals are exploratory, unadjusted, fixed-test and n=3.",
    )
    (output / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    fields = ["name", "accuracy_pct", "sd_pp", "macro_f1_pct", "negation_pct", "contrast_pct"]
    print(summary.loc[summary.part == "part3", fields].to_string(index=False))
    print("Validated", len(rows), "runs; tables and figures:", output)


if __name__ == "__main__":
    main()
