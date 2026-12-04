"""Recompute metrics and audits for the first 54 runs from the archived predictions."""

import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import spearmanr, t
from sklearn.metrics import accuracy_score, f1_score


PARTS = ("part1", "part2")
SEEDS = (17, 42, 101)
TEST_SLICES = {
    "negation": r"\b(?:not|never|no)\b|n't",
    "contrast": r"\b(?:but|although|however|yet)\b",
}


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def masks(texts):
    return {
        name: np.array([bool(re.search(pattern, text.lower())) for text in texts])
        for name, pattern in TEST_SLICES.items()
    }


def baseline(part, name):
    if part == "part1":
        return "random"
    return "pair_random" if name.startswith("pair_") else "skill_random"


def verify_snapshot(dataset, specification):
    for split in ("pool", "val", "test"):
        data = dataset[split]
        rows = list(zip(data["orig_idx"], data["sentence"], data["label"]))
        assert digest(rows) == specification["splits"][split]["sha256"], split


def read_run(root, part, metrics_path, test_labels):
    record = json.loads(metrics_path.read_text(encoding="utf-8"))
    predictions = pd.read_csv(metrics_path.parent / "predictions.csv")
    assert not record["pilot"] and record["split"] == "test" and record["global_step"] == 615, metrics_path
    assert len(predictions) == 872 and np.array_equal(predictions.label, test_labels), metrics_path
    probabilities = predictions.p_positive
    assert np.isfinite(probabilities).all() and probabilities.between(0, 1).all(), metrics_path

    predicted_labels = predictions.prediction
    accuracy = accuracy_score(test_labels, predicted_labels)
    macro_f1 = f1_score(test_labels, predicted_labels, average="macro")
    assert abs(accuracy - record["metrics"]["accuracy"]) < 1e-12, metrics_path
    assert abs(macro_f1 - record["metrics"]["macro_f1"]) < 1e-12, metrics_path

    name, selection_seed = record["name"], record["selection_seed"]
    selection_path = root / "selections" / part / f"{name}__s{selection_seed}.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    checksum = selection.pop("sha256")
    assert digest(selection) == checksum == record["selection_sha256"], selection_path
    indices = np.array(selection["indices"])
    assert len(set(indices)) == len(indices) == 6534, selection_path
    return record, predicted_labels, indices, accuracy, macro_f1


def summarize_runs(runs, subsets):
    rows = []
    for (part, name), group in runs.groupby(["part", "name"]):
        assert sorted(group.seed) == list(SEEDS), (part, name)
        control_name = baseline(part, name)
        control = runs[(runs.part == part) & (runs.name == control_name)].set_index("seed")
        delta = (group.set_index("seed").accuracy - control.accuracy) * 100
        interval = t.ppf(0.975, 2) * delta.std(ddof=1) / np.sqrt(3)
        chosen_sets = [subsets[part, name, int(seed)] for seed in group.seed]
        overlaps = [len(left & right) / len(left | right) for left, right in combinations(chosen_sets, 2)]
        rows.append(dict(
            part=part,
            name=name,
            n=3,
            accuracy_pct=group.accuracy.mean() * 100,
            sd_pp=group.accuracy.std() * 100,
            macro_f1_pct=group.macro_f1.mean() * 100,
            positive_f1_pct=group.positive_f1.mean() * 100,
            baseline=control_name,
            delta_pp=delta.mean(),
            delta_s17_pp=delta[17],
            delta_s42_pp=delta[42],
            delta_s101_pp=delta[101],
            delta_t95_low=delta.mean() - interval,
            delta_t95_high=delta.mean() + interval,
            negation_pct=group.negation_accuracy.mean() * 100,
            contrast_pct=group.contrast_accuracy.mean() * 100,
            best_val_pct=group.best_val_accuracy.mean() * 100,
            mean_seconds=group.seconds.mean(),
            distinct_subsets=len({tuple(sorted(indices)) for indices in chosen_sets}),
            mean_seed_jaccard=np.mean(overlaps),
        ))
    return pd.DataFrame(rows)


def compare_pairs(predictions, subsets, test_labels):
    rows = []
    for control in ("pair_random", "pair_matched_random", "pair_broken_pairs"):
        for seed in SEEDS:
            treatment_key = ("part2", "pair_pairs", seed)
            control_key = ("part2", control, seed)
            correct = np.mean(predictions[treatment_key] == test_labels)
            control_correct = np.mean(predictions[control_key] == test_labels)
            chosen, control_chosen = subsets[treatment_key], subsets[control_key]
            rows.append(dict(
                control=control,
                seed=seed,
                delta_pp=100 * (correct - control_correct),
                shared_rows=len(chosen & control_chosen),
                replaced_rows=len(chosen - control_chosen),
            ))
    return pd.DataFrame(rows)


def audit_gradients(root, pool_labels, probabilities, loss, subsets):
    inputs = root / "inputs/part2"
    roles = json.loads((inputs / "skill_roles.json").read_text(encoding="utf-8"))
    eligible = np.array(roles["eligible"])
    residual = probabilities - pool_labels
    correlations, geometry = [], []
    with np.load(inputs / "skill_scores.npz") as scores:
        for name in scores.files:
            if "gradient" not in name:
                continue
            for label in (0, 1):
                indices = eligible[pool_labels[eligible] == label]
                correlations.append(dict(
                    name=name,
                    label=label,
                    spearman_loss=spearmanr(scores[name][indices], loss[indices]).statistic,
                ))

        for role, references in roles["references"].items():
            key = role.replace("_random", "_randomref") + "_gradient"
            projection = scores[key] / residual
            selected = np.array(sorted(subsets["part2", key, 17]))
            row = dict(
                name=key,
                reference_bias_gradient=float(residual[references].mean()),
                projection_min=float(projection[eligible].min()),
                projection_max=float(projection[eligible].max()),
                positive_projection_share=float((projection[eligible] > 0).mean()),
            )
            for label in (0, 1):
                indices = selected[pool_labels[selected] == label]
                row[f"proxy_error_label{label}"] = float(
                    np.mean((probabilities[indices] >= 0.5) != pool_labels[indices])
                )
            geometry.append(row)
    return pd.DataFrame(correlations), pd.DataFrame(geometry), eligible


def save_accuracy_plots(summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for part in PARTS:
        sorted_runs = summary[summary.part == part].sort_values("accuracy_pct")
        colors = ["#3d8c85" if "random" in name else "#597ea7" for name in sorted_runs.name]
        fig, ax = plt.subplots(figsize=(10, max(4, len(sorted_runs) * 0.4)))
        ax.barh(sorted_runs.name, sorted_runs.accuracy_pct, xerr=sorted_runs.sd_pp, color=colors, capsize=3)
        ax.set_xlim(65 if part == "part2" else 85, 97)
        ax.set_xlabel("Test accuracy (%) ± SD across 3 runs")
        fig.tight_layout()
        fig.savefig(output / f"{part}_accuracy.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/enn-analysis-mpl")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/enn-analysis-cache")

    dataset = load_from_disk(str(args.dataset))
    pool_labels = np.array(dataset["pool"]["label"])
    test_labels = np.array(dataset["test"]["label"])
    texts = list(dataset["pool"]["sentence"])
    pool_masks = masks(texts)
    test_masks = masks(list(dataset["test"]["sentence"]))
    lengths = np.array([len(text.split()) for text in texts])
    with np.load(root / "inputs/part2/proxy_head.npz") as proxy:
        probabilities = proxy["probabilities"]
    gold_probability = np.where(pool_labels == 1, probabilities, 1 - probabilities)
    loss = -np.log(np.clip(gold_probability, 1e-12, 1))

    run_rows, audit_rows = [], []
    predictions, subsets = {}, {}
    for part in PARTS:
        spec_path = root / "inputs" / part / "snapshot.json"
        verify_snapshot(dataset, json.loads(spec_path.read_text(encoding="utf-8")))
        for metrics_path in sorted((root / "raw" / part / "runs").glob("*/metrics.json")):
            record, predicted, indices, accuracy, macro_f1 = read_run(root, part, metrics_path, test_labels)
            name, seed = record["name"], record["training_seed"]
            subsets[part, name, seed] = set(indices.tolist())
            predictions[part, name, seed] = predicted.to_numpy()
            validation = (entry["eval_accuracy"] for entry in record["log_history"] if "eval_accuracy" in entry)
            row = dict(
                part=part,
                name=name,
                seed=seed,
                accuracy=accuracy,
                macro_f1=macro_f1,
                positive_f1=record["metrics"]["positive_f1"],
                best_val_accuracy=max(validation),
                seconds=record["last_session_seconds"],
                test_positive_prediction_share=predicted.mean(),
            )
            for label in (0, 1):
                row[f"recall_{label}"] = np.mean(predicted[test_labels == label] == label)
            for skill, mask in test_masks.items():
                row[f"{skill}_n"] = int(mask.sum())
                row[f"{skill}_accuracy"] = float(np.mean(predicted[mask] == test_labels[mask]))
                row[f"{skill}_complement_accuracy"] = float(np.mean(predicted[~mask] == test_labels[~mask]))
            run_rows.append(row)

            audit = dict(
                part=part,
                name=name,
                seed=seed,
                mean_words=lengths[indices].mean(),
                median_words=np.median(lengths[indices]),
                positive_share=pool_labels[indices].mean(),
                proxy_error=np.mean((probabilities[indices] >= 0.5) != pool_labels[indices]),
                proxy_loss=loss[indices].mean(),
                unique_texts=len({texts[index].strip() for index in indices}),
            )
            for skill, mask in pool_masks.items():
                audit[f"{skill}_share"] = mask[indices].mean()
                for label in (0, 1):
                    by_label = indices[pool_labels[indices] == label]
                    audit[f"{skill}_share_label{label}"] = mask[by_label].mean()
            audit_rows.append(audit)

    runs = pd.DataFrame(run_rows)
    assert len(runs) == 54, len(runs)
    runs.to_csv(output / "runs.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(output / "selection_audit.csv", index=False)
    summary = summarize_runs(runs, subsets)
    summary.to_csv(output / "summary.csv", index=False)
    compare_pairs(predictions, subsets, test_labels).to_csv(output / "pair_comparisons.csv", index=False)
    correlations, geometry, eligible = audit_gradients(root, pool_labels, probabilities, loss, subsets)
    correlations.to_csv(output / "gradient_loss_correlations.csv", index=False)
    geometry.to_csv(output / "gradient_geometry.csv", index=False)

    forgetting = []
    for seed in SEEDS:
        with np.load(root / f"inputs/part1/forgetting_s{seed}.npz") as scores:
            values = scores["forgetting"]
        chosen = values[list(subsets["part1", "heldout_forgetting", seed])]
        forgetting.append(dict(
            seed=seed,
            nonzero_pool=int((values > 0).sum()),
            nonzero_selected=int((chosen > 0).sum()),
            zero_selected=int((chosen == 0).sum()),
            max_score=int(values.max()),
        ))
    pd.DataFrame(forgetting).to_csv(output / "forgetting_audit.csv", index=False)

    overlaps = []
    for left, right in (("pool", "val"), ("pool", "test"), ("val", "test")):
        left_texts = {text.strip().lower() for text in dataset[left]["sentence"]}
        overlap = sum(text.strip().lower() in left_texts for text in dataset[right]["sentence"])
        overlaps.append(dict(left=left, right=right, right_exact_text_overlap=overlap))
    checks = dict(
        verified_runs=54,
        pool=len(pool_labels),
        val=len(dataset["val"]),
        test=len(test_labels),
        test_slices={name: int(mask.sum()) for name, mask in test_masks.items()},
        overlap_normalization="strip + lowercase, exact text only; not source-sentence overlap",
        split_text_overlaps=overlaps,
        pool_mean_words=float(lengths.mean()),
        pool_proxy_error=float(np.mean((probabilities >= 0.5) != pool_labels)),
        pool_proxy_loss=float(loss.mean()),
        eligible_proxy_error=float(np.mean((probabilities[eligible] >= 0.5) != pool_labels[eligible])),
        eligible_proxy_loss=float(loss[eligible].mean()),
        val_test_method_spearman=float(spearmanr(summary.best_val_pct, summary.accuracy_pct).statistic),
    )
    (output / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    save_accuracy_plots(summary, output)
    columns = ["part", "name", "accuracy_pct", "sd_pp", "delta_pp", "negation_pct", "contrast_pct", "distinct_subsets"]
    print(summary[columns].to_string(index=False))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
