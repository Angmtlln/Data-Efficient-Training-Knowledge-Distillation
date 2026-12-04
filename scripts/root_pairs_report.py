"""Verify the twelve root/phrase runs and rebuild their tables and figures."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "root_pairs"
METHODS = {
    "roots": ("Целые предложения", "#61778a"),
    "mixed_independent": ("+ подфразы, обычное обучение", "#14876b"),
    "mixed_paired": ("+ подфразы, пары в батче", "#d59931"),
    "mixed_rank": ("+ подфразы, парная ошибка", "#ae5979"),
}
COMPARISONS = [
    ("mixed_independent", "roots"),
    ("mixed_paired", "mixed_independent"),
    ("mixed_rank", "mixed_paired"),
    ("mixed_rank", "roots"),
]


def load_runs(output):
    rows, history, epochs = [], [], []
    predictions, selections = {}, {}
    for metrics_path in sorted((output / "runs").glob("*/metrics.json")):
        record = json.loads(metrics_path.read_text(encoding="utf-8"))
        run_dir = metrics_path.parent
        predicted = pd.read_csv(run_dir / "predictions.csv")
        selected = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
        if len(predicted) != 872 or record["global_step"] != 615 or record["split"] != "test" or record["pilot"]:
            raise ValueError(f"{run_dir}: expected a completed 615-step run with 872 predictions.")
        if len(selected["indices"]) != 6534 or len(set(selected["indices"])) != 6534:
            raise ValueError(f"{run_dir}: expected 6,534 distinct selected examples.")

        accuracy = accuracy_score(predicted.label, predicted.prediction)
        macro_f1 = f1_score(predicted.label, predicted.prediction, average="macro")
        metrics = record["metrics"]
        if not (np.isclose(accuracy, metrics["accuracy"]) and np.isclose(macro_f1, metrics["macro_f1"])):
            raise ValueError(f"{run_dir}: predictions do not match the recorded accuracy and F1.")
        method, seed = record["name"], record["training_seed"]
        if (method, seed) in predictions:
            raise ValueError(f"{run_dir}: duplicate run for {method}, seed {seed}.")
        predictions[method, seed] = predicted
        selections[method, seed] = selected
        rows.append(dict(
            method=method, seed=seed, accuracy=accuracy, macro_f1=macro_f1,
            correct=int((predicted.label == predicted.prediction).sum()),
        ))
        for event in record["log_history"]:
            history.append(dict(method=method, seed=seed, **event))
            if "eval_accuracy" in event:
                epochs.append(dict(
                    method=method, seed=seed, epoch=event["epoch"], step=event["step"],
                    accuracy=event["eval_accuracy"], loss=event["eval_loss"],
                ))
    if len(rows) != 12:
        raise ValueError(f"Expected 12 runs, found {len(rows)}.")
    return pd.DataFrame(rows), pd.DataFrame(history), pd.DataFrame(epochs), predictions, selections


def compare_runs(seeds, predictions, selections):
    rows = []
    mixture_methods = list(METHODS)[1:]
    for seed in sorted(seeds):
        roots = predictions["roots", seed]
        mixture = selections["mixed_independent", seed]
        for method in mixture_methods:
            selection = selections[method, seed]
            if not np.array_equal(predictions[method, seed].label, roots.label):
                raise ValueError(f"{method}, seed {seed}: test labels differ from roots.")
            if selection["indices"] != mixture["indices"] or selection["pairs"] != mixture["pairs"]:
                raise ValueError(f"{method}, seed {seed}: mixture selection differs.")
        shared = set(selections["roots", seed]["indices"]) & set(mixture["indices"])
        if len(shared) != 6423:
            raise ValueError(f"Seed {seed}: expected 6,423 examples shared with roots.")

        for method, control in COMPARISONS:
            run, baseline = predictions[method, seed], predictions[control, seed]
            correct = run.prediction == run.label
            baseline_correct = baseline.prediction == baseline.label
            rows.append(dict(
                method=method, control=control, seed=seed,
                delta_pp=100 * (correct.mean() - baseline_correct.mean()),
                new_correct=int((correct & ~baseline_correct).sum()),
                new_errors=int((~correct & baseline_correct).sum()),
            ))
    return pd.DataFrame(rows)


def plot_accuracy(runs, output):
    fig, axis = plt.subplots(figsize=(9, 4.2))
    for position, (method, (_, color)) in enumerate(METHODS.items()):
        values = runs[runs.method == method].accuracy * 100
        axis.scatter(values, [position - 0.12, position, position + 0.12], color=color, s=45, zorder=3)
        axis.scatter([values.mean()], [position], color=color, marker="D", s=80, zorder=4)
        axis.text(95.1, position, f"{values.mean():.2f}%", va="center", fontweight="bold", color=color)
    axis.set_yticks(range(4), [name for name, _ in METHODS.values()])
    axis.invert_yaxis()
    axis.set_xlim(93.1, 95.65)
    axis.set_xlabel("Accuracy на GLUE validation, %")
    axis.grid(axis="x", alpha=0.18)
    axis.set_title("Точки — три запуска, ромб — среднее", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(output / "accuracy.png", dpi=180)
    plt.close(fig)


def plot_paired_gains(comparisons, output):
    fig, axis = plt.subplots(figsize=(7, 4))
    gains = comparisons[(comparisons.method == "mixed_independent") & (comparisons.control == "roots")]
    axis.bar(gains.seed.astype(str), gains.delta_pp, color="#14876b", width=0.55)
    for position, run in enumerate(gains.itertuples()):
        answers = run.new_correct - run.new_errors
        axis.text(position, run.delta_pp + 0.025, f"+{run.delta_pp:.2f} п.п.\n+{answers} ответа",
                  ha="center", fontsize=11)
    axis.set_ylim(0, 1.15)
    axis.set_ylabel("Прирост accuracy, п.п.")
    axis.set_xlabel("Seed")
    axis.set_title("Добавление 111 подфраз: плюс в трех запусках", loc="left", fontsize=12)
    axis.grid(axis="y", alpha=0.18)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output / "paired_gains.png", dpi=180)
    plt.close(fig)


def plot_learning(history, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for method, (name, color) in METHODS.items():
        for axis, metric, scale in [(axes[0], "loss", 1), (axes[1], "eval_accuracy", 100)]:
            group = history[history.method == method].dropna(subset=[metric])
            for _, run in group.groupby("seed"):
                axis.plot(run.step, run[metric] * scale, color=color, alpha=0.16, lw=1)
            mean = group.groupby("step")[metric].mean()
            axis.plot(mean.index, mean * scale, color=color, lw=2, label=name)
    axes[0].set_ylabel("Train loss")
    axes[1].set_ylabel("Val accuracy, %")
    for axis in axes:
        axis.set_xlabel("Шаг обучения")
        axis.grid(alpha=0.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=9)
    fig.suptitle("Обучение: средние линии и отдельные запуски", fontsize=12)
    fig.tight_layout(rect=(0, 0.15, 1, 0.95))
    fig.savefig(output / "learning.png", dpi=180)
    plt.close(fig)


def calculate_slices(dataset_path, predictions):
    from datasets import load_from_disk

    dataset = load_from_disk(str(dataset_path))["test"]
    texts, labels = dataset["sentence"], np.array(dataset["label"])
    negation = re.compile(r"\b(?:not|never|no|neither|nor)\b|n't")
    contrast = re.compile(r"\b(?:but|although|though|however|yet|despite)\b")
    masks = {
        "Все": np.ones(len(texts), dtype=bool),
        "Маркеры отрицания": np.array([bool(negation.search(text.lower())) for text in texts]),
        "Маркеры противопоставления": np.array([bool(contrast.search(text.lower())) for text in texts]),
    }
    rows = []
    for (method, seed), prediction in predictions.items():
        if not np.array_equal(labels, prediction.label):
            raise ValueError(f"{method}, seed {seed}: cannot align prediction labels to the text snapshot.")
        for name, mask in masks.items():
            rows.append(dict(
                method=method, seed=seed, slice=name, n=int(mask.sum()),
                accuracy=float((prediction.label[mask] == prediction.prediction[mask]).mean()),
            ))
    return pd.DataFrame(rows)


def main():
    runs, history, epochs, predictions, selections = load_runs(OUTPUT)
    comparisons = compare_runs(runs.seed.unique(), predictions, selections)
    summary = runs.groupby("method").agg(
        accuracy=("accuracy", "mean"), sd=("accuracy", "std"), macro_f1=("macro_f1", "mean")
    ).reindex(list(METHODS))
    runs.to_csv(OUTPUT / "runs.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv")
    comparisons.to_csv(OUTPUT / "comparisons.csv", index=False)
    epochs.to_csv(OUTPUT / "epochs.csv", index=False)

    figures = OUTPUT / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    plot_accuracy(runs, figures)
    plot_paired_gains(comparisons, figures)
    plot_learning(history, figures)
    dataset_path = ROOT / "experiments" / "06_root_pair_training" / "data" / "sst2"
    if dataset_path.exists():
        calculate_slices(dataset_path, predictions).to_csv(OUTPUT / "slices.csv", index=False)
    print("Verified 12 full runs, identical mixture subsets, predictions, metrics; rebuilt 3 figures")


if __name__ == "__main__":
    main()
