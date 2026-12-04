"""Explain the composition of the saved training subsets in series 01–03."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/enn-report-mpl")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NEGATION = re.compile(r"\b(?:not|never|no)\b|n't")
EARLY_EXAMPLES = {"random", "rare_words", "lexical_diversity", "heldout_forgetting"}
CLASS_STYLES = [
    (0, -0.18, "#497ba4", "Отрицательные отзывы"),
    (1, 0.18, "#c17762", "Положительные отзывы"),
]


def load_pool(dataset_path):
    pool = load_from_disk(str(dataset_path))["pool"]
    texts = list(pool["sentence"])
    labels = np.array(pool["label"])
    snapshot = json.loads((RESULTS / "inputs/part2/snapshot.json").read_text(encoding="utf-8"))
    rows = list(zip(pool["orig_idx"], texts, labels.tolist()))
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(payload).hexdigest() != snapshot["splits"]["pool"]["sha256"]:
        raise ValueError(f"{dataset_path}: pool differs from the saved dataset snapshot.")
    return texts, labels


def describe_selections(texts, labels, lengths):
    with np.load(RESULTS / "inputs/part2/proxy_head.npz", allow_pickle=False) as scores:
        proxy_errors = (scores["probabilities"] >= 0.5) != labels
    has_negation = np.array([bool(NEGATION.search(text.lower())) for text in texts])
    rows, selections, examples = [], {}, []
    for part in ("part1", "part2", "part3"):
        for path in sorted((RESULTS / "selections" / part).glob("*.json")):
            selection = json.loads(path.read_text(encoding="utf-8"))
            indices = np.array(selection["indices"])
            method, seed = selection["name"], selection["selection_seed"]
            selections[part, method, seed] = indices
            selected_lengths = lengths[indices]
            row = dict(
                part=part, name=method, seed=seed, n=len(indices),
                median_words=float(np.median(selected_lengths)),
                mean_words=float(selected_lengths.mean()),
                short_share=float((selected_lengths <= 3).mean()),
                positive_count=int(labels[indices].sum()),
            )
            for label in (0, 1):
                class_indices = indices[labels[indices] == label]
                row[f"proxy_error_label{label}"] = float(proxy_errors[class_indices].mean())
                row[f"negation_label{label}"] = float(has_negation[class_indices].mean())
            rows.append(row)

            if part == "part1" and seed == 17 and method in EARLY_EXAMPLES:
                for label in (0, 1):
                    for index in sorted(indices[labels[indices] == label])[:2]:
                        examples.append(dict(
                            method=method, seed=seed, pool_index=int(index), label=label,
                            text=texts[index], words=int(lengths[index]),
                        ))
    return pd.DataFrame(rows), selections, pd.DataFrame(examples)


def save_figure(figure, path):
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def plot_lengths(lengths, selections, output):
    figure, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    methods = [
        ("random", "Случайный", "#72818d"),
        ("lexical_diversity", "Разнообразие слов", "#328479"),
        ("rare_words", "Редкие слова", "#be6756"),
    ]
    limits = range(1, 31)
    for method, label, color in methods:
        curves = []
        for seed in (17, 42, 101):
            selected_lengths = lengths[selections["part1", method, seed]]
            curves.append([(selected_lengths <= limit).mean() * 100 for limit in limits])
        axis.plot(limits, np.mean(curves, axis=0), label=label, color=color, lw=2.5)
    axis.set(
        xlabel="Длина фразы, слов",
        ylabel="Доля выборки не длиннее этой фразы, %",
        title="Какие длины текстов попали в обучение",
        xlim=(1, 30), ylim=(0, 102),
    )
    axis.grid(alpha=0.15)
    axis.legend(frameon=False, loc="lower right")
    save_figure(figure, output / "selection_lengths.png")


def plot_difficulty(audit, output):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    groups = [
        (
            "part2", ["skill_random", "negation_gradient", "contrast_gradient"],
            ["Случайный", "Градиент:\nотрицания", "Градиент:\nпротивопоставления"], "Исходный отбор",
        ),
        (
            "part3", ["skill_matched_random_v2", "grad_raw_mix25", "grad_nobias_mix25"],
            ["Случайный\nс ограничениями", "Градиент", "Без bias"], "После изменения состава",
        ),
    ]
    for axis, (part, methods, labels, title) in zip(axes, groups):
        means = audit[audit.part == part].groupby("name").mean(numeric_only=True).loc[methods]
        for label, offset, color, class_name in CLASS_STYLES:
            values = means[f"proxy_error_label{label}"] * 100
            bars = axis.bar(np.arange(len(methods)) + offset, values, 0.34, label=class_name, color=color)
            axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        axis.set_xticks(range(len(methods)), labels)
        axis.set(ylim=(0, 114), ylabel="Ошибки маленькой модели, %", title=title)
        axis.grid(axis="y", alpha=0.13)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    save_figure(figure, output / "selection_class_difficulty.png")


def plot_negation(audit, output):
    figure, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    methods = ["skill_random", "negation_keyword", "negation_embedding"]
    means = audit[audit.part == "part2"].groupby("name").mean(numeric_only=True).loc[methods]
    for label, offset, color, class_name in CLASS_STYLES:
        values = means[f"negation_label{label}"] * 100
        bars = axis.bar(np.arange(3) + offset, values, 0.34, color=color, label=class_name)
        axis.bar_label(bars, fmt="%.1f", padding=3)
    axis.set_xticks(range(3), ["Случайный", "По словам", "По сходству"])
    axis.set(
        ylim=(0, 120), yticks=[0, 20, 40, 60, 80, 100],
        ylabel="Фразы с маркером отрицания, %",
        title="Как отбор связывает слово отрицания с меткой",
    )
    axis.legend(frameon=False, fontsize=9, loc="upper left")
    axis.grid(axis="y", alpha=0.13)
    axis.set_axisbelow(True)
    save_figure(figure, output / "selection_negation_labels.png")


def plot_forgetting_mix(output):
    forgetting = pd.read_csv(output / "forgetting_audit.csv")
    figure, axis = plt.subplots(figsize=(8, 3), layout="constrained")
    labels = forgetting.seed.astype(str)
    axis.barh(labels, forgetting.nonzero_selected, color="#328479", label="Был переход к ошибке")
    axis.barh(
        labels, forgetting.zero_selected, left=forgetting.nonzero_selected,
        color="#d9e1e6", label="Нулевая оценка, случайное заполнение",
    )
    for position, row in enumerate(forgetting.itertuples()):
        axis.text(row.nonzero_selected / 2, position, str(row.nonzero_selected),
                  ha="center", va="center", color="white")
        axis.text(row.nonzero_selected + row.zero_selected / 2, position, str(row.zero_selected),
                  ha="center", va="center")
    axis.set(
        xlabel="Число строк в выбранных 6534", ylabel="Запуск",
        title="Нестабильные строки — только небольшая часть выборки",
    )
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    save_figure(figure, output / "selection_forgetting_mix.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    texts, labels = load_pool(args.dataset)
    lengths = np.array([len(text.split()) for text in texts])
    audit, selections, examples = describe_selections(texts, labels, lengths)
    output = RESULTS / "analysis"
    output.mkdir(exist_ok=True)
    audit.to_csv(output / "selection_evidence.csv", index=False)
    examples.to_csv(output / "selection_examples.csv", index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    plot_lengths(lengths, selections, output)
    plot_difficulty(audit, output)
    plot_negation(audit, output)
    plot_forgetting_mix(output)

    pairs = pd.read_csv(RESULTS / "preparation/part2/selected_pairs_s17.csv")
    pairs["size"] = pairs.text_a.str.len() + pairs.text_b.str.len()
    pairs.sort_values(["size", "a"]).head(3).drop(columns="size").to_csv(output / "pair_examples.csv", index=False)
    summary = audit.groupby(["part", "name"]).mean(numeric_only=True).reset_index()
    summary.to_csv(output / "selection_evidence_summary.csv", index=False)
    methods = ["random", "lexical_diversity", "rare_words", "negation_keyword", "negation_embedding",
               "skill_random", "grad_raw_mix25"]
    print(summary[summary.name.isin(methods)].to_string(index=False))
    print("Verified dataset hash; rebuilt", len(audit), "subset audits and four composition figures.")


if __name__ == "__main__":
    main()
