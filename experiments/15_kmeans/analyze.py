"""Verify the saved K-means predictions and summarize paired comparisons."""

import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "kmeans_comparison"
SEEDS = (1103, 1201, 1301, 1401, 1501)
LABELS = {
    "long_random": "Случайные длинные",
    "cluster_random": "Случайные из кластеров",
    "cluster_center": "Ближайшие к центру",
}
REPORT_SPLITS = {
    "sst": "Открытый SST binary test",
    "glue": "GLUE validation",
    "yelp64": "Yelp, 2000 отзывов, 64 токена",
    "yelp512": "Yelp, те же 2000 отзывов, 512 токенов",
}
FIGURE_SPLITS = {
    "sst": "SST test",
    "glue": "GLUE validation",
    "yelp64": "Yelp · 64 токена",
    "yelp512": "Yelp · 512 токенов",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs(results_directory):
    results = {}
    for seed in SEEDS:
        for method in LABELS:
            run_id = f"{method}__ss{seed}__ts{seed}"
            external_dir = results_directory / "external" / run_id
            run = read_json(results_directory / "runs" / run_id / "metrics.json")
            external = read_json(external_dir / "metadata.json")
            selection = read_json(results_directory / "selections" / f"{method}__s{seed}.json")
            if not (external["selection_sha256"] == run["selection_sha256"] == selection["sha256"]):
                raise ValueError(f"{run_id}: selection hash mismatch.")
            if external["prediction_sha256"] != sha256(external_dir / "predictions.npz"):
                raise ValueError(f"{run_id}: saved prediction hash mismatch.")
            results[seed, method] = {
                "glue": run["metrics"],
                **{split: external["scores"][split] for split in ("sst", "yelp64", "yelp512")},
            }
    return results


def paired_summary(runs):
    summary = {}
    for split in REPORT_SPLITS:
        baseline = [100 * runs[seed, "long_random"][split]["accuracy"] for seed in SEEDS]
        summary[split] = {}
        for method in LABELS:
            accuracy = [100 * runs[seed, method][split]["accuracy"] for seed in SEEDS]
            macro_f1 = [100 * runs[seed, method][split]["macro_f1"] for seed in SEEDS]
            summary[split][method] = {
                "values": accuracy,
                "deltas": [score - control for score, control in zip(accuracy, baseline)],
                "macro_f1": macro_f1,
            }
    return summary


def report(summary, results_directory):
    lines = [
        "# Отбор длинных фраз с K-means", "",
        "Пять seed, по 6534 примера, три метода. Одинаковы общий пул и квоты по классу, трём диапазонам длины и признаку полного предложения. Валидация для выбора эпохи отделена по деревьям. Детали — `experiments/15_kmeans/PROTOCOL.md`. Все оценочные наборы ранее использовались в проекте.", "",
    ]
    for split, title in REPORT_SPLITS.items():
        lines.extend([
            f"## {title}", "",
            "| Метод | Accuracy ± SD, % | Macro-F1, % | Δ к случайному, п.п. |",
            "|---|---:|---:|---:|",
        ])
        for method, name in LABELS.items():
            run = summary[split][method]
            lines.append(
                f"| {name} | {mean(run['values']):.2f} ± {stdev(run['values']):.2f} | "
                f"{mean(run['macro_f1']):.2f} | {mean(run['deltas']):+.2f} |"
            )
        lines.append("")
        for method in ("cluster_random", "cluster_center"):
            deltas = " / ".join(f"{delta:+.2f}" for delta in summary[split][method]["deltas"])
            lines.append(f"- {LABELS[method]}, разницы по seed: {deltas} п.п.")
        lines.append("")

    overlap = read_json(results_directory / "overlap_audit.json")["datasets"]
    lines.extend(["## Аудит пересечений", ""])
    for dataset, counts in overlap.items():
        lines.append(
            f"- {dataset}: точных совпадений {len(counts['exact_indices'])}, "
            f"общих 8-грамм {len(counts['ngram_indices'])} из {counts['rows']}."
        )

    audit = read_json(results_directory / "selection_audit.json")
    lines.extend([
        "", "## Ограничения", "",
        f"Для отбора доступны {audit['n_candidates']} длинных фраз, из них {audit['n_roots']} определены как полные предложения. Кластеры для всех seed одинаковы; выбор ближайших к центру примеров тоже одинаков. Повторения не оценивают случайность кластеризации и не разделяют случайность отбора и обучения в случайных вариантах. На одной и той же подвыборке Yelp из 2000 отзывов при 64 токенах обрезаны 1544 отзыва, при 512 — 95. Метки относятся к полному отзыву. Лимит 512 при обучении не использовался. Все результаты на публичных тестах исследовательские. Формирование признаков и отбор используют весь пул и его метки, бюджет 10% относится к обучению ModernBERT.", "",
        "![Разницы по seed](comparison.png)", "",
    ])
    return "\n".join(lines)


def plot_deltas(summary, output):
    figure, axes = plt.subplots(1, 4, figsize=(14, 3.7))
    for axis, (split, title) in zip(axes, FIGURE_SPLITS.items()):
        for position, method in enumerate(("cluster_random", "cluster_center")):
            deltas = summary[split][method]["deltas"]
            axis.scatter([position] * len(deltas), deltas, s=28, alpha=0.6, c="#476b9f")
            axis.scatter([position], [mean(deltas)], marker="_", s=300, c="#b54343", linewidth=2)
        axis.axhline(0, c="grey", lw=1)
        axis.set_xticks([0, 1], ["Случайный\nиз кластера", "Центр\nкластера"])
        axis.set_title(title)
        axis.set_ylabel("Δ к случайному отбору, п.п.")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("K-means и случайный отбор · пять seed", fontsize=14)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    summary = paired_summary(load_runs(RESULTS))
    text = report(summary, RESULTS)
    plot_deltas(summary, RESULTS / "comparison.png")
    (RESULTS / "REPORT.md").write_text(text, encoding="utf-8")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
