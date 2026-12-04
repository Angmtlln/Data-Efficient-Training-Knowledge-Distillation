"""Verify predictions, summarize all runs and calculate paired bootstrap intervals."""

import csv
import importlib.util
import json
from pathlib import Path
import statistics

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "results/independent_evaluation"
spec = importlib.util.spec_from_file_location("independent_eval", HERE / "evaluate.py")
evalmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evalmod)

REGIMES = (
    ("dose", evalmod.SEEDS, (0, 62, 111)),
    ("tree", evalmod.SEEDS[:3], (0, 111)),
)
REGIME_NAMES = {"dose": "Стандартная val", "tree": "Val по деревьям"}
DATASET_SECTIONS = (
    ("cad_512", "CAD: полный отзыв до 512 токенов"),
    ("expert_512", "Экспертные пары: полный отзыв до 512 токенов"),
    ("yelp_64", "Yelp: весь тест, первые 64 токена"),
    ("cad_64", "CAD: первые 64 токена"),
    ("expert_64", "Экспертные пары: первые 64 токена"),
    ("yelp_512", "Yelp: 2 000 отзывов, до 512 токенов"),
)
ROW_FIELDS = ("labels", "row_ids", "clean", "truncated", "prior_imdb_overlap")


def close_scores(actual, expected):
    if isinstance(actual, dict):
        return set(actual) == set(expected) and all(close_scores(actual[key], expected[key]) for key in actual)
    if isinstance(actual, (int, float)):
        return abs(actual - expected) < 1e-10
    return actual == expected


def bootstrap(values, seed=314159, draws=2000):
    """Bootstrap source examples, conditional on the fixed fitted models."""
    values = np.asarray(values, dtype=np.float64)
    size = len(values)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 32):
        count = min(32, draws - start)
        indices = rng.integers(0, size, size=(count, size), dtype=np.int32)
        means[start:start + count] = values[indices].mean(axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def read_predictions(path, source, weight_hash, selection_hash, dataset_hash):
    info = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    prediction_path = path / "predictions.npz"
    expected = {
        "checkpoint_sha256": weight_hash,
        "selection_sha256": selection_hash,
        "dataset_sha256": dataset_hash,
        "prediction_sha256": evalmod.previous.file_hash(prediction_path),
    }
    if any(info[key] != value for key, value in expected.items()):
        raise ValueError(f"Evaluation provenance mismatch: {path}")

    with np.load(prediction_path, allow_pickle=False) as archive:
        if any(not np.array_equal(archive[field], source[field]) for field in ROW_FIELDS):
            raise ValueError(f"Prediction rows mismatch: {path}")
        if "pair_visible" in source and not np.array_equal(archive["pair_visible"], source["pair_visible"]):
            raise ValueError(f"Pair visibility mismatch: {path}")
        predicted = archive["prediction"]
        probabilities = archive["p_positive"]

    shape = source["labels"].shape
    if (predicted.shape != shape or probabilities.shape != shape
            or np.any(~np.isfinite(probabilities) | (probabilities < 0) | (probabilities > 1))):
        raise ValueError(f"Invalid prediction shape or probability: {path}")
    if not np.array_equal(predicted, (probabilities >= 0.5).astype(np.uint8)):
        raise ValueError(f"Prediction threshold mismatch: {path}")
    return info, predicted, int((probabilities == 0.5).sum())


def collect_results(manifest, frozen):
    results, rows, tie_count = {}, [], 0
    for job in evalmod.jobs():
        regime, dose, seed = job["regime"], job["dose"], job["seed"]
        run_path = OUT / "runs" / f"{regime}_{dose}__s{seed}"
        weight_hash = evalmod.previous.file_hash(job["checkpoint"] / "model.safetensors")
        if weight_hash != job["expected_weight_sha256"]:
            raise ValueError(f"Model checkpoint changed: {job['checkpoint']}")

        by_dataset = {}
        for name in evalmod.DATASETS:
            source = frozen[name]
            path = run_path / name
            info, predicted, ties = read_predictions(
                path, source, weight_hash, job["selection_sha256"], manifest["datasets"][name]["array_sha256"],
            )
            scores = evalmod.scores(name, source, predicted)
            if not close_scores(scores, info["scores"]):
                raise ValueError(f"Recomputed metric mismatch: {path}")
            by_dataset[name] = {"scores": scores, "pred": predicted}
            tie_count += ties
            rows.append(dict(regime=regime, dose=dose, seed=seed, dataset=name, seconds=info["seconds"], **scores["all"]))
        results[regime, dose, seed] = by_dataset
    return results, rows, tie_count


def report_header(manifest, tie_count):
    lines = [
        "# Независимые человеческие пары и Yelp", "",
        "Проверены все 21 сохранённые модели. Источники, критерии, дооценка длины и ограничения — "
        "`experiments/13_independent_evaluation/PROTOCOL.md`. "
        "Публичные данные новые для проекта, но не гарантированно новые для предобучения.", "",
        "Наборы CAD и expert почти полностью используют одни исходные отзывы; их нельзя складывать как независимые пары. "
        "Сырой текст отзывов не включён в результаты. Средние и SD вычислены по связанным seed.", "",
    ]
    datasets = manifest["datasets"]
    for source in ("cad", "expert"):
        short, full = datasets[f"{source}_64"], datasets[f"{source}_512"]
        diagnostics = manifest["pair_diagnostics"][source]
        pairs = diagnostics["pairs"]
        lines.append(
            f"- {source}: {pairs} пар; у {pairs - short['visible_pairs']} пар входы на 64 токенах одинаковы, "
            f"при 512 — у {pairs - full['visible_pairs']}. "
            f"Чистый срез содержит {diagnostics['clean_pairs']} пар; пересечение с ранее изученной выборкой IMDb "
            f"по точным словам или 8-грамме найдено у {diagnostics['prior_imdb_overlap_pairs']} пар."
        )
    yelp, sample = datasets["yelp_64"], datasets["yelp_512"]
    lines.extend((
        f"- Yelp: {yelp['rows']} отзывов, при 64 токенах обрезаны {yelp['truncated_rows']}; "
        f"при 512 в заранее выбранной подвыборке {sample['rows']} обрезаны {sample['truncated_rows']}. "
        f"Очищенный полный срез: {yelp['clean_rows']} отзывов; возможное пересечение с прежним IMDb по тому же правилу — "
        f"{yelp['prior_imdb_overlap_rows']}.",
        f"- Ровно 0.5 для положительного класса: {tie_count} ответов; предсказание использует правило p ≥ 0.5.", "",
    ))
    return lines


def summarize_dataset(name, title, labels, results):
    pair = name.startswith(("cad_", "expert_"))
    metric = "both_correct" if pair else "accuracy"
    lines = [f"## {title}", ""]
    if pair:
        lines.extend((
            "| Проверка эпохи | Пар в обучении | Исходный accuracy, % | Изменённый accuracy, % | "
            "Оба верны ± SD, % | Оба верны: чистый срез, % |",
            "|---|---:|---:|---:|---:|---:|",
        ))
    else:
        lines.extend((
            "| Проверка эпохи | Пар в обучении | Accuracy ± SD, % | Macro-F1, % | Accuracy: чистый срез, % |",
            "|---|---:|---:|---:|---:|",
        ))

    summary = {}
    for regime, seeds, doses in REGIMES:
        summary[regime] = {}
        for dose in doses:
            scores = [results[regime, dose, seed][name]["scores"] for seed in seeds]
            full = [score["all"] for score in scores]
            filtered = [score["clean_no_prior_imdb_overlap"] for score in scores]
            values = [100 * score[metric] for score in full]
            clean_values = [100 * score[metric] for score in filtered]
            summary[regime][str(dose)] = {
                "values": values,
                "clean_values": clean_values,
                "n": full[0]["n"],
                "clean_n": filtered[0]["n"],
            }
            row_start = f"| {REGIME_NAMES[regime]} | {dose} | "
            accuracy = f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"
            clean_accuracy = statistics.mean(clean_values)
            if pair:
                original = 100 * statistics.mean(score["original_accuracy"] for score in full)
                revised = 100 * statistics.mean(score["revised_accuracy"] for score in full)
                lines.append(f"{row_start}{original:.2f} | {revised:.2f} | {accuracy} | {clean_accuracy:.2f} |")
            else:
                f1 = 100 * statistics.mean(score["macro_f1"] for score in full)
                lines.append(f"{row_start}{accuracy} | {f1:.2f} | {clean_accuracy:.2f} |")

    lines.extend(("", "Парные разницы 111−0 по seed, п.п. (полный набор):"))
    for regime, seeds, _ in REGIMES:
        doses = summary[regime]
        deltas = [left - right for left, right in zip(doses["111"]["values"], doses["0"]["values"])]
        per_item = []
        for seed in seeds:
            treatment = results[regime, 111, seed][name]["pred"] == labels
            control = results[regime, 0, seed][name]["pred"] == labels
            if pair:
                treatment = treatment.reshape(-1, 2).all(axis=1)
                control = control.reshape(-1, 2).all(axis=1)
            per_item.append(treatment.astype(np.float64) - control.astype(np.float64))

        lo, hi = bootstrap(np.mean(per_item, axis=0))
        mean_delta = statistics.mean(deltas)
        doses["delta_111_minus_0"] = {
            "per_seed": deltas,
            "mean": mean_delta,
            "conditional_bootstrap_95": [100 * lo, 100 * hi],
        }
        delta_text = " / ".join(f"{delta:+.2f}" for delta in deltas)
        lines.append(
            f"- {REGIME_NAMES[regime]}: {delta_text}; среднее {mean_delta:+.2f}, "
            f"условный 95% bootstrap [{100 * lo:+.2f}; {100 * hi:+.2f}]."
        )

    doses = summary["dose"]
    deltas = [left - right for left, right in zip(doses["111"]["values"], doses["62"]["values"])]
    mean_delta = statistics.mean(deltas)
    doses["delta_111_minus_62"] = {"per_seed": deltas, "mean": mean_delta}
    delta_text = " / ".join(f"{delta:+.2f}" for delta in deltas)
    lines.extend((
        f"- Стандартная val, 111−62 по seed: {delta_text}; среднее {mean_delta:+.2f} п.п.", "",
        "В столбце «чистый срез» исключены точные совпадения текста по последовательности слов и общие 8-граммы "
        "как с обучением/внутренними проверками, так и с ранее изученной выборкой IMDb; "
        "это приблизительный фильтр, не гарантия независимости.", "",
    ))
    if pair:
        lines.extend((
            "Дополнительно доля пар, где после обрезания входы различаются; "
            "accuracy на таком срезе не доказывает корректность метки всего отзыва для префикса:", "",
            "| Проверка эпохи | Пар в обучении | Пар с видимым отличием | Оба верны на видимых, % |",
            "|---|---:|---:|---:|",
        ))
        for regime, seeds, doses in REGIMES:
            for dose in doses:
                visible = [results[regime, dose, seed][name]["scores"]["visible"] for seed in seeds]
                accuracy = 100 * statistics.mean(score["both_correct"] for score in visible)
                lines.append(f"| {REGIME_NAMES[regime]} | {dose} | {visible[0]['n']} | {accuracy:.2f} |")
        lines.append("")
    return summary, lines


def save_comparison(summaries):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    panels = (
        ("cad_512", "CAD: обе стороны верны"),
        ("expert_512", "Эксперты: обе стороны верны"),
        ("yelp_64", "Yelp: accuracy"),
    )
    doses = (0, 62, 111)
    for ax, (name, title) in zip(axes, panels):
        data = summaries[name]["dose"]
        baselines = data["0"]["values"]
        paired = [
            [data[str(dose)]["values"][index] - baseline for dose in doses]
            for index, baseline in enumerate(baselines)
        ]
        for seed, deltas in zip(evalmod.SEEDS, paired):
            ax.plot(doses, deltas, marker="o", alpha=0.45, label=str(seed))
        means = [statistics.mean(per_seed) for per_seed in zip(*paired)]
        ax.plot(doses, means, color="black", linewidth=2.5, marker="o", label="Среднее")
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.set_xticks(doses)
        ax.set_title(title)
        ax.set_xlabel("Число обучающих пар")
        ax.set_ylabel("Δ к целым предложениям, п.п.")
        ax.grid(alpha=0.2)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    manifest, frozen = evalmod.load_frozen()
    results, rows, tie_count = collect_results(manifest, frozen)
    fields = [
        "regime", "dose", "seed", "dataset", "n", "correct", "accuracy", "macro_f1", "original_accuracy",
        "revised_accuracy", "original_macro_f1", "revised_macro_f1", "both_correct", "flip_rate", "seconds",
    ]
    with (OUT / "per_seed.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = report_header(manifest, tie_count)
    summaries = {}
    for name, title in DATASET_SECTIONS:
        summaries[name], section = summarize_dataset(name, title, frozen[name]["labels"], results)
        lines.extend(section)
    lines.extend((
        "## Ограничения интерпретации", "",
        "Bootstrap фиксирует обученные модели и разметку и пересэмплирует отзывы или пары, "
        "не учитывая неопределённость выбора обучающих пар, подбор гипотез и возможную зависимость отзывов; "
        "это не доверительный интервал общего эффекта метода. "
        "Метки Yelp соответствуют полному отзыву, а при 64 токенах модель часто видит только начало. "
        "У CAD одна пара текстово идентична с разными метками. "
        "Редакции CAD и expert не являются независимыми по исходному отзыву. "
        "Пять или три seed используют один набор обучающих пар, а модель могла видеть публичные данные на этапе предобучения. "
        "Срезы не корректируют множественные сравнения; новый домен и оценка пары с целым отзывом "
        "отличаются от задачи SST-подфраз.", "",
        "![Разницы по новым наборам](comparison.png)", "",
    ))

    save_comparison(summaries)
    summary = {"datasets": summaries, "probability_ties": tie_count}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = "\n".join(lines)
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
