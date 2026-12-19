"""Build the legacy report and method cards from the verified result tables."""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUP_TABLES = [
    (
        "{{TABLE_PART1}}", "part1",
        ["random", "heldout_forgetting", "dedup_exact", "lexical_diversity", "rare_words"],
        "random", None, "Сравнение со случайным отбором первой серии.",
    ),
    (
        "{{TABLE_SKILLS}}", "part2",
        ["skill_random", "negation_keyword", "contrast_keyword", "negation_embedding",
         "contrast_embedding", "negation_gradient", "contrast_gradient",
         "negation_randomref_gradient", "contrast_randomref_gradient"],
        "skill_random", None, "Сравнение со случайным отбором из тех же доступных строк.",
    ),
    (
        "{{TABLE_PAIRS}}", "part2",
        ["pair_random", "pair_matched_random", "pair_pairs", "pair_broken_pairs"],
        "pair_random", None, "Сравнение с обычным случайным набором парной серии.",
    ),
    (
        "{{TABLE_FORGET_DOSES}}", "part3",
        ["forget_random", "forget_matched_zero", "forget_dose05", "forget_dose10", "forget_all"],
        "forget_random", "forget_matched_zero", "",
    ),
    (
        "{{TABLE_REPAIRS}}", "part3",
        ["skill_matched_random_v2", "grad_raw_mix25", "grad_nobias_mix25",
         "grad_randomref_nobias_mix25", "neg_embedding_mix25"],
        "skill_matched_random_v2", None, "Сравнение со случайным набором того же состава.",
    ),
]
PART_TITLES = [
    ("part1", "Простые способы"), ("part2", "Языковые группы и пары"),
    ("part3", "Проверка исправлений"),
]


def clean(text):
    text = text.replace("ё", "е").replace("Ё", "Е")
    return "\n".join(line.rstrip() for line in text.split("\n"))


def table(frame):
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "|".join(["---"] * len(frame.columns)) + "|"
    rows = [
        "| " + " | ".join(str(value).replace("|", "/") for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows, ""])


def method_link(part, name, methods):
    return f'[{methods[name]["title"]}](results/methods/{part}_{name}.md)'


def comparison_table(summary, methods, part, names, baseline, second_baseline):
    strategy_scores = summary[summary.part == part].set_index("name")
    selected = strategy_scores.loc[names]
    baseline_accuracy = strategy_scores.loc[baseline, "accuracy_pct"]
    differences = [
        "—" if name == baseline else f'{selected.loc[name, "accuracy_pct"] - baseline_accuracy:+.2f}'
        for name in names
    ]
    column = "К обычной случайной, п.п." if second_baseline else "Разница, п.п."
    columns = {
        "Как выбирали данные": [method_link(part, name, methods) for name in names],
        "Верных ответов, %": [f"{value:.2f}" for value in selected.accuracy_pct],
        "Разброс, п.п.": [f"{value:.2f}" for value in selected.sd_pp],
        column: differences,
    }
    if second_baseline:
        second_accuracy = strategy_scores.loc[second_baseline, "accuracy_pct"]
        columns["К набору без нестабильных, п.п."] = [
            "—" if name == second_baseline else f'{selected.loc[name, "accuracy_pct"] - second_accuracy:+.2f}'
            for name in names
        ]
    return table(pd.DataFrame(columns))


def method_card(result, method_runs, info, family, sources, baseline_title, random_accuracy):
    performance = pd.DataFrame({
        "Показатель": [
            "Верных ответов (accuracy)", "F1, среднее двух классов", "F1 положительного класса",
            "Верных на фразах с отрицанием, 164 строки", "Верных на фразах с противопоставлением, 121 строка",
        ],
        "Среднее, %": [
            f"{value:.2f}" for value in (
                result.accuracy_pct, result.macro_f1_pct, result.positive_f1_pct,
                result.negation_pct, result.contrast_pct,
            )
        ],
    })
    run_table = method_runs[["seed", "accuracy", "macro_f1", "negation_accuracy", "contrast_accuracy"]].copy()
    for column in run_table.columns[1:]:
        run_table[column] = run_table[column].map(lambda value: f"{100 * value:.2f}")
    run_table.columns = [
        "Номер запуска", "Верных ответов, %", "F1 двух классов, %", "На отрицаниях, %", "На противопоставлениях, %",
    ]

    if result.baseline == result.name:
        comparison = "Это контрольный вариант: с ним сравниваются другие способы отбора в той же группе."
    else:
        comparison = (
            f"Сравнение: **{baseline_title.lower()}**. Разница средней точности: **{result.delta_pp:+.2f} п.п.**."
        )
    if result.part == "part3" and result.name.startswith("forget_") and result.name != "forget_random":
        comparison += (
            f" Относительно обычной случайной выборки: **{result.accuracy_pct - random_accuracy:+.2f} п.п.**"
            " Это другое сравнение."
        )
    refs = "\n".join(f'- [{sources[key]["short"]}]({sources[key]["url"]}).' for key in family["sources"])
    refs = refs or "Это контрольное условие для сравнения методов."
    card = f'''# {info['title']}

**Результат: {result.accuracy_pct:.2f}% верных ответов, разброс {result.sd_pp:.2f} п.п.**

{info['meaning']}

## Идея и реализация

{info['why']}

{info['how']}

## Метрики и сравнение

{comparison}

{table(performance)}
## Сравнение со статьями

{family['paper']}

{family['comparison']}

{refs}

Полные названия и проверенные места статей — в [списке источников](../../docs/SOURCES.md).

## Вывод

{info['next']}

Вывод основан на трех запусках. При одновременном изменении нескольких условий оценивается их совместный эффект.

## Каждый запуск

{table(run_table)}
Разброс в начале карточки — стандартное отклонение. Различных наборов текстов: {result.distinct_subsets}. Если набор один, между запусками менялось только обучение. Группы отрицаний и противопоставлений выделены по словам, без независимой проверки смысла.

## Где проверить числа

Имя в коде: `{result.name}`. Серия: `{result.part}`. Полная таблица всех метрик, включая F1 положительного класса и внутреннюю проверку, — [all_runs.csv](../analysis/all_runs.csv).

'''

    for run in method_runs.itertuples():
        link = f"../raw/{result.part}/runs/{run.run_id}"
        card += (
            f"- Запуск {run.seed}: [метрики]({link}/metrics.json), [ответы модели]({link}/predictions.csv), "
            f"[параметры]({link}/identity.json).\n"
        )
    return clean(card)


def method_index(summary, methods):
    sections = ["## Карточки методов"]
    for part, title in PART_TITLES:
        links = [
            "- " + method_link(part, name, methods)
            for name in summary[summary.part == part].name
            if not (part == "part3" and name.startswith("forget_"))
        ]
        sections.extend([f"### {title}", "\n" + "\n".join(links) + "\n"])
    return "\n\n".join(sections)


def selection_examples(path, methods):
    examples = pd.read_csv(path)
    rows = []
    for method in ("random", "lexical_diversity", "rare_words"):
        for label in (0, 1):
            matches = examples[(examples.method == method) & (examples.label == label)]
            example = matches.sort_values("pool_index").iloc[0]
            rows.append({
                "Метод": methods[method]["title"], "Фраза SST-2": example.text.strip(),
                "Метка": "положительная" if label else "отрицательная", "Слов": int(example.words),
            })
    return table(pd.DataFrame(rows))


def training_table(path, methods):
    epochs = pd.read_csv(path)
    rows = []
    for part, method in (
        ("part1", "random"), ("part1", "heldout_forgetting"), ("part1", "rare_words"),
        ("part2", "skill_random"), ("part2", "negation_gradient"), ("part2", "contrast_gradient"),
    ):
        group = epochs[(epochs.part == part) & (epochs.name == method)]
        rows.append({
            "Метод": method_link(part, method, methods),
            "Val после 1 эпохи, %": f"{group.val_epoch1_pct.mean():.2f}",
            "Val после 3 эпох, %": f"{group.val_epoch3_pct.mean():.2f}",
            "Test выбранных весов, %": f"{group.test_accuracy_pct.mean():.2f}",
        })
    return table(pd.DataFrame(rows))


def source_notes(sources):
    sections = [
        "# Статьи и связь с моими опытами\n",
        "Проверено по arXiv 18 ноября 2026. Для трех ключевых сравнений прочитан полный текст; "
        "для остальных — аннотация. Ниже указан объем проверки. Числа относятся к условиям авторов. "
        "Ссылки ведут на первоисточники.\n",
    ]
    for source in sources.values():
        sections.append(
            f'## {source["short"]}\n\n[{source["title"]}]({source["url"]})\n\n'
            f'**Что проверено:** {source["checked"]}.\n\n**Результат статьи.** {source["result"]}\n\n'
            f'**Связь с моим опытом.** {source["difference"]}\n'
        )
    sections.extend([
        "## Модель представлений\n\n"
        "[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) из Sentence Transformers. "
        "Ссылка на Sentence-BERT объясняет общий подход к представлениям предложений.\n",
        "## Собственные правила отбора\n\n"
        "Случайные контроли, средняя редкость слов, доля уникальных слов, "
        "конкретные доли добавок и мои ограничения состава придуманы для этого проекта. \n",
    ])
    return clean("\n".join(sections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "REPORT.md")
    args = parser.parse_args()
    docs = ROOT / "docs"
    methods = json.loads((docs / "methods.json").read_text(encoding="utf-8"))
    families = json.loads((docs / "families.json").read_text(encoding="utf-8"))
    sources = json.loads((docs / "sources.json").read_text(encoding="utf-8"))
    analysis = args.results / "analysis"
    summary = pd.read_csv(analysis / "all_summary.csv")
    runs = pd.read_csv(analysis / "all_runs.csv")
    if set(summary.name) != set(methods):
        raise ValueError("Method descriptions and result rows do not cover the same methods.")

    replacements = {}
    for key, part, names, baseline, second, caption in GROUP_TABLES:
        content = comparison_table(summary, methods, part, names, baseline, second)
        replacements[key] = f"{caption}\n\n{content}" if caption else content
    replacements["{{METHOD_INDEX}}"] = method_index(summary, methods)
    replacements["{{SELECTION_EXAMPLES}}"] = selection_examples(analysis / "selection_examples.csv", methods)
    replacements["{{TRAINING_TABLE}}"] = training_table(analysis / "training_epochs.csv", methods)
    report = (docs / "report_template.md").read_text(encoding="utf-8")
    for marker, content in replacements.items():
        report = report.replace(marker, content)
    if "{{" in report:
        raise ValueError("The report still contains unfilled template markers.")

    cards = args.results / "methods"
    cards.mkdir(exist_ok=True)
    random_accuracy = summary[(summary.part == "part3") & (summary.name == "forget_random")].accuracy_pct.iloc[0]
    for result in summary.itertuples():
        info = methods[result.name]
        group = runs[(runs.part == result.part) & (runs.name == result.name)].sort_values("seed")
        text = method_card(
            result, group, info, families[info["family"]], sources,
            methods[result.baseline]["title"], random_accuracy,
        )
        (cards / f"{result.part}_{result.name}.md").write_text(text, encoding="utf-8")
    args.output.write_text(clean(report).rstrip() + "\n", encoding="utf-8")
    (docs / "SOURCES.md").write_text(source_notes(sources), encoding="utf-8")
    print("Updated report, 28 method cards and source notes")


if __name__ == "__main__":
    main()
