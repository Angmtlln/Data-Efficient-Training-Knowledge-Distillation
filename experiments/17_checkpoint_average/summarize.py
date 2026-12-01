"""Summarize the frozen GLUE and open SST comparisons after all evaluations."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / 'results/checkpoint_average'
METHODS = {
    'roots': 'Целые предложения',
    'mixed_independent': 'Контрастные подфразы',
    'roots_average': 'Усреднение на целых предложениях',
    'mixed_average': 'Усреднение на контрастных подфразах',
    'mixed_modernbert': 'Подфразы и настройки из статьи',
}
SPLITS = {'glue': 'GLUE validation', 'sst': 'Открытый SST test', 'sst_clean': 'Очищенный SST test'}
COMPARISONS = [
    ('mixed_average', 'mixed_independent'),
    ('roots_average', 'roots'),
    ('mixed_modernbert', 'mixed_independent'),
    ('mixed_independent', 'roots'),
]


def read_scores(seeds):
    grouped = {method: {split: [] for split in SPLITS} for method in METHODS}
    rows = []
    sizes = {'glue': 872, 'sst': 1821}
    for method in METHODS:
        for seed in seeds:
            path = RESULTS / 'evaluation' / f'{method}__s{seed}.json'
            data = json.loads(path.read_text(encoding='utf-8'))
            if (data['method'], data['seed']) != (method, seed):
                raise ValueError(f'Method or seed differs: {path}')
            for split in SPLITS:
                score = data['scores'][split]
                n, correct, accuracy, macro_f1 = (score[k] for k in ('n', 'correct', 'accuracy', 'macro_f1'))
                if (sizes.setdefault(split, n) != n or not 0 <= correct <= n
                        or abs(correct / n - accuracy) > 1e-10 or not 0 <= macro_f1 <= 1):
                    raise ValueError(f'Invalid scores: {path} / {split}')
                row = dict(method=method, seed=seed, split=split, n=n, correct=correct,
                           accuracy=accuracy, macro_f1=macro_f1)
                grouped[method][split].append(row)
                rows.append(row)
    return grouped, rows, sizes


def paired_deltas(grouped, method, baseline, split):
    return [100 * (a['correct'] - b['correct']) / a['n']
            for a, b in zip(grouped[method][split], grouped[baseline][split])]


def decimal(value, signed=False, digits=2):
    return (f'{value:+.{digits}f}' if signed else f'{value:.{digits}f}').replace('.', ',')


def write_csv(name, rows):
    with (RESULTS / name).open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    seeds = plan['seeds']
    grouped, rows, sizes = read_scores(seeds)
    write_csv('runs.csv', rows)
    reference = mean(plan['reference']['correct']) / plan['reference']['n']
    report = [
        '# Дообучение ModernBERT на точных выборках Сони',
        '',
        f'Исторический ориентир — **{decimal(100 * reference, digits=4)}%** в среднем на GLUE. '
        f'В каждой локальной траектории использовано {plan["budget"]:,} уникальных текстов. '
        f'Сиды — {", ".join(map(str, seeds))}.',
        '',
        '| Вариант | GLUE accuracy, % | GLUE macro-F1, % | SST test accuracy, % | SST test macro-F1, % | Очищенный SST accuracy, % |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    baseline_table = []
    for method, name in METHODS.items():
        scores = grouped[method]
        accuracies = {split: [100 * row['accuracy'] for row in scores[split]] for split in SPLITS}
        macro = {split: mean(100 * row['macro_f1'] for row in scores[split]) for split in SPLITS}
        cells = {split: f'{decimal(mean(values))} ± {decimal(stdev(values))}'
                 for split, values in accuracies.items()}
        report.append(f'| {name} | {cells["glue"]} | {decimal(macro["glue"])} | '
                      f'{cells["sst"]} | {decimal(macro["sst"])} | {cells["sst_clean"]} |')
        for split, values in accuracies.items():
            baseline_table.append(dict(method=method, split=split, n=sizes[split], mean_accuracy_pct=mean(values),
                                       sd_accuracy_pct=stdev(values), mean_macro_f1_pct=macro[split]))
    write_csv('summary.csv', baseline_table)
    report.extend([
        '',
        f'После очистки осталось {sizes["sst_clean"]} из {sizes["sst"]} строк SST test. '
        'Для accuracy указаны среднее и стандартное отклонение между сидами.',
        '',
        '## Парные разницы accuracy, п.п.',
        '',
        '| Вариант | Контроль | Сплит | По сидам | Среднее | 95% интервал |',
        '|---|---|---|---|---:|---|',
    ])
    paired = []
    t_95 = t.ppf(.975, len(seeds) - 1)
    for method, baseline in COMPARISONS:
        for split, split_name in SPLITS.items():
            delta = paired_deltas(grouped, method, baseline, split)
            avg = mean(delta)
            radius = float(t_95 * stdev(delta) / len(delta) ** .5)
            low, high = avg - radius, avg + radius
            values = ', '.join(decimal(d, signed=True) for d in delta)
            report.append(f'| {METHODS[method]} | {METHODS[baseline]} | {split_name} | {values} | '
                          f'{decimal(avg, signed=True)} | [{decimal(low, signed=True)}, {decimal(high, signed=True)}] |')
            paired.append(dict(method=method, baseline=baseline, split=split, mean_delta_pp=avg,
                               ci95_low_pp=low, ci95_high_pp=high,
                               **{f'delta_s{seed}_pp': value for seed, value in zip(seeds, delta)}))
    write_csv('paired.csv', paired)
    report.extend([
        '',
        'Интервалы рассчитаны по трём парным разницам между запусками. '
        'Отдельные прогнозы по строкам сохранены в каталоге `evaluation`.',
        '',
        '[Зафиксированный протокол](../../experiments/17_checkpoint_average/PROTOCOL.md) · '
        '[Исходные запуски Сони](https://github.com/Angmtlln/Data-Efficient-Training-Knowledge-Distillation/blob/9d77d3a/results/root_pairs/REPORT.md)',
    ])
    (RESULTS / 'TABLES.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
