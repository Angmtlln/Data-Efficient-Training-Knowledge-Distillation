"""Verify ten sealed cohorts and summarize the replication separately from the pilot."""

import argparse
from fractions import Fraction
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from evaluate import ARMS, SEEDS, Evaluation, sha256


NAMES = {'adamw': 'AdamW', 'late_sam': 'SAM в третьей эпохе'}
SPLITS = {'glue': 'GLUE validation', 'sst': 'Открытый SST test', 'sst_clean': 'Очищенный SST test'}


def summarize(per_seed, reference):
    baseline = Fraction(sum(reference['correct']), reference['n'] * len(reference['correct']))
    marginal, paired = [], []
    for split in SPLITS:
        counts = {}
        n = per_seed[SEEDS[0]][ARMS[0]][split]['n']
        for arm in ARMS:
            scores = [per_seed[seed][arm][split] for seed in SEEDS]
            if any(row['n'] != n for row in scores):
                raise ValueError(f'Test set cardinality differs across sealed pairs: {split}')
            counts[arm] = [row['correct'] for row in scores]
            rate = Fraction(sum(counts[arm]), n * len(SEEDS))
            entry = {
                'method': arm, 'split': split, 'n': n, 'correct_by_seed': counts[arm],
                'accuracy_pct': float(rate * 100),
                'sd_accuracy_pp': 100 * stdev(row['accuracy'] for row in scores),
                'macro_f1_pct': 100 * mean(row['macro_f1'] for row in scores),
            }
            if split == 'glue':
                entry.update(delta_to_historical_pp=float(100 * (rate - baseline)),
                             exceeds_historical=rate > baseline)
            marginal.append(entry)
        differences = [sam - control for sam, control in zip(counts['late_sam'], counts['adamw'])]
        delta_pp = [100 * value / n for value in differences]
        center = mean(delta_pp)
        radius = float(t.ppf(.975, len(SEEDS) - 1) * stdev(delta_pp) / math.sqrt(len(SEEDS)))
        paired.append({'split': split, 'n': n, 'delta_correct_by_seed': differences,
                       'delta_pp_by_seed': delta_pp, 'mean_delta_pp': center,
                       'ci95_low_pp': center - radius, 'ci95_high_pp': center + radius,
                       'wins_ties_losses': [sum(x > 0 for x in differences),
                                            differences.count(0), sum(x < 0 for x in differences)]})
    return {'seeds': SEEDS, 'historical_glue': {**reference, 'accuracy_pct': float(baseline * 100)},
            'per_seed': per_seed, 'summary': marginal, 'late_sam_minus_adamw': paired}


def num(value, digits=2, signed=False):
    return f'{value:{"+" if signed else ""}.{digits}f}'.replace('.', ',')


def report(summary):
    history = summary['historical_glue']
    count = history['n'] * len(history['correct'])
    lines = [
        '# SAM в третьей эпохе на десяти новых сидах',
        '',
        f'Сиды — {", ".join(map(str, SEEDS))}. В каждой паре модели использовали одни и те же 6 534 текста, '
        'общее состояние после второй эпохи и один порядок батчей в третьей.',
        f'Исторический ориентир Сони — {sum(history["correct"])}/{count} оценок, '
        f'или {num(history["accuracy_pct"], 4)}% на GLUE.',
        '',
        '| Вариант | Сплит | Строк | Правильных по сидам | Accuracy ± SD, % | Macro-F1, % | Δ к ориентиру, п.п. |',
        '|---|---|---:|---|---:|---:|---:|',
    ]
    for row in summary['summary']:
        hits = ', '.join(map(str, row['correct_by_seed']))
        historic = num(row['delta_to_historical_pp'], 4, signed=True) if row['split'] == 'glue' else '—'
        lines.append(f'| {NAMES[row["method"]]} | {SPLITS[row["split"]]} | {row["n"]} | {hits} | '
                     f'{num(row["accuracy_pct"])} ± {num(row["sd_accuracy_pp"])} | '
                     f'{num(row["macro_f1_pct"])} | {historic} |')
    lines.extend([
        '',
        '## Парные разницы accuracy для SAM относительно AdamW',
        '',
        '| Сплит | Дополнительные правильные ответы по сидам | Победы / ничьи / проигрыши | Среднее, п.п. | 95% интервал, п.п. |',
        '|---|---|---|---:|---|',
    ])
    for row in summary['late_sam_minus_adamw']:
        hits = ', '.join(f'{v:+d}' for v in row['delta_correct_by_seed'])
        record = ' / '.join(map(str, row['wins_ties_losses']))
        center, low, high = (num(row[key], signed=True) for key in ('mean_delta_pp', 'ci95_low_pp', 'ci95_high_pp'))
        lines.append(f'| {SPLITS[row["split"]]} | {hits} | {record} | {center} | [{low}, {high}] |')
    lines.extend([
        '',
        'Интервалы рассчитаны по десяти новым парным разницам на фиксированных тестовых строках.',
        '',
        '[Протокол](../../experiments/20_sam_replication/PROTOCOL.md) · '
        '[Первая серия](../late_sam/REPORT.md) · [Метрики по каждому сиду](summary.json) · '
        '[Прогнозы по строкам](evaluation)',
        '',
    ])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    evaluation = Evaluation(parser.parse_args().repo)
    if not all(evaluation.seal_path(seed).is_file() for seed in SEEDS):
        raise SystemExit('Summary requires all ten verified pairs.')
    scores, environment = {}, None
    for seed in SEEDS:
        scores[seed], current = evaluation.verify_seal(seed)
        if environment is not None and current != environment:
            raise ValueError('Replication pairs used different training environments.')
        environment = current
    summary = summarize(scores, evaluation.plan['reference'])
    summary['seal_sha256'] = {seed: sha256(evaluation.seal_path(seed)) for seed in SEEDS}
    evaluation.previous.write_json(evaluation.result / 'summary.json', summary)
    table_path = evaluation.result / 'TABLES.md'
    temporary = table_path.with_suffix('.md.tmp')
    temporary.write_text(report(summary), encoding='utf-8')
    temporary.replace(table_path)


if __name__ == '__main__':
    main()
