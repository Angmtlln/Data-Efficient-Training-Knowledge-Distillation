"""Summarize the preregistered selection × optimizer interaction from saved predictions."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

import numpy as np
from scipy.stats import t

SEEDS = (1709, 1811, 1901, 2003, 2111)
SPLITS = ('glue', 'sst', 'sst_clean')
METHODS = ('adamw', 'late_sam')
SELECTIONS = ('root', 'random')


def score(labels, predictions, probability):
    n = len(labels)
    if n == 0:
        raise ValueError('Empty evaluation split')
    f1 = []
    for value in (0, 1):
        actual, predicted = labels == value, predictions == value
        denominator = int(actual.sum() + predicted.sum())
        f1.append(2 * int((actual & predicted).sum()) / denominator if denominator else 0.0)
    return {'n': n, 'correct': int((labels == predictions).sum()),
            'accuracy': float((labels == predictions).mean()), 'macro_f1': mean(f1),
            'brier': float(np.mean((probability.astype(float) - labels) ** 2))}


def interval(values):
    center = mean(values)
    half = float(t.ppf(.975, len(values) - 1) * stdev(values) / math.sqrt(len(values)))
    return {'per_seed': values, 'mean': center, 'sd': stdev(values),
            'ci95_low': center - half, 'ci95_high': center + half}


def calculate(rows):
    by_key = {(r['selection'], r['optimizer'], r['seed'], r['split']): r for r in rows}
    expected = {(selection, method, seed, split) for selection in SELECTIONS for method in METHODS
                for seed in SEEDS for split in SPLITS}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError('Missing or duplicated evaluation results')
    cells, effects = [], []
    for split in SPLITS:
        for metric in ('accuracy', 'macro_f1', 'brier'):
            for selection in SELECTIONS:
                for method in METHODS:
                    values = [by_key[selection, method, seed, split][metric] for seed in SEEDS]
                    cells.append({'split': split, 'metric': metric, 'selection': selection,
                                  'optimizer': method, **interval(values)})
            root_delta = [by_key['root', 'late_sam', seed, split][metric]
                          - by_key['root', 'adamw', seed, split][metric] for seed in SEEDS]
            random_delta = [by_key['random', 'late_sam', seed, split][metric]
                            - by_key['random', 'adamw', seed, split][metric] for seed in SEEDS]
            interaction = [random - root for random, root in zip(random_delta, root_delta)]
            for name, values in [('sam_minus_adamw_root', root_delta),
                                 ('sam_minus_adamw_random', random_delta),
                                 ('interaction_random_minus_root', interaction)]:
                effects.append({'split': split, 'metric': metric, 'effect': name, **interval(values)})
    return {'seeds': SEEDS, 'primary_outcome': 'glue accuracy interaction_random_minus_root',
            'secondary_outcomes': ['glue macro_f1', 'sst accuracy and macro_f1',
                                   'sst_clean accuracy and macro_f1', 'brier (exploratory)'],
            'interaction_definition': '(SAM - AdamW) on random selection minus (SAM - AdamW) on root selection',
            'interval_method': 'two-sided paired t interval across five fixed-seed effects, 4 degrees of freedom',
            'per_seed': rows, 'cells': cells, 'effects': effects}


def report(summary):
    lines = ['# Отбор данных × SAM', '',
             'Пять сидов; в каждой паре AdamW и SAM имеют общее состояние после второй эпохи '
             'и одинаковый порядок примеров в третьей. SAM применяется только в третьей эпохе.', '',
             'Основная величина — разница эффектов: (SAM − AdamW) на случайной выборке '
             'минус (SAM − AdamW) на выборке целых предложений. Положительное значение '
             'accuracy означает больший прирост от SAM на случайной выборке.', '',
             '| Сплит | Отбор | Оптимизатор | Accuracy ± SD, % | Macro-F1 ± SD, % | Brier |',
             '|---|---|---|---:|---:|---:|']
    index = {(r['split'], r['selection'], r['optimizer'], r['metric']): r for r in summary['cells']}
    names = {'glue': 'GLUE validation', 'sst': 'Open SST test', 'sst_clean': 'Open SST test, общая чистая маска',
             'root': 'Целые предложения', 'random': 'Случайный с балансом классов',
             'adamw': 'AdamW', 'late_sam': 'SAM в третьей эпохе'}
    for split in SPLITS:
        for selection in SELECTIONS:
            for method in METHODS:
                a = index[split, selection, method, 'accuracy']
                f = index[split, selection, method, 'macro_f1']
                b = index[split, selection, method, 'brier']
                lines.append(f"| {names[split]} | {names[selection]} | {names[method]} | "
                             f"{100*a['mean']:.2f} ± {100*a['sd']:.2f} | "
                             f"{100*f['mean']:.2f} ± {100*f['sd']:.2f} | {b['mean']:.4f} |")
    lines += ['', '## Парные эффекты и взаимодействие', '',
              '| Сплит | Метрика | Эффект | По сидам | Среднее | 95% t-интервал |',
              '|---|---|---|---|---:|---|']
    for row in summary['effects']:
        scale = 1 if row['metric'] == 'brier' else 100
        unit = '' if row['metric'] == 'brier' else ' п.п.'
        per_seed = ', '.join(f'{scale*x:+.3f}' for x in row['per_seed'])
        lines.append(f"| {names[row['split']]} | {row['metric']} | {row['effect']} | {per_seed} | "
                     f"{scale*row['mean']:+.3f}{unit} | "
                     f"[{scale*row['ci95_low']:+.3f}, {scale*row['ci95_high']:+.3f}]{unit} |")
    lines += ['', 'Интервалы отражают разброс между пятью парными сидами при фиксированных '
              'тестовых строках; они не учитывают неопределённость выборки тестовых примеров. '
              'Для очищенного SST одна и та же маска построена по объединению всех обучающих выборок. '
              'Brier меньше — лучше. Результаты по вторичным метрикам носят исследовательский характер.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--sst-test', required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    subprocess.run([sys.executable, str(repo / 'experiments/23_selection_sam/evaluate.py'),
                    '--repo', str(repo), '--sst-test', str(args.sst_test), '--verify-only'], check=True)
    evaluation = repo / 'results/selection_sam/evaluation'
    rows = []
    for seed in SEEDS:
        for selection in SELECTIONS:
            for method in METHODS:
                with np.load(evaluation / f'{selection}_{method}__s{seed}.npz', allow_pickle=False) as archive:
                    for split in SPLITS:
                        prefix = 'sst' if split == 'sst_clean' else split
                        labels = archive[f'{prefix}_labels']
                        prediction = archive[f'{prefix}_prediction']
                        probability = archive[f'{prefix}_p_positive']
                        if split == 'sst_clean':
                            clean = archive['sst_clean']
                            labels, prediction, probability = labels[clean], prediction[clean], probability[clean]
                        rows.append({'seed': seed, 'selection': selection, 'optimizer': method,
                                     'split': split, **score(labels, prediction, probability)})
    summary = calculate(rows)
    target = repo / 'results/selection_sam'
    for name, content in [('summary.json', json.dumps(summary, ensure_ascii=False, indent=2) + '\n'),
                          ('TABLES.md', report(summary))]:
        temporary = target / (name + '.tmp')
        temporary.write_text(content, encoding='utf-8')
        temporary.replace(target / name)


if __name__ == '__main__':
    main()
