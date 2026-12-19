"""Verify saved Late-SAM predictions and report paired differences."""

import argparse
from fractions import Fraction
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from evaluate import METHODS, SEEDS, load_module, read_json, read_plan, sha256


NAMES = {'adamw': 'AdamW', 'late_sam': 'SAM в третьей эпохе'}
SPLITS = {'glue': 'GLUE validation', 'sst': 'Открытый SST test', 'sst_clean': 'Очищенный SST test'}


def binary_score(labels, predicted):
    correct = int((labels == predicted).sum())
    f1 = []
    for label in (0, 1):
        actual = labels == label
        guess = predicted == label
        total = int(actual.sum() + guess.sum())
        if total:
            f1.append(2 * int((actual & guess).sum()) / total)
    return {'n': len(labels), 'correct': correct, 'accuracy': correct / len(labels), 'macro_f1': mean(f1)}


def audit(output, plan_sha, previous):
    directory = output / 'evaluation'
    manifest_path = directory / 'manifest.json'
    manifest = read_json(manifest_path)
    if (manifest['plan_sha256'] != plan_sha or manifest['n_eval'] != {'glue': 872, 'sst': 1821}
            or manifest['selection_provenance_sha256'] != sha256(output / 'selection_provenance.json')):
        raise ValueError('Saved evaluation inputs differ from the frozen plan.')
    manifest_sha = sha256(manifest_path)
    canonical = {}
    rows = []
    for seed in SEEDS:
        for method in METHODS:
            run = f'{method}__s{seed}'
            receipt = output / 'runs' / f'{run}.json'
            record = read_json(receipt)
            path = directory / f'{run}.npz'
            meta = read_json(path.with_suffix('.json'))
            if ((meta['method'], meta['seed'], meta['training_method']) != (method, seed, method)
                    or meta['plan_sha256'] != plan_sha or meta['data_manifest_sha256'] != manifest_sha
                    or meta['training_record_sha256'] != sha256(receipt)
                    or meta['weight_sha256'] != record['weight_sha256']['615']
                    or meta['selection_sha256'] != record['identity']['selection_sha256']
                    or meta['checkpoint_steps'] != [615] or meta['checkpoint_coefficients'] != [1.0]
                    or meta['predictions_sha256'] != sha256(path)):
                raise ValueError(f'Saved prediction provenance differs: {run}')
            predictions = {}
            with np.load(path, allow_pickle=False) as archive:
                for split, n in manifest['n_eval'].items():
                    keys = ('row_ids', 'labels', 'clean', 'truncated')
                    data = {key: archive[f'{split}_{key}'] for key in keys}
                    baseline = canonical.setdefault(split, data)
                    if (any(values.shape != (n,) or not np.array_equal(values, baseline[key])
                            for key, values in data.items())
                            or len(set(data['row_ids'])) != n or not np.isin(data['labels'], (0, 1)).all()
                            or data['clean'].dtype != np.bool_ or not data['clean'].any()):
                        raise ValueError(f'Evaluation rows differ: {run}/{split}')
                    predictions[split] = previous.predictions(data, archive[f'{split}_logits'])
                    pred = predictions[split]
                    if (not np.array_equal(archive[f'{split}_prediction'], pred['prediction'])
                            or not np.allclose(archive[f'{split}_p_positive'], pred['p_positive'], rtol=0, atol=1e-7)):
                        raise ValueError(f'Saved decisions or probabilities differ: {run}/{split}')
            for split in SPLITS:
                clean = split == 'sst_clean'
                pred = predictions['sst' if clean else split]
                labels, predicted = pred['labels'], pred['prediction']
                if clean:
                    labels, predicted = labels[pred['clean']], predicted[pred['clean']]
                score = binary_score(labels, predicted)
                if any(not math.isclose(value, meta['scores'][split][key], rel_tol=0, abs_tol=1e-12)
                       for key, value in score.items()):
                    raise ValueError(f'Saved metrics differ from row predictions: {run}/{split}')
                rows.append({'method': method, 'seed': seed, 'split': split, **score})
    return rows


def summarize(rows, historical):
    by_run = {(r['method'], r['seed'], r['split']): r for r in rows}
    marginal, paired = [], []
    reference = Fraction(sum(historical['correct']), historical['n'] * len(historical['correct']))
    for split in SPLITS:
        counts = {}
        n = by_run['adamw', SEEDS[0], split]['n']
        for method in METHODS:
            run = [by_run[method, seed, split] for seed in SEEDS]
            counts[method] = [r['correct'] for r in run]
            rate = Fraction(sum(counts[method]), n * len(SEEDS))
            entry = {
                'method': method, 'split': split, 'n': n, 'correct_by_seed': counts[method],
                'accuracy_pct': float(100 * rate), 'sd_accuracy_pp': 100 * stdev(r['accuracy'] for r in run),
                'macro_f1_pct': 100 * mean(r['macro_f1'] for r in run),
            }
            if split == 'glue':
                entry.update(delta_to_historical_pp=float(100 * (rate - reference)),
                             exceeds_historical=rate > reference)
            marginal.append(entry)
        deltas = [a - b for a, b in zip(counts['late_sam'], counts['adamw'])]
        delta_pp = [100 * value / n for value in deltas]
        center = mean(delta_pp)
        radius = float(t.ppf(.975, len(SEEDS) - 1) * stdev(delta_pp) / math.sqrt(len(SEEDS)))
        paired.append({'split': split, 'n': n, 'delta_correct_by_seed': deltas,
                       'delta_pp_by_seed': delta_pp, 'mean_delta_pp': center,
                       'ci95_low_pp': center - radius, 'ci95_high_pp': center + radius,
                       'wins_ties_losses': [sum(v > 0 for v in deltas), deltas.count(0), sum(v < 0 for v in deltas)]})
    return {'seeds': SEEDS, 'historical_glue': {**historical, 'accuracy_pct': float(100 * reference)},
            'per_seed': rows, 'summary': marginal, 'late_sam_minus_adamw': paired}


def decimal(value, digits=2, signed=False):
    return f'{value:{"+" if signed else ""}.{digits}f}'.replace('.', ',')


def report(summary):
    reference = summary['historical_glue']
    n = reference['n'] * len(reference['correct'])
    lines = [
        '# SAM в третьей эпохе дообучения ModernBERT',
        '',
        f'Сиды — {", ".join(map(str, SEEDS))}. В каждой паре использовали одни и те же 6 534 текста, '
        'состояние после второй эпохи и порядок батчей в третьей.',
        f'Исторический ориентир Сони — {sum(reference["correct"])}/{n} оценок, '
        f'или {decimal(reference["accuracy_pct"], 4)}% на GLUE.',
        '',
        '| Вариант | Сплит | Строк | Правильных по сидам | Accuracy ± SD, % | Macro-F1, % | Δ к ориентиру, п.п. |',
        '|---|---|---:|---|---:|---:|---:|',
    ]
    for row in summary['summary']:
        counts = ', '.join(map(str, row['correct_by_seed']))
        historic = decimal(row['delta_to_historical_pp'], 4, signed=True) if row['split'] == 'glue' else '—'
        lines.append(f'| {NAMES[row["method"]]} | {SPLITS[row["split"]]} | {row["n"]} | {counts} | '
                     f'{decimal(row["accuracy_pct"])} ± {decimal(row["sd_accuracy_pp"])} | '
                     f'{decimal(row["macro_f1_pct"])} | {historic} |')
    lines.extend([
        '',
        '## Парные разницы accuracy для SAM относительно AdamW',
        '',
        '| Сплит | Дополнительные правильные ответы по сидам | Победы / ничьи / проигрыши | Среднее, п.п. | 95% интервал, п.п. |',
        '|---|---|---|---:|---|',
    ])
    for row in summary['late_sam_minus_adamw']:
        counts = ', '.join(f'{v:+d}' for v in row['delta_correct_by_seed'])
        record = ' / '.join(map(str, row['wins_ties_losses']))
        center, low, high = (decimal(row[key], signed=True) for key in ('mean_delta_pp', 'ci95_low_pp', 'ci95_high_pp'))
        lines.append(f'| {SPLITS[row["split"]]} | {counts} | {record} | {center} | [{low}, {high}] |')
    lines.extend([
        '',
        'Интервалы рассчитаны по пяти парным разницам на фиксированных тестовых строках. '
        'Сравнение с историческим ориентиром показывает численную разницу между сериями.',
        '',
        '[Протокол](../../experiments/19_late_sam/PROTOCOL.md) · '
        '[Метрики по каждому сиду](summary.json) · [Прогнозы по строкам](evaluation)',
        '',
    ])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    repo = parser.parse_args().repo
    result = repo / 'results/late_sam'
    plan_path = repo / 'experiments/19_late_sam/plan.json'
    plan = read_plan(plan_path)
    previous = load_module('checkpoint_evaluate', repo / 'experiments/17_checkpoint_average/evaluate.py')
    previous.torch.set_num_threads(1)
    rows = audit(result, sha256(plan_path), previous)
    summary = summarize(rows, plan['reference'])
    previous.write_json(result / 'summary.json', summary)
    table_path = result / 'TABLES.md'
    temporary = table_path.with_suffix('.md.tmp')
    temporary.write_text(report(summary), encoding='utf-8')
    temporary.replace(table_path)


if __name__ == '__main__':
    main()
