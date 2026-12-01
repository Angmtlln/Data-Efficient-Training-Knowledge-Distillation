"""Recompute the ten evaluations and summarize the five paired comparisons."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from evaluate import METHODS, SEEDS, read_json, read_plan, sha256


NAMES = {'roots': 'Целые предложения', 'mixed_independent': 'Контрастные подфразы'}
SPLITS = {'glue': 'GLUE validation', 'sst': 'Открытый SST test', 'sst_clean': 'Очищенный SST test'}


def audit_evaluations(directory, plan_sha, provenance_sha):
    manifest_path = directory / 'manifest.json'
    manifest = read_json(manifest_path)
    if (manifest['plan_sha256'] != plan_sha or manifest['selection_provenance_sha256'] != provenance_sha
            or manifest['n_eval'] != {'glue': 872, 'sst': 1821}):
        raise ValueError('Evaluation manifest differs from the frozen inputs.')
    manifest_sha = sha256(manifest_path)
    canonical = {}
    rows = []
    for seed in SEEDS:
        for method in METHODS:
            path = directory / f'{method}__s{seed}.npz'
            meta = read_json(path.with_suffix('.json'))
            if ((meta['method'], meta['seed'], meta['training_method']) != (method, seed, method)
                    or meta['plan_sha256'] != plan_sha or meta['data_manifest_sha256'] != manifest_sha
                    or meta['checkpoint_steps'] != [615] or meta['checkpoint_coefficients'] != [1.0]
                    or meta['predictions_sha256'] != sha256(path)):
                raise ValueError(f'Saved prediction provenance differs: {path}')
            with np.load(path, allow_pickle=False) as archive:
                for split in SPLITS:
                    prefix = 'sst' if split == 'sst_clean' else split
                    ids, labels, clean, pred, logits = (
                        archive[f'{prefix}_{key}'] for key in ('row_ids', 'labels', 'clean', 'prediction', 'logits')
                    )
                    n = manifest['n_eval'][prefix]
                    if (ids.shape != (n,) or labels.shape != (n,) or clean.shape != (n,) or pred.shape != (n,)
                            or clean.dtype != np.bool_ or len(set(ids)) != n or not np.isin(labels, (0, 1)).all()
                            or logits.shape != (n, 2) or not np.isfinite(logits).all()
                            or not np.array_equal(pred, logits.argmax(axis=1))):
                        raise ValueError(f'Invalid prediction rows: {path}/{split}')
                    reference = canonical.setdefault(prefix, (ids, labels, clean))
                    if not all(np.array_equal(a, b) for a, b in zip(reference, (ids, labels, clean))):
                        raise ValueError(f'Compared evaluation rows differ: {path}/{split}')
                    if split == 'sst_clean':
                        pred, labels = pred[clean], labels[clean]
                    n = len(labels)
                    correct = int((labels == pred).sum())
                    f1 = mean(
                        2 * int(((labels == k) & (pred == k)).sum())
                        / (int((labels == k).sum()) + int((pred == k).sum()))
                        for k in (0, 1)
                    )
                    actual = {'n': n, 'correct': correct, 'accuracy': correct / n, 'macro_f1': f1}
                    saved = meta['scores'][split]
                    if any(not math.isclose(value, saved[k], rel_tol=0, abs_tol=1e-12)
                           for k, value in actual.items()):
                        raise ValueError(f'Metrics differ from row predictions: {path}/{split}')
                    rows.append({'method': method, 'seed': seed, 'split': split, **actual})
    return rows


def summarize(rows, historical):
    scores = {(r['method'], r['seed'], r['split']): r for r in rows}
    marginal, paired = [], []
    reference = Fraction(sum(historical['correct']), historical['n'] * len(historical['correct']))
    for split in SPLITS:
        counts = {}
        n = scores['roots', SEEDS[0], split]['n']
        for method in METHODS:
            selected = [scores[method, seed, split] for seed in SEEDS]
            counts[method] = [r['correct'] for r in selected]
            rate = Fraction(sum(counts[method]), n * len(SEEDS))
            entry = {
                'method': method, 'split': split, 'n': n, 'correct_by_seed': counts[method],
                'accuracy_pct': float(100 * rate),
                'sd_accuracy_pp': 100 * stdev(r['accuracy'] for r in selected),
                'macro_f1_pct': 100 * mean(r['macro_f1'] for r in selected),
            }
            if split == 'glue':
                entry.update(delta_to_historical_pp=float(100 * (rate - reference)),
                             exceeds_historical=rate > reference)
            marginal.append(entry)
        deltas = [a - b for a, b in zip(counts['roots'], counts['mixed_independent'])]
        delta_pp = [100 * value / n for value in deltas]
        center = mean(delta_pp)
        radius = float(t.ppf(.975, len(SEEDS) - 1) * stdev(delta_pp) / math.sqrt(len(SEEDS)))
        paired.append({'split': split, 'n': n, 'delta_correct_by_seed': deltas,
                       'delta_pp_by_seed': delta_pp, 'mean_delta_pp': center,
                       'ci95_low_pp': center - radius, 'ci95_high_pp': center + radius,
                       'wins_ties_losses': [sum(v > 0 for v in deltas), deltas.count(0), sum(v < 0 for v in deltas)]})
    return {'seeds': SEEDS, 'historical_glue': {**historical, 'accuracy_pct': float(100 * reference)},
            'per_seed': rows, 'summary': marginal, 'roots_minus_mixed': paired}


def decimal(value, digits=2, signed=False):
    return f'{value:{"+" if signed else ""}.{digits}f}'.replace('.', ',')


def report(summary):
    historical = summary['historical_glue']
    n = historical['n'] * len(historical['correct'])
    lines = [
        '# Целые предложения и контрастные подфразы на пяти новых сидах',
        '',
        f'Сиды — {", ".join(map(str, SEEDS))}. Использовали по 6 534 текста и третью эпоху.',
        f'Исторический ориентир Сони — {sum(historical["correct"])}/{n} оценок, '
        f'или {decimal(historical["accuracy_pct"], 4)}% на GLUE.',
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
        '## Парные разницы accuracy для целых предложений относительно смеси',
        '',
        '| Сплит | Дополнительные правильные ответы по сидам | Победы / ничьи / проигрыши | Среднее, п.п. | 95% интервал, п.п. |',
        '|---|---|---|---:|---|',
    ])
    for row in summary['roots_minus_mixed']:
        counts = ', '.join(f'{v:+d}' for v in row['delta_correct_by_seed'])
        record = ' / '.join(map(str, row['wins_ties_losses']))
        center, low, high = (decimal(row[key], signed=True) for key in ('mean_delta_pp', 'ci95_low_pp', 'ci95_high_pp'))
        lines.append(f'| {SPLITS[row["split"]]} | {counts} | {record} | {center} | [{low}, {high}] |')
    lines.extend([
        '',
        'Интервалы рассчитаны по пяти парным разницам на фиксированных тестовых строках. '
        'Сравнение с историческим ориентиром показывает численную разницу между сериями.',
        '',
        '[Протокол](../../experiments/18_root_replication/PROTOCOL.md) · '
        '[Метрики по каждому сиду](summary.json) · [Прогнозы по строкам](evaluation)',
        '',
    ])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    repo = parser.parse_args().repo
    result = repo / 'results/root_replication'
    plan_path = repo / 'experiments/18_root_replication/plan.json'
    plan = read_plan(plan_path)
    rows = audit_evaluations(result / 'evaluation', sha256(plan_path), sha256(result / 'replication_provenance.json'))
    summary = summarize(rows, plan['reference'])
    (result / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (result / 'TABLES.md').write_text(report(summary), encoding='utf-8')


if __name__ == '__main__':
    main()
