#!/usr/bin/env python3
"""Build a navigational index of reported experiment metrics using the standard library.

Accuracy, its sample SD, F1 and Brier are fractions, not percentages. Each
row names its own protocol and source: rows from different series need not be
comparable, and repeated controls are not independent experiments.

Usage: python scripts/build_summary.py [--check]
"""

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SPLIT_LABELS = {
    'glue': 'GLUE validation',
    'sst': 'Open SST test',
    'sst_clean': 'Open SST test (filtered)',
    'glue_clean': 'GLUE validation (filtered)',
    'yelp64': 'Yelp (64 tokens)',
    'yelp512': 'Yelp (512 tokens)',
}
FIELDS = (
    'series', 'protocol', 'eval_split', 'method', 'n_eval', 'n_seeds',
    'accuracy', 'accuracy_sd', 'f1', 'f1_type', 'brier', 'control',
    'source', 'limitations',
)


def csv_rows(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def json_data(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def number(value):
    return '' if value in ('', None) else format(float(value), '.10g')


def row(**kwargs):
    unknown = kwargs.keys() - set(FIELDS)
    if unknown:
        raise ValueError(f'Unexpected columns: {unknown}')
    if 'eval_split' in kwargs:
        split = kwargs['eval_split']
        kwargs['eval_split'] = SPLIT_LABELS.get(split, split)
    return {field: str(kwargs.get(field, '')) for field in FIELDS}


def baseline_rows():
    source = 'results/selection_baselines/summary.csv'
    result = []
    for item in csv_rows(source):
        method = item['strategy']
        # Distillation uses a matched no-distillation condition; avoid assuming
        # that every method has random as its only meaningful control.
        control = method.split('@', 1)[0] if '@' in method else ('random' if method != 'random' else '')
        result.append(row(series='selection_baselines', protocol='standard selection',
                          eval_split='GLUE validation', method=method, n_eval=872,
                          n_seeds=item['n_runs'], accuracy=number(item['test_acc_mean']),
                          accuracy_sd=number(item['test_acc_std']), f1=number(item['test_f1_mean']),
                          f1_type='binary_positive', control=control, source=source,
                          limitations='Published summary; some methods use extra data or compute; environments vary.'))
    return result


def first_series_rows():
    source = 'results/analysis/all_summary.csv'
    result = []
    for item in csv_rows(source):
        result.append(row(series=item['part'], protocol='selection follow-ups',
                          eval_split='GLUE validation', method=item['name'], n_eval=872,
                          n_seeds=item['n'], accuracy=number(float(item['accuracy_pct']) / 100),
                          accuracy_sd=number(float(item['sd_pp']) / 100),
                          f1=number(float(item['macro_f1_pct']) / 100), f1_type='macro',
                          control=item['baseline'] if item['baseline'] != item['name'] else '',
                          source=source, limitations='Three-run summaries; selection may be fixed across training seeds.'))
    return result


def aggregate(series, protocol, source, records, limitations, controls=None):
    """Aggregate per-seed records after requiring a common test size per group."""
    grouped = defaultdict(list)
    for item in records:
        grouped[(item['split'], item['method'])].append(item)
    result = []
    for (split, method), group in sorted(grouped.items()):
        if len({item['seed'] for item in group}) != len(group):
            raise ValueError(f'Duplicate seed for {series} / {split} / {method}')
        ns = {item['n'] for item in group}
        if len(ns) != 1:
            raise ValueError(f'Inconsistent evaluation size for {series} / {split} / {method}')
        acc = [float(item['accuracy']) for item in group]
        f1 = [float(item['macro_f1']) for item in group]
        briers = [float(item['brier']) for item in group if item.get('brier') not in ('', None)]
        if briers and len(briers) != len(group):
            raise ValueError(f'Partial Brier scores for {series} / {split} / {method}')
        result.append(row(series=series, protocol=protocol, eval_split=split, method=method,
                          n_eval=next(iter(ns)), n_seeds=len(group), accuracy=number(mean(acc)),
                          accuracy_sd=number(stdev(acc)) if len(acc) > 1 else '',
                          f1=number(mean(f1)), f1_type='macro', brier=number(mean(briers)) if briers else '',
                          control=(controls or {}).get(method, ''), source=source, limitations=limitations))
    return result


def root_pair_rows():
    source = 'results/root_pairs/runs.csv'
    records = []
    for item in csv_rows(source):
        records.append(dict(item, split='GLUE validation', n=872))
    return aggregate('root_pairs', 'paired root and phrase training', source, records,
                     'Three fixed-seed runs; same test texts.',
                     {'mixed_independent': 'roots', 'mixed_paired': 'mixed_independent',
                      'mixed_rank': 'mixed_paired'})


def root_replication_rows():
    source = 'results/root_replication/summary.json'
    return aggregate('root_replication', 'matched root and phrase replication', source,
                     json_data(source)['per_seed'],
                     'Five new seeds; same contrast pairs and test texts.',
                     {'mixed_independent': 'roots'})


def proxy_summary_rows(path):
    """Read pandas' two-level aggregation header by name, not column position."""
    with (ROOT / path).open(encoding='utf-8', newline='') as stream:
        data = list(csv.reader(stream))
    if len(data) < 3 or len(data[0]) != len(data[1]) or data[0][0] or data[1][0]:
        raise ValueError(f'Invalid two-level CSV header in {path}')
    keys = [f'{metric}_{statistic}' for metric, statistic in zip(data[0][1:], data[1][1:])]
    required = {'test_acc_mean', 'test_acc_std', 'test_acc_count', 'test_f1_mean'}
    if len(set(keys)) != len(keys) or not required.issubset(keys):
        raise ValueError(f'Missing or duplicate aggregation columns in {path}')
    for line_number, fields in enumerate(data[3:], start=4):
        if not fields or not fields[0]:
            continue
        if len(fields) != len(data[0]):
            raise ValueError(f'Unexpected column count in {path}:{line_number}')
        yield {'method': fields[0], **dict(zip(keys, fields[1:]))}


def proxy_rows():
    result = []
    for series, path in (
        ('proxy_svp', 'results/proxy_coresets/svp_analysis/summary.csv'),
        ('proxy_svp_round2', 'results/proxy_coresets/svp_round2_analysis/summary.csv'),
        ('proxy_gradient_round3', 'results/proxy_coresets/gradient_round3_analysis/summary.csv'),
    ):
        for item in proxy_summary_rows(path):
            # Some methods used fixed proxy-selected subsets across target seeds.
            result.append(row(series=series, protocol='proxy selection', eval_split='GLUE validation',
                              method=item['method'], n_eval=872, n_seeds=item['test_acc_count'],
                              accuracy=number(item['test_acc_mean']), accuracy_sd=number(item['test_acc_std']),
                              f1=number(item['test_f1_mean']), f1_type='binary_positive',
                              source=path, limitations='Runs can share one proxy and subset; compare within this series.'))
    path = 'results/proxy_coresets/gradient_round4_analysis/summary_from_notebook.csv'
    for item in csv_rows(path):
        method = item['strategy']
        control = 'grad_len8' if method.startswith('r4_craig') else ('grad_random' if method.startswith('r4_glister') else '')
        result.append(row(series='proxy_gradient_round4', protocol='notebook aggregate',
                          eval_split='GLUE validation', method=method, n_eval=872,
                          n_seeds=item['test_acc_count'], accuracy=number(item['test_acc_mean']),
                          accuracy_sd=number(item['test_acc_std']), f1=number(item['test_f1_mean']),
                          control=control, source=path,
                          limitations='Notebook aggregate only; per-seed evidence and F1 definition not verified; controls reused.'))
    return result


def kmeans_rows():
    source = 'results/kmeans_comparison/summary.json'
    sizes = {'glue': 872, 'sst': 1821, 'yelp64': 2000, 'yelp512': 2000}
    result = []
    for split, methods in json_data(source).items():
        if split not in sizes:
            raise ValueError(f'Unknown k-means split: {split}')
        for method, data in methods.items():
            vals = data['values']
            f1 = data['macro_f1']
            if len(vals) != len(f1) or not vals:
                raise ValueError(f'Invalid k-means values: {split} / {method}')
            result.append(row(series='kmeans_comparison', protocol='matched long phrases',
                              eval_split=split, method=method, n_eval=sizes[split], n_seeds=len(vals),
                              accuracy=number(mean(vals) / 100), accuracy_sd=number(stdev(vals) / 100) if len(vals) > 1 else '',
                              f1=number(mean(f1) / 100), f1_type='macro',
                              control='long_random' if method != 'long_random' else '', source=source,
                              limitations='Clusters fixed across seeds; long reviews may be truncated.'))
    return result


def sam_rows():
    result = []
    for series in ('late_sam', 'sam_replication', 'sam_timing', 'selection_sam'):
        source = f'results/{series}/summary.json'
        data = json_data(source)['per_seed']
        if isinstance(data, dict):
            records = [dict(metrics, seed=seed, method=method, split=split)
                       for seed, methods in data.items() for method, splits in methods.items()
                       for split, metrics in splits.items()]
        elif series == 'selection_sam':
            records = [dict(item, method=item['selection'] + '__' + item['optimizer']) for item in data]
        else:
            records = data
        if series == 'selection_sam':
            controls = {'root__late_sam': 'root__adamw', 'random__late_sam': 'random__adamw'}
            note = 'Same test texts; root runs reused from late_sam; interaction requires paired analysis.'
        elif series == 'sam_timing':
            controls = {'sam_epochs_2_3': 'late_sam'}
            note = 'Separate training trajectories; late_sam predictions reused from sam_replication.'
        else:
            controls = {'late_sam': 'adamw'}
            note = 'Same test texts; shared two-epoch checkpoint within each pair.'
        result.extend(aggregate(series, 'paired optimizer comparison', source, records, note, controls))
    return result


def dynasent_rows():
    source = 'results/dynasent_sam/per_seed.csv'
    records = []
    for item in csv_rows(source):
        if item['subset'] != 'all':
            continue
        records.append(dict(item, split='DynaSent ' + item['dataset']))
    return aggregate('dynasent_sam', 'binary DynaSent transfer', source, records,
                     'Neutral excluded; same previously studied test texts; models reused from late_sam.',
                     {'late_sam': 'adamw'})


def generate():
    rows = (baseline_rows() + first_series_rows() + root_pair_rows() + root_replication_rows() + proxy_rows()
            + kmeans_rows() + sam_rows() + dynasent_rows())
    keys = [(r['series'], r['eval_split'], r['method']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate series/split/method in output')
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Fail if the saved CSV differs from regenerated content.')
    args = parser.parse_args()
    target = ROOT / 'results/summary.csv'
    expected = generate()
    if args.check:
        if not target.is_file() or target.read_text(encoding='utf-8') != expected:
            raise SystemExit('Summary is missing or stale; run python scripts/build_summary.py')
        print(f'OK: {target.relative_to(ROOT)} is current')
    else:
        with target.open('w', encoding='utf-8', newline='') as stream:
            stream.write(expected)
        print(f'Wrote {target.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
