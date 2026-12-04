"""Recalculate published metrics from saved predictions without loading models."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
SCORED_FIELDS = ('n', 'correct', 'accuracy', 'macro_f1', 'brier')


def metrics(labels, predictions, probabilities=None):
    if labels.ndim != 1 or labels.shape != predictions.shape or not len(labels):
        raise ValueError('Invalid prediction shape')
    if not np.isin(labels, [0, 1]).all() or not np.isin(predictions, [0, 1]).all():
        raise ValueError('Expected binary labels and predictions')
    correct = int(np.count_nonzero(labels == predictions))
    class_f1 = []
    for label in (0, 1):
        true_positive = np.count_nonzero((labels == label) & (predictions == label))
        denominator = np.count_nonzero(labels == label) + np.count_nonzero(predictions == label)
        class_f1.append(2 * true_positive / denominator if denominator else 0.0)
    scores = {
        'n': len(labels),
        'correct': correct,
        'accuracy': correct / len(labels),
        'macro_f1': sum(class_f1) / 2,
    }
    if probabilities is not None:
        if probabilities.shape != labels.shape or not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise ValueError('Invalid positive class probabilities')
        scores['brier'] = float(np.mean((probabilities.astype(float) - labels) ** 2))
    return scores


def check(source, actual, expected):
    for field in SCORED_FIELDS:
        if field not in expected:
            continue
        expected_value = float(expected[field])
        actual_value = actual.get(field)
        if (actual_value is None or not np.isfinite(expected_value)
                or not np.isfinite(actual_value) or abs(actual_value - expected_value) > 1e-8):
            raise ValueError(f'{source}: {field}: expected {expected[field]}, got {actual_value}')


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def read_metadata(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_root_pairs():
    folder = RESULTS / 'root_pairs'
    runs = sorted((folder / 'runs').glob('*/predictions.csv'))
    expected = {}
    for item in read_csv(folder / 'runs.csv'):
        key = (item['method'], item['seed'])
        if key in expected:
            raise ValueError(f'Duplicate root pair result: {key}')
        expected[key] = item
    for path in runs:
        parts = path.parent.name.split('__')
        if len(parts) < 2 or not parts[1].startswith('ss'):
            raise ValueError(f'Unexpected root pair run name: {path.parent.name}')
        key = (parts[0], parts[1][2:])
        if key not in expected:
            raise ValueError(f'Unexpected root pair predictions: {path}')
        rows = read_csv(path)
        labels = np.array([int(item['label']) for item in rows])
        predictions = np.array([int(item['prediction']) for item in rows])
        check(path, metrics(labels, predictions), expected.pop(key))
    if expected:
        raise ValueError(f'Missing root pair predictions for {sorted(expected)}')
    return len(runs)


def check_archive(path, metadata_path, arrays_for_subset):
    """Recompute every stored score using a layout-specific array selector."""
    metadata = read_metadata(metadata_path)
    with np.load(path, allow_pickle=False) as data:
        for subset, expected in metadata['scores'].items():
            labels, predictions, probabilities = arrays_for_subset(data, subset)
            check(f'{path} / {subset}', metrics(labels, predictions, probabilities), expected)


def sam_arrays(data, split):
    name = split.removesuffix('_clean')
    mask = data[f'{name}_clean'] if split.endswith('_clean') else slice(None)
    return (data[f'{name}_labels'][mask], data[f'{name}_prediction'][mask],
            data[f'{name}_p_positive'][mask])


def verify_sam():
    count = 0
    for series in ('late_sam', 'sam_replication', 'sam_timing', 'selection_sam'):
        archives = sorted((RESULTS / series / 'evaluation').glob('*.npz'))
        if not archives:
            raise ValueError(f'No prediction archives for {series}')
        for path in archives:
            check_archive(path, path.with_suffix('.json'), sam_arrays)
        count += len(archives)
    return count


def dynasent_arrays(data, subset):
    if subset not in ('all', 'clean'):
        raise ValueError(f'Unknown DynaSent subset: {subset}')
    mask = data['clean'] if subset == 'clean' else slice(None)
    return data['labels'][mask], data['prediction'][mask], data['p_positive'][mask]


def verify_dynasent():
    archives = sorted((RESULTS / 'dynasent_sam' / 'runs').glob('*/*/predictions.npz'))
    if not archives:
        raise ValueError('No DynaSent prediction archives')
    for path in archives:
        check_archive(path, path.with_name('metadata.json'), dynasent_arrays)
    return len(archives)


def main():
    count = verify_root_pairs() + verify_sam() + verify_dynasent()
    print(f'Verified published metrics from {count} saved prediction files.')


if __name__ == '__main__':
    main()
