"""Evaluate the root-selection models on the two official binary DynaSent test slices."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MAX_LENGTH = 64
BATCH_SIZE = 64
THRESHOLD = 0.5
ROUNDS = {
    'round1': ('dynasent-v1.1-round01-yelp-test.jsonl', 1200),
    'round2': ('dynasent-v1.1-round02-dynabench-test.jsonl', 240),
}
BINARY = {'negative': 0, 'positive': 1}
PREDICTION_FIELDS = ('row_ids', 'source_ids', 'labels', 'clean', 'truncated')


def load_module(path):
    # Alias prevents this evaluator from shadowing the legacy evaluation module.
    spec = importlib.util.spec_from_file_location('root_selection_evaluate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_source(archive_path, source, sha):
    if sha(archive_path) != source['archive_sha256']:
        raise ValueError(f'Checksum mismatch for the pinned DynaSent archive: {archive_path}')
    datasets = {}
    with ZipFile(archive_path) as archive:
        for name, (filename, expected_count) in ROUNDS.items():
            member = f'dynasent-v1.1/{filename}'
            payload = archive.read(member)
            if hashlib.sha256(payload).hexdigest() != source['member_sha256'][member]:
                raise ValueError(f'Checksum mismatch for the pinned DynaSent member: {member}')
            rows = [json.loads(line) for line in payload.splitlines()]
            expected_distribution = {label: expected_count for label in ('negative', 'positive', 'neutral')}
            if Counter(row['gold_label'] for row in rows) != expected_distribution:
                raise ValueError(f'Unexpected official test counts: {member}')
            ids = [row['text_id'] for row in rows]
            if len(set(ids)) != len(ids):
                raise ValueError(f'Non-unique official test IDs: {member}')
            binary_rows = [(i, row) for i, row in enumerate(rows) if row['gold_label'] in BINARY]
            for i, row in binary_rows:
                distribution = row['label_distribution']
                if sum(map(len, distribution.values())) != 5 or len(distribution[row['gold_label']]) < 4:
                    raise ValueError(f'Unexpected annotator agreement: {member}:{i + 1}')
                if not row['sentence'].strip():
                    raise ValueError(f'Empty sentence: {member}:{i + 1}')
            datasets[name] = {
                'member': member,
                'row_ids': [i for i, _ in binary_rows],
                'source_ids': [row['text_id'] for _, row in binary_rows],
                'texts': [row['sentence'] for _, row in binary_rows],
                'labels': [BINARY[row['gold_label']] for _, row in binary_rows],
            }
    return datasets


def load_study_selections(evaluation, output, plan, snapshot, pool_n, shared):
    """List rows and manifest hashes without opening any training checkpoints."""
    used = set()
    hashes = {}
    for seed in plan['seeds']:
        name = f'validation__s{seed}.json'
        validation, hashes[name] = evaluation.load_selection(
            output / 'selections' / name, shared.old.digest, snapshot, pool_n,
        )
        if (validation['selection_seed'] != seed
                or validation['prior_val_sha256'] != snapshot['splits']['val']['sha256']):
            raise ValueError(f'Validation manifest mismatch: {name}')
        validation_ids = set(validation['indices'])
        used.update(validation_ids)
        for method in plan['methods']:
            name = f'{method}__s{seed}.json'
            selection, hashes[name] = evaluation.load_selection(
                output / 'selections' / name, shared.old.digest, snapshot, pool_n,
            )
            if (selection['name'] != method or selection['selection_seed'] != seed
                    or len(selection['indices']) != plan.get('budget', 6534)
                    or validation_ids.intersection(selection['indices'])
                    or hashes[name] not in validation['training_selection_sha256'].values()):
                raise ValueError(f'Training selection mismatch: {name}')
            used.update(selection['indices'])
    return sorted(used), hashes


def prepare_inputs(args, evaluation, shared, data, snapshot, plan, output, target):
    prep = shared.study_prepare
    source = evaluation.load_json(Path(__file__).with_name('dynasent_source.json'))
    datasets = load_source(args.archive, source, shared.previous.file_hash)
    ids, selection_hashes = load_study_selections(evaluation, output, plan, snapshot, len(data['pool']), shared)
    pool_texts = data['pool']['sentence']
    references = [pool_texts[i] for i in ids]
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.repo / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True,
    )
    manifest = {
        'source': source, 'max_length': MAX_LENGTH, 'batch_size': BATCH_SIZE, 'threshold': THRESHOLD,
        'pad_token_id': tokenizer.pad_token_id, 'reference_rows': len(references),
        'selection_hashes': selection_hashes, 'datasets': {},
    }
    for name, dataset in datasets.items():
        clean, overlap = evaluation.common_mask(dataset['texts'], references, shared)
        if not np.any(clean):
            raise ValueError(f'Overlap check excluded every row: {name}')
        arrays = prep.pack(
            tokenizer, dataset['texts'], dataset['labels'], dataset['row_ids'], clean,
            [False] * len(clean), MAX_LENGTH,
        )
        arrays['source_ids'] = np.asarray(dataset['source_ids'])
        points = dataset['row_ids']
        manifest['datasets'][name] = {
            'member': dataset['member'],
            'n': len(points), 'n_clean': int(clean.sum()), 'truncated': int(arrays['truncated'].sum()),
            'label_counts': dict(sorted(Counter(dataset['labels']).items())),
            'array_sha256': prep.digest_arrays(arrays),
            'exact_source_rows': [points[i] for i in overlap['exact_ids']],
            'shared_8gram_source_rows': [points[i] for i in overlap['shared_8gram_ids']],
            'excluded_source_rows': [points[i] for i in overlap['removed_ids']],
        }
        datasets[name] = arrays
    # JSON uses strings for keys even in the numeric label count table.
    manifest = json.loads(json.dumps(manifest))
    manifest_path = target / 'manifest.json'
    if manifest_path.exists():
        if evaluation.load_json(manifest_path) != manifest:
            raise ValueError('Inputs differ from the frozen DynaSent manifest.')
    else:
        if not args.prepare_only:
            raise ValueError('Run --prepare-only to freeze DynaSent before evaluation.')
        target.mkdir(parents=True, exist_ok=True)
        write_json(manifest_path, manifest)
    print('DynaSent rows, overlap-clean rows and truncations:', {
        name: (item['n'], item['n_clean'], item['truncated'])
        for name, item in manifest['datasets'].items()
    }, flush=True)
    return datasets, manifest


def score(shared, arrays, prediction):
    labels = arrays['labels']
    return {
        'all': shared.binary_score(labels, prediction, np.ones(len(labels), dtype=bool)),
        'clean': shared.binary_score(labels, prediction, arrays['clean']),
    }


def evaluate_run(run, evaluation, shared, datasets, manifest, target, args):
    sha = shared.previous.file_hash
    info = run['info']
    provenance = {
        'runid': run['runid'], 'method': run['method'], 'seed': run['seed'],
        'selection_sha256': info['selection_sha256'],
        'validation_selection_sha256': info['validation_selection_sha256'],
        'training_metrics_sha256': sha(run['run_dir'] / 'metrics.json'),
        'checkpoint_sha256': sha(run['checkpoint'] / 'model.safetensors'),
        'checkpoint_config_sha256': sha(run['checkpoint'] / 'config.json'),
        'archive_sha256': manifest['source']['archive_sha256'],
        'max_length': MAX_LENGTH, 'batch_size': BATCH_SIZE, 'threshold': THRESHOLD,
    }
    model = None
    outcomes = {}
    for name, arrays in datasets.items():
        directory = target / 'runs' / run['runid'] / name
        metadata_path = directory / 'metadata.json'
        prediction_path = directory / 'predictions.npz'
        expected = {
            **provenance, 'dataset': name,
            'input_sha256': manifest['datasets'][name]['array_sha256'],
        }
        if not metadata_path.exists():
            if args.verify_only:
                raise ValueError(f'Missing DynaSent predictions: {run["runid"]}/{name}')
            device = args.device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None)
            if device is None:
                raise ValueError('CUDA or MPS is required by default. Choose --device cpu for CPU.')
            if model is None:
                model = AutoModelForSequenceClassification.from_pretrained(
                    str(run['checkpoint']), attn_implementation='sdpa', local_files_only=True,
                ).to(device).eval()
            start = time.monotonic()
            probability = shared.infer(model, arrays, manifest['pad_token_id'], device, BATCH_SIZE, False)
            if not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1)):
                raise ValueError(f'Invalid model predictions: {run["runid"]}/{name}')
            prediction = (probability >= THRESHOLD).astype(np.uint8)
            directory.mkdir(parents=True, exist_ok=True)
            temporary = prediction_path.with_suffix('.npz.tmp')
            with temporary.open('wb') as file:
                np.savez_compressed(
                    file, **{key: arrays[key] for key in PREDICTION_FIELDS},
                    prediction=prediction, p_positive=probability,
                )
            temporary.replace(prediction_path)
            write_json(metadata_path, {
                **expected, 'prediction_sha256': sha(prediction_path), 'device': device,
                'torch': torch.__version__, 'seconds': time.monotonic() - start,
                'scores': score(shared, arrays, prediction),
            })
            print(f'Evaluated {run["runid"]}/{name}', flush=True)
        metadata = evaluation.load_json(metadata_path)
        if (any(metadata.get(key) != value for key, value in expected.items())
                or metadata['prediction_sha256'] != sha(prediction_path)):
            raise ValueError(f'Saved run provenance mismatch: {run["runid"]}/{name}')
        with np.load(prediction_path, allow_pickle=False) as saved:
            if any(not np.array_equal(saved[key], arrays[key]) for key in PREDICTION_FIELDS):
                raise ValueError(f'Saved rows differ from DynaSent inputs: {run["runid"]}/{name}')
            probability, prediction = saved['p_positive'], saved['prediction']
            if (probability.shape != arrays['labels'].shape
                    or not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1))
                    or not np.array_equal(prediction, (probability >= THRESHOLD).astype(np.uint8))):
                raise ValueError(f'Invalid saved predictions: {run["runid"]}/{name}')
        outcomes[name] = score(shared, arrays, prediction)
        if outcomes[name] != metadata['scores']:
            raise ValueError(f'Recomputed DynaSent scores differ: {run["runid"]}/{name}')
    if model is not None:
        del model
        if device == 'mps':
            torch.mps.empty_cache()
        elif device == 'cuda':
            torch.cuda.empty_cache()
    return outcomes


def summarize(plan, comparisons, outcomes, evaluation, target):
    result = {'seeds': plan['seeds'], 'baseline': plan['baseline'], 'datasets': {}}
    for name in ROUNDS:
        result['datasets'][name] = {}
        for mask in ('all', 'clean'):
            scores = {
                method: [outcomes[(method, seed)][name][mask] for seed in plan['seeds']]
                for method in plan['methods']
            }
            result['datasets'][name][mask] = {
                'methods': {method: evaluation.outcome(values) for method, values in scores.items()},
                'comparisons': [
                    {'method': method, 'control': control,
                     **evaluation.paired(scores[method], scores[control], plan['seeds'])}
                    for method, control in comparisons
                ],
            }
    write_json(target / 'summary.json', result)
    print(f'Verified DynaSent predictions for {len(outcomes)} runs.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Override the DynaSent output folder.')
    parser.add_argument('--evaluator', type=Path, default=Path(__file__).with_name('evaluate.py'))
    parser.add_argument('--prepare-only', action='store_true', help='Freeze inputs and overlap checks before model inference.')
    parser.add_argument('--verify-only', action='store_true', help='Verify every saved prediction and recompute the summary.')
    parser.add_argument('--device', choices=('cuda', 'mps', 'cpu'))
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    output = args.repo / 'results/root_selection'
    target = args.output or output / 'dynasent'
    evaluation = load_module(args.evaluator)
    plan, comparisons = evaluation.load_plan(output / 'plan.json')
    shared = evaluation.load_shared_evaluation(args.repo)
    data, snapshot = shared.old.read_data()
    datasets, manifest = prepare_inputs(args, evaluation, shared, data, snapshot, plan, output, target)
    if args.prepare_only:
        return
    runs = evaluation.load_runs(args.repo, output, plan, snapshot, len(data['pool']), shared)
    outcomes = {
        (run['method'], run['seed']): evaluate_run(run, evaluation, shared, datasets, manifest, target, args)
        for run in runs
    }
    summarize(plan, comparisons, outcomes, evaluation, target)


if __name__ == '__main__':
    main()
