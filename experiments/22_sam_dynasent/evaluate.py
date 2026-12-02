"""Evaluate frozen AdamW/late-SAM pairs on the official binary DynaSent tests.

First run --prepare-only to freeze the inputs, checkpoint identities and evaluation
protocol. Later runs resume safely; --verify-only checks all saved predictions.
"""
import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path
import time

import numpy as np
from scipy.stats import t as student_t
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SEEDS = (1709, 1811, 1901, 2003, 2111)
METHODS = ('adamw', 'late_sam')
METRICS = ('accuracy', 'macro_f1', 'brier')
MAX_LENGTH = 64
BATCH_SIZE = 32
FIELDS = ('row_ids', 'source_ids', 'labels', 'clean', 'truncated')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def load_runs(repo, evaluation, shared, snapshot, pool_n):
    out = repo / 'results/late_sam'
    sha = shared.previous.file_hash
    plan_path = repo / 'experiments/19_late_sam/plan.json'
    plan_hash = sha(plan_path)
    plan = read(plan_path)
    if tuple(plan['seeds']) != SEEDS or plan['budget'] != 6534 or plan['training']['max_length'] != MAX_LENGTH:
        raise ValueError('Unexpected original training plan')
    runs, used = [], set()
    for seed in SEEDS:
        selection, selection_sha = evaluation.load_selection(
            out / 'selections' / f'lexical__s{seed}.json', shared.old.digest, snapshot, pool_n)
        if selection['name'] != 'lexical' or selection['selection_seed'] != seed or len(selection['indices']) != plan['budget']:
            raise ValueError(f'Unexpected selection for seed {seed}')
        used.update(selection['indices'])
        pair = []
        for method in METHODS:
            runid = f'{method}__s{seed}'
            record_path = out / 'runs' / f'{runid}.json'
            receipt_path = out / 'evaluation' / f'{runid}.json'
            record, receipt = read(record_path), read(receipt_path)
            ident = record['identity']
            ckpt = repo / 'outputs/late_sam/checkpoints' / runid / 'checkpoint-615'
            weight_hash = sha(ckpt / 'model.safetensors')
            config_hash = sha(ckpt / 'config.json')
            expected = {'method': method, 'seed': seed, 'selection_sha256': selection_sha, 'plan_sha256': plan_hash}
            if any(ident.get(k) != v or receipt.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Training identity mismatch: {runid}')
            if (ident['recipe']['steps'] != [615] or record['weight_sha256']['615'] != weight_hash
                    or receipt['weight_sha256'] != weight_hash or receipt['model_config_sha256'] != config_hash
                    or receipt['training_record_sha256'] != sha(record_path)
                    or read(ckpt / 'trainer_state.json')['global_step'] != 615):
                raise ValueError(f'Checkpoint provenance mismatch: {runid}')
            run = {'runid': runid, 'method': method, 'seed': seed, 'checkpoint': ckpt,
                   'identity': ident, 'selection_sha256': selection_sha, 'weight_sha256': weight_hash,
                   'config_sha256': config_hash, 'training_record_sha256': sha(record_path),
                   'original_evaluation_sha256': sha(receipt_path)}
            pair.append(run)
            runs.append(run)
        for key in ('prefix_sha256', 'order_sha256', 'selection_sha256', 'model_revision', 'base_config_sha256'):
            if pair[0]['identity'][key] != pair[1]['identity'][key]:
                raise ValueError(f'Pair mismatch for seed {seed}: {key}')
    return runs, sorted(used), plan_hash


def prepare(args, root_eval, evaluation, shared):
    sha = shared.previous.file_hash
    data, snapshot = shared.old.read_data()
    runs, used, plan_hash = load_runs(args.repo, evaluation, shared, snapshot, len(data['pool']))
    source = read(args.repo / 'experiments/16_root_selection/dynasent_source.json')
    datasets = root_eval.load_source(args.archive, source, sha)
    tokenizer = AutoTokenizer.from_pretrained(str(args.repo / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
    prep = shared.study_prepare
    references = [data['pool']['sentence'][i] for i in used]
    manifest = {
        'protocol_version': 1,
        'hypothesis': 'Fixed final-epoch late SAM vs AdamW on binary official DynaSent test rounds.',
        'seeds': list(SEEDS), 'methods': list(METHODS), 'training_plan_sha256': plan_hash,
        'source': source, 'max_length': MAX_LENGTH, 'batch_size': BATCH_SIZE, 'decision': 'binary_logit_argmax',
        'brier_definition': 'mean((P(positive)-binary_label)^2); lower is better',
        'clean_definition': 'Exclude normalized exact match or shared 8-word sequence against union of five training selections.',
        'reference_union_n': len(used), 'pad_token_id': tokenizer.pad_token_id,
        'runs': [{k: v for k, v in run.items() if k != 'checkpoint'} for run in runs], 'datasets': {},
        'warning': 'DynaSent tests were used previously in the project; neither a new hidden test nor evidence of causal generalization.',
    }
    for name, dataset in datasets.items():
        clean, overlap = evaluation.common_mask(dataset['texts'], references, shared)
        if not np.any(clean):
            raise ValueError('Empty clean subset')
        arrays = prep.pack(tokenizer, dataset['texts'], dataset['labels'], dataset['row_ids'], clean,
                           [False] * len(clean), MAX_LENGTH)
        arrays['source_ids'] = np.asarray(dataset['source_ids'])
        rows = dataset['row_ids']
        manifest['datasets'][name] = {
            'member': dataset['member'], 'n': len(rows), 'n_clean': int(clean.sum()),
            'label_counts': dict(sorted(Counter(dataset['labels']).items())),
            'truncated': int(arrays['truncated'].sum()), 'array_sha256': prep.digest_arrays(arrays),
            'exact_source_rows': [rows[i] for i in overlap['exact_ids']],
            'shared_8gram_source_rows': [rows[i] for i in overlap['shared_8gram_ids']],
            'excluded_source_rows': [rows[i] for i in overlap['removed_ids']],
        }
        datasets[name] = arrays
    manifest = json.loads(json.dumps(manifest))
    path = args.output / 'manifest.json'
    if path.exists():
        if read(path) != manifest:
            raise ValueError('Frozen protocol, source, model or inputs have changed')
    elif args.prepare_only:
        write(path, manifest)
    else:
        raise ValueError('Run --prepare-only to freeze protocol and inputs before inference')
    print('DynaSent inputs:', {k: (v['n'], v['n_clean'], v['truncated']) for k, v in manifest['datasets'].items()}, flush=True)
    return runs, datasets, manifest


def score(shared, arrays, logits, probability):
    prediction = logits.argmax(axis=1).astype(np.uint8)
    result = {}
    for name, mask in [('all', np.ones(len(prediction), dtype=bool)), ('clean', arrays['clean'])]:
        metrics = shared.binary_score(arrays['labels'], prediction, mask)
        y = arrays['labels'][mask].astype(np.float64)
        p = probability[mask].astype(np.float64)
        metrics['brier'] = float(np.mean((p - y) ** 2))
        result[name] = metrics
    return result


def evaluate(run, datasets, manifest, shared, checkpoint_eval, args):
    sha = shared.previous.file_hash
    model = None
    outcomes = {}
    for name, arrays in datasets.items():
        target = args.output / 'runs' / run['runid'] / name
        metadata_path, predictions_path = target / 'metadata.json', target / 'predictions.npz'
        expected = {
            'runid': run['runid'], 'method': run['method'], 'seed': run['seed'],
            'checkpoint_sha256': run['weight_sha256'], 'checkpoint_config_sha256': run['config_sha256'],
            'training_record_sha256': run['training_record_sha256'], 'selection_sha256': run['selection_sha256'],
            'input_sha256': manifest['datasets'][name]['array_sha256'],
            'manifest_sha256': sha(args.output / 'manifest.json'), 'dataset': name,
        }
        if not metadata_path.exists():
            if args.verify_only:
                raise ValueError(f'Missing predictions: {run["runid"]}/{name}')
            if model is None:
                model = AutoModelForSequenceClassification.from_pretrained(
                    str(run['checkpoint']), attn_implementation='sdpa', local_files_only=True).to(args.device).eval()
            start = time.monotonic()
            with torch.inference_mode():
                logits = checkpoint_eval.infer_logits(model, arrays, manifest['pad_token_id'], args.device)
            if logits.shape != (len(arrays['labels']), 2) or not np.all(np.isfinite(logits)):
                raise ValueError(f'Invalid logits: {run["runid"]}/{name}')
            probability = torch.softmax(torch.from_numpy(logits), dim=1)[:, 1].numpy()
            if not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1)):
                raise ValueError(f'Invalid probability: {run["runid"]}/{name}')
            prediction = logits.argmax(axis=1).astype(np.uint8)
            target.mkdir(parents=True, exist_ok=True)
            tmp = predictions_path.with_suffix('.npz.tmp')
            with tmp.open('wb') as file:
                np.savez_compressed(file, **{key: arrays[key] for key in FIELDS}, prediction=prediction, p_positive=probability, logits=logits)
            tmp.replace(predictions_path)
            write(metadata_path, {**expected, 'prediction_sha256': sha(predictions_path),
                                  'device': args.device, 'torch': torch.__version__,
                                  'seconds': time.monotonic() - start, 'scores': score(shared, arrays, logits, probability)})
            print('Evaluated', run['runid'], name, flush=True)
        metadata = read(metadata_path)
        if any(metadata.get(k) != v for k, v in expected.items()) or metadata['prediction_sha256'] != sha(predictions_path):
            raise ValueError(f'Prediction provenance mismatch: {run["runid"]}/{name}')
        with np.load(predictions_path, allow_pickle=False) as saved:
            if any(not np.array_equal(saved[k], arrays[k]) for k in FIELDS):
                raise ValueError(f'Prediction rows mismatch: {run["runid"]}/{name}')
            probability, prediction, logits = saved['p_positive'], saved['prediction'], saved['logits']
            if (logits.shape != (len(arrays['labels']), 2) or not np.all(np.isfinite(logits))
                    or not np.array_equal(probability, torch.softmax(torch.from_numpy(logits), dim=1)[:, 1].numpy())
                    or probability.shape != arrays['labels'].shape
                    or not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1))
                    or not np.array_equal(prediction, logits.argmax(axis=1).astype(np.uint8))):
                raise ValueError('Invalid saved predictions')
        outcomes[name] = score(shared, arrays, logits, probability)
        if outcomes[name] != metadata['scores']:
            raise ValueError('Saved and recomputed metrics differ')
    if model is not None:
        del model
        if args.device == 'mps':
            torch.mps.empty_cache()
        elif args.device == 'cuda':
            torch.cuda.empty_cache()
    return outcomes


def summarize(outcomes, args):
    summary = {'seeds': list(SEEDS), 'difference': 'late_sam - adamw', 'datasets': {}}
    rows = []
    for dataset in ('round1', 'round2'):
        summary['datasets'][dataset] = {}
        for subset in ('all', 'clean'):
            block = {'methods': {}, 'paired': {}}
            for method in METHODS:
                values = [outcomes[(method, seed)][dataset][subset] for seed in SEEDS]
                block['methods'][method] = {
                    metric: {'mean': float(np.mean([v[metric] for v in values])),
                             'sd': float(np.std([v[metric] for v in values], ddof=1))} for metric in METRICS}
                for seed, value in zip(SEEDS, values):
                    rows.append({'dataset': dataset, 'subset': subset, 'method': method, 'seed': seed, **value})
            for metric in METRICS:
                diffs = np.array([outcomes[('late_sam', seed)][dataset][subset][metric] -
                                  outcomes[('adamw', seed)][dataset][subset][metric] for seed in SEEDS])
                mean = float(diffs.mean())
                half = float(student_t.ppf(.975, len(SEEDS) - 1) * diffs.std(ddof=1) / np.sqrt(len(SEEDS)))
                block['paired'][metric] = {'mean_difference': mean, 'seed_t_interval_95': [mean - half, mean + half],
                                           'difference_by_seed': dict(zip(SEEDS, diffs.tolist()))}
            summary['datasets'][dataset][subset] = block
    write(args.output / 'summary.json', summary)
    tmp = args.output / 'per_seed.csv.tmp'
    with tmp.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(args.output / 'per_seed.csv')
    print('Verified 10 models x 2 rounds, summary:', args.output / 'summary.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('mps', 'cuda', 'cpu'), default='mps')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.prepare_only and args.verify_only:
        parser.error('Choose either --prepare-only or --verify-only')
    args.repo = args.repo.resolve()
    args.output = (args.output or args.repo / 'results/dynasent_sam').resolve()
    root_eval = load_module('root_dynasent_eval', args.repo / 'experiments/16_root_selection/evaluate_dynasent.py')
    evaluation = load_module('root_selection_eval', args.repo / 'experiments/16_root_selection/evaluate.py')
    shared = evaluation.load_shared_evaluation(args.repo)
    checkpoint_eval = load_module('checkpoint_eval', args.repo / 'experiments/17_checkpoint_average/evaluate.py')
    if checkpoint_eval.BATCH_SIZE != BATCH_SIZE:
        raise ValueError('Inference batch size mismatch')
    runs, datasets, manifest = prepare(args, root_eval, evaluation, shared)
    if args.prepare_only:
        return
    outcomes = {(r['method'], r['seed']): evaluate(r, datasets, manifest, shared, checkpoint_eval, args) for r in runs}
    summarize(outcomes, args)


if __name__ == '__main__':
    main()
