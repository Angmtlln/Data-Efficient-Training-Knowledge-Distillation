"""Freeze common test inputs, verify completed training, and save paired predictions."""

import argparse
import importlib.util
import json
import math
from pathlib import Path

SEEDS = (1709, 1811, 1901, 2003, 2111)
METHODS = ('adamw', 'late_sam')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_selections(repo, shared, snapshot):
    result = repo / 'results/selection_sam'
    old = repo / 'results/late_sam'
    provenance = read(result / 'selection_provenance.json')
    old_provenance = read(old / 'selection_provenance.json')
    pool = snapshot['splits']['pool']
    all_indices = set()
    hashes = {}
    for selection_name, directory, source in [('random', result, provenance), ('root', old, old_provenance)]:
        for seed in SEEDS:
            selection = read(directory / 'selections' / f'lexical__s{seed}.json')
            selection_hash = selection.pop('sha256')
            indices = selection['indices']
            if (shared.old.digest(selection) != selection_hash
                    or source['selections'][str(seed)] != selection_hash
                    or selection['pool_sha256'] != pool['sha256']
                    or selection['selection_seed'] != seed or len(indices) != 6534
                    or len(set(indices)) != 6534
                    or any(type(i) is not int or i < 0 or i >= pool['n'] for i in indices)):
                raise ValueError(f'Invalid {selection_name} selection for seed {seed}')
            hashes[f'{selection_name}__s{seed}'] = selection_hash
            all_indices.update(indices)
    return sorted(all_indices), hashes


def verify_random_training(repo, snapshot, previous, selection_hashes):
    output = repo / 'results/selection_sam'
    experiment = repo / 'experiments/23_selection_sam'
    modeldir = repo / 'outputs/selection_sam/checkpoints'
    plan_path = experiment / 'plan.json'
    plan = read(plan_path)
    old_plan_path = repo / 'experiments/19_late_sam/plan.json'
    old_plan = read(old_plan_path)
    if (plan['source_plan_sha256'] != previous.sha256(old_plan_path)
            or plan['source_trainer_sha256'] != previous.sha256(old_plan_path.with_name('train.py'))):
        raise ValueError('Archived trainer or plan changed after training')
    for field in ('training', 'sam', 'seeds', 'budget'):
        if plan[field] != old_plan[field]:
            raise ValueError(f'Training plan differs from exp19: {field}')
    expected_base = {
        'plan_sha256': previous.sha256(plan_path),
        'base_config_sha256': previous.sha256(repo / 'experiments/01_cpu_selection/config.json'),
        'trainer_sha256': previous.sha256(experiment / 'train.py'),
        'model_revision': read(repo / 'experiments/01_cpu_selection/config.json')['model_revision'],
        'device': 'mps', 'recipe': {'steps': [615]},
    }
    runs = {}
    environments = set()
    for seed in SEEDS:
        indices = read(output / 'selections' / f'lexical__s{seed}.json')['indices']
        order_path = output / 'orders' / f's{seed}.json'
        order = read(order_path)
        if order['seed'] != seed or len(order['indices']) != 6534 or set(order['indices']) != set(indices):
            raise ValueError(f'Invalid epoch-3 order: {seed}')
        prefixes, histories = set(), []
        for method in METHODS:
            runid = f'{method}__s{seed}'
            receipt = output / 'runs' / f'{runid}.json'
            record = read(receipt)
            ident = record['identity']
            expected = {**expected_base, 'method': method, 'seed': seed,
                        'selection_sha256': selection_hashes[f'random__s{seed}'],
                        'order_sha256': previous.sha256(order_path)}
            if any(ident.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Invalid training identity: {runid}')
            prefix = ident['prefix_sha256']
            if len(prefix) != 64 or any(c not in '0123456789abcdef' for c in prefix):
                raise ValueError(f'Invalid prefix hash: {runid}')
            prefixes.add(prefix)
            history = record['log_history']
            if ([x['epoch'] for x in history] != [1, 2, 3]
                    or any(x['steps'] != 205 or not math.isfinite(x['loss']) for x in history)
                    or history[-1]['rho'] != (0.05 if method == 'late_sam' else 0.0)):
                raise ValueError(f'Invalid training history: {runid}')
            histories.append(history[:2])
            environments.add(tuple(ident[k] for k in ('torch', 'transformers', 'platform')))
            checkpoint = modeldir / runid / 'checkpoint-615'
            state = read(checkpoint / 'trainer_state.json')
            hashes = record['weight_sha256']
            if (set(hashes) != {'615'} or state != {'global_step': 615, 'max_steps': 615, 'epoch': 3}
                    or hashes['615'] != previous.sha256(checkpoint / 'model.safetensors')):
                raise ValueError(f'Invalid final checkpoint: {runid}')
            runs[method, seed] = {'identity': ident, 'record_sha256': previous.sha256(receipt),
                                  'checkpoints': modeldir / runid, 'weight_hashes': hashes}
        if len(prefixes) != 1 or histories[0] != histories[1]:
            raise ValueError(f'Final branches do not share an epoch-2 prefix: {seed}')
    if len(environments) != 1:
        raise ValueError('Random experiments were trained in different environments')
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--sst-test', type=Path, required=True)
    parser.add_argument('--device', choices=('mps', 'cuda', 'cpu'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = repo / 'results/selection_sam'
    exp19 = load('late_sam_evaluate', repo / 'experiments/19_late_sam/evaluate.py')
    previous = load('average_evaluate', repo / 'experiments/17_checkpoint_average/evaluate.py')
    legacy = load('root_selection_evaluate', repo / 'experiments/16_root_selection/evaluate.py')
    shared = legacy.load_shared_evaluation(repo)
    previous.torch.set_num_threads(1)
    data, snapshot = shared.old.read_data()
    indices, hashes = verify_selections(repo, shared, snapshot)
    inputs, manifest = previous.prepare_inputs(repo, data, snapshot, indices, args.sst_test, legacy, shared)
    manifest.update({'plan_sha256': exp19.sha256(repo / 'experiments/23_selection_sam/plan.json'),
                     'selection_sha256': hashes,
                     'root_selection_provenance_sha256': exp19.sha256(repo / 'results/late_sam/selection_provenance.json'),
                     'random_selection_provenance_sha256': exp19.sha256(output / 'selection_provenance.json'),
                     'mask_definition': 'exclude exact and shared 8-gram overlaps against union of all root and random training selections'})
    manifest_path = output / 'evaluation/manifest.json'
    if manifest_path.exists():
        if read(manifest_path) != manifest:
            raise ValueError('Frozen evaluation input manifest differs')
    elif args.verify_only:
        raise ValueError('Missing frozen evaluation manifest')
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        previous.write_json(manifest_path, manifest)
    if args.prepare_only:
        print('Frozen evaluation inputs and common clean mask. No predictions computed.')
        return
    random_runs = verify_random_training(repo, snapshot, exp19, hashes)
    root_plan = repo / 'experiments/19_late_sam/plan.json'
    exp19.read_plan(root_plan)
    root_runs, _, root_plan_hash = exp19.verify_training(repo, root_plan, repo / 'results/late_sam', snapshot, shared.old.digest)
    # Audit old prediction receipts and row values before adapting their common clean mask.
    import sys
    # The archived summary imports from a generic 'evaluate' module. Other experiment
    # loaders may already have registered that name, so bind it only during import.
    old_evaluate = sys.modules.get('evaluate')
    sys.modules['evaluate'] = exp19
    try:
        old_summary = load('old_late_sam_summary', repo / 'experiments/19_late_sam/summarize.py')
    finally:
        if old_evaluate is None:
            del sys.modules['evaluate']
        else:
            sys.modules['evaluate'] = old_evaluate
    old_summary.audit(repo / 'results/late_sam', root_plan_hash, previous)
    import numpy as np
    for seed in SEEDS:
        for method in METHODS:
            root_id = f'root_{method}__s{seed}'
            old_id = f'{method}__s{seed}'
            old_path = repo / 'results/late_sam/evaluation' / f'{old_id}.npz'
            path = output / 'evaluation' / f'{root_id}.npz'
            meta_path = path.with_suffix('.json')
            run = root_runs[method, seed]
            expected = {'method': f'root_{method}', 'seed': seed, 'training_method': method,
                        'plan_sha256': root_plan_hash, 'selection_sha256': run['identity']['selection_sha256'],
                        'training_record_sha256': run['record_sha256'], 'training_weight_sha256': run['weight_hashes'],
                        'weight_sha256': run['weight_hashes']['615'],
                        'data_manifest_sha256': exp19.sha256(manifest_path),
                        'source_predictions_sha256': exp19.sha256(old_path),
                        'checkpoint_steps': [615], 'checkpoint_coefficients': [1.0]}
            rows = {}
            with np.load(old_path, allow_pickle=False) as archive:
                for name, arrays in inputs.items():
                    for field in ('row_ids', 'labels', 'truncated'):
                        if not np.array_equal(archive[f'{name}_{field}'], arrays[field]):
                            raise ValueError(f'Old and new evaluation rows differ: {root_id}/{name}/{field}')
                    rows[name] = previous.predictions(arrays, archive[f'{name}_logits'])
            if not meta_path.exists():
                if args.verify_only:
                    raise ValueError(f'Missing root predictions: {root_id}')
                temp = path.with_suffix('.npz.tmp')
                with temp.open('wb') as stream:
                    np.savez_compressed(stream, **{f'{name}_{key}': value for name, row in rows.items() for key, value in row.items()})
                temp.replace(path)
                previous.write_json(meta_path, {**expected, 'predictions_sha256': exp19.sha256(path),
                                                'scores': previous.score(rows, shared)})
            meta = read(meta_path)
            if (any(meta.get(k) != v for k, v in expected.items())
                    or meta['predictions_sha256'] != exp19.sha256(path)
                    or meta['scores'] != previous.score(rows, shared)):
                raise ValueError(f'Invalid adapted root prediction metadata: {root_id}')
            with np.load(path, allow_pickle=False) as saved:
                for name, row in rows.items():
                    for key, value in row.items():
                        if not np.array_equal(saved[f'{name}_{key}'], value):
                            raise ValueError(f'Invalid adapted root predictions: {root_id}/{name}/{key}')
            previous.evaluate_model(f'random_{method}', seed, method, False, random_runs[method, seed],
                                    inputs, manifest, repo, output, args, shared, None)
    print('Verified all 20 model predictions and common evaluation rows.')


if __name__ == '__main__':
    main()
