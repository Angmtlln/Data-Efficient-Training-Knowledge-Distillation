"""Verify the frozen paired continuations before evaluating their final checkpoints."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path


SEEDS = [1709, 1811, 1901, 2003, 2111]
METHODS = ('adamw', 'late_sam')
SOURCE_COMMIT = 'e220944b1ebb31f49911c6bd8a8efe22cb8bb2c5'
BUDGET = 6534
REFERENCE = {'correct': [826, 827, 825], 'n': 872}
TRAINING = dict(epochs=3, shared_epochs=2, batch_size=32, learning_rate=5e-5,
                weight_decay=.01, warmup_steps=36, max_length=64)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_plan(path):
    plan = read_json(path)
    if (plan['seeds'] != SEEDS or plan['budget'] != BUDGET or plan['reference'] != REFERENCE
            or any(plan['training'].get(k) != v for k, v in TRAINING.items())
            or plan['sam'] != {'rho': .05, 'start_epoch': 3}):
        raise ValueError('Late-SAM plan differs from the frozen comparison.')
    return plan


def verify_training(repo, plan_path, output, snapshot, digest):
    config = repo / 'experiments/01_cpu_selection/config.json'
    provenance = read_json(output / 'selection_provenance.json')
    pool, validation = (snapshot['splits'][name] for name in ('pool', 'val'))
    if (provenance['pool_sha256'] != pool['sha256'] or provenance['val_sha256'] != validation['sha256']
            or provenance['source_commit'] != SOURCE_COMMIT or provenance['lexical_root_count'] != 6670
            or set(provenance['selections']) != {str(seed) for seed in SEEDS}
            or set(provenance['verified_ordered_archive_sha256']) != {str(seed) for seed in range(10)}):
        raise ValueError('Frozen lexical-selection provenance differs.')
    frozen = {
        'plan_sha256': sha256(plan_path),
        'base_config_sha256': sha256(config),
        'trainer_sha256': sha256(plan_path.with_name('train.py')),
        'model_revision': read_json(config)['model_revision'],
    }
    pending = [f'{method}__s{seed}' for seed in SEEDS for method in METHODS
               if not (output / 'runs' / f'{method}__s{seed}.json').is_file()]
    if pending:
        raise SystemExit('Training completion records are pending: ' + ', '.join(pending))
    runs, training_indices, environments = {}, set(), set()
    steps = math.ceil(BUDGET / TRAINING['batch_size'])
    for seed in SEEDS:
        selection = read_json(output / 'selections' / f'lexical__s{seed}.json')
        selection_hash = selection.pop('sha256')
        indices = selection['indices']
        if (selection_hash != provenance['selections'][str(seed)] or digest(selection) != selection_hash
                or selection['name'] != 'lexical' or selection['selection_seed'] != seed
                or selection['pool_sha256'] != pool['sha256']
                or selection['provenance']['source_commit'] != SOURCE_COMMIT
                or selection['provenance']['val_sha256'] != validation['sha256']
                or len(indices) != BUDGET or len(set(indices)) != BUDGET
                or any(type(i) is not int or not 0 <= i < pool['n'] for i in indices)):
            raise ValueError(f'Training selection mismatch: {seed}')
        training_indices.update(indices)
        order_path = output / 'orders' / f's{seed}.json'
        order = read_json(order_path)
        if (order['seed'] != seed or len(order['indices']) != BUDGET
                or any(type(i) is not int for i in order['indices'])
                or set(order['indices']) != set(indices)):
            raise ValueError(f'Epoch-3 order is not a permutation of the frozen selection: {seed}')
        order_hash = sha256(order_path)
        prefix_hashes = set()
        prefix_histories = []
        for method in METHODS:
            runid = f'{method}__s{seed}'
            receipt = output / 'runs' / f'{runid}.json'
            record = read_json(receipt)
            checkpoints = repo / 'outputs/late_sam/checkpoints' / runid
            identity = record['identity']
            expected = {**frozen, 'method': method, 'seed': seed,
                        'selection_sha256': selection_hash, 'order_sha256': order_hash,
                        'device': 'mps', 'recipe': {'steps': [615]}}
            if any(identity.get(key) != value for key, value in expected.items()):
                raise ValueError(f'Training identity mismatch: {runid}')
            prefix = identity['prefix_sha256']
            if len(prefix) != 64 or any(c not in '0123456789abcdef' for c in prefix):
                raise ValueError(f'Invalid shared-prefix SHA-256: {runid}')
            prefix_hashes.add(prefix)
            history = record['log_history']
            if ([row['epoch'] for row in history] != [1, 2, 3]
                    or any(row['steps'] != steps or not math.isfinite(row['loss']) for row in history)
                    or history[-1]['rho'] != (.05 if method == 'late_sam' else 0.0)):
                raise ValueError(f'Training history mismatch: {runid}')
            prefix_histories.append(history[:2])
            environments.add(tuple(identity[key] for key in ('torch', 'transformers', 'platform')))
            checkpoint = checkpoints / 'checkpoint-615'
            state = read_json(checkpoint / 'trainer_state.json')
            hashes = record['weight_sha256']
            if (set(hashes) != {'615'} or state['global_step'] != 615 or state['max_steps'] != 615
                    or state['epoch'] != 3 or sha256(checkpoint / 'model.safetensors') != hashes['615']):
                raise ValueError(f'Training checkpoint mismatch: {runid}')
            runs[method, seed] = {
                'identity': identity, 'record_sha256': sha256(receipt),
                'checkpoints': checkpoints, 'weight_hashes': hashes,
            }
        if len(prefix_hashes) != 1 or prefix_histories[0] != prefix_histories[1]:
            raise ValueError(f'Paired continuations start from different epoch-2 states: {seed}')
    if len(runs) != 10 or len(environments) != 1:
        raise ValueError('Expected ten completed runs in one training environment.')
    return runs, sorted(training_indices), frozen['plan_sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--sst-test', type=Path, help='Pinned plaintext open SST test source.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true', help='Verify training before opening evaluation rows.')
    mode.add_argument('--verify-only', action='store_true', help='Verify existing predictions without running inference.')
    parser.add_argument('--device', choices=('mps', 'cuda', 'cpu'))
    args = parser.parse_args()
    if args.sst_test is None and not args.check_only:
        parser.error('--sst-test is required outside --check-only')
    repo = args.repo.resolve()
    output = repo / 'results/late_sam'
    previous = load_module('checkpoint_evaluate', repo / 'experiments/17_checkpoint_average/evaluate.py')
    previous.torch.set_num_threads(1)
    legacy = load_module('root_selection_evaluate', repo / 'experiments/16_root_selection/evaluate.py')
    shared = legacy.load_shared_evaluation(repo)
    plan_path = repo / 'experiments/19_late_sam/plan.json'
    read_plan(plan_path)
    base_snapshot = read_json(repo / 'experiments/01_cpu_selection/data/snapshot.json')
    runs, indices, plan_hash = verify_training(repo, plan_path, output, base_snapshot, shared.old.digest)
    print('Verified all ten runs, five shared prefixes and epoch-3 orders, and final weights.', flush=True)
    if args.check_only:
        return
    data, snapshot = shared.old.read_data()
    if snapshot != base_snapshot:
        raise ValueError('Dataset snapshot changed during verification.')
    inputs, manifest = previous.prepare_inputs(repo, data, snapshot, indices, args.sst_test, legacy, shared)
    manifest['plan_sha256'] = plan_hash
    manifest['selection_provenance_sha256'] = sha256(output / 'selection_provenance.json')
    path = output / 'evaluation/manifest.json'
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError('Evaluation inputs differ from the saved manifest.')
    elif args.verify_only:
        raise ValueError('Missing evaluation manifest.')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        previous.write_json(path, manifest)
    for seed in SEEDS:
        for method in METHODS:
            previous.evaluate_model(method, seed, method, False, runs[method, seed],
                                    inputs, manifest, repo, output, args, shared, None)


if __name__ == '__main__':
    main()
