"""Verify all ten training runs before evaluating the two fixed final checkpoints."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


SEEDS = [1709, 1811, 1901, 2003, 2111]
METHODS = ('roots', 'mixed_independent')
BUDGET = 6534
REFERENCE = {'correct': [826, 827, 825], 'n': 872}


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
    expected_runs = {
        method: {'selection': method, 'epochs': 3, 'batch_size': 32,
                 'learning_rate': 5e-5, 'weight_decay': .01, 'steps': [615]}
        for method in METHODS
    }
    if (plan['seeds'] != SEEDS or plan['budget'] != BUDGET
            or plan['reference'] != REFERENCE or plan['runs'] != expected_runs):
        raise ValueError('Replication plan differs from the frozen comparison.')
    return plan


def verify_training(repo, plan, plan_path, output, snapshot, shared):
    base = repo / 'experiments/01_cpu_selection'
    config_path = base / 'config.json'
    provenance = read_json(output / 'replication_provenance.json')
    pool = snapshot['splits']['pool']
    if (provenance['pool_sha256'] != pool['sha256']
            or provenance['source_commit'] != '9d77d3a12ea87749b4425f22a7159e496cb91498'
            or provenance['verified_historical_seeds'] != [1103, 1201, 1301]
            or [r['seed'] for r in provenance['generated_runs']] != SEEDS):
        raise ValueError('Frozen selection provenance differs.')
    original_trainer = repo / 'experiments/17_checkpoint_average/train.py'
    if sha256(original_trainer) != plan['trainer_source_sha256']:
        raise ValueError('Underlying trainer differs from the frozen plan.')
    frozen = {
        'plan_sha256': sha256(plan_path),
        'base_config_sha256': sha256(config_path),
        'trainer_sha256': sha256(plan_path.with_name('train.py')),
        'model_revision': read_json(config_path)['model_revision'],
    }
    pending = [f'{method}__s{seed}' for seed in SEEDS for method in METHODS
               if not (output / 'runs' / f'{method}__s{seed}.json').is_file()]
    if pending:
        raise SystemExit('Training completion records are pending: ' + ', '.join(pending))
    runs, all_indices, environments = {}, set(), set()
    for generated in provenance['generated_runs']:
        seed = generated['seed']
        selections = {}
        for method in METHODS:
            runid = f'{method}__s{seed}'
            selection = read_json(output / 'selections' / f'{runid}.json')
            digest = selection.pop('sha256')
            indices = selection['indices']
            if (digest != generated['selection_sha256'][method] or shared.old.digest(selection) != digest
                    or selection['pool_sha256'] != pool['sha256'] or selection['name'] != method
                    or selection['selection_seed'] != seed
                    or selection['source_sha256'] != provenance['source_input_sha256']['sst_train.parquet']
                    or selection['review_sha256'] != provenance['review_sha256']
                    or len(indices) != BUDGET or len(set(indices)) != BUDGET
                    or any(type(i) is not int or not 0 <= i < pool['n'] for i in indices)):
                raise ValueError(f'Training selection mismatch: {runid}')
            selections[method] = selection
            all_indices.update(indices)
            run_path = output / 'runs' / f'{runid}.json'
            record = read_json(run_path)
            checkpoints = repo / 'outputs/root_replication/checkpoints' / runid
            expected = {**frozen, 'method': method, 'seed': seed,
                        'recipe': plan['runs'][method], 'selection_sha256': digest}
            identity = record['identity']
            if (identity != read_json(checkpoints / 'identity.json')
                    or any(identity.get(key) != value for key, value in expected.items())):
                raise ValueError(f'Training identity mismatch: {runid}')
            environments.add(tuple(identity[key] for key in ('torch', 'transformers', 'platform')))
            checkpoint = checkpoints / 'checkpoint-615'
            state = read_json(checkpoint / 'trainer_state.json')
            hashes = record['weight_sha256']
            if (set(hashes) != {'615'} or state['global_step'] != 615 or state['max_steps'] != 615
                    or sha256(checkpoint / 'model.safetensors') != hashes['615']):
                raise ValueError(f'Training checkpoint mismatch: {runid}')
            runs[method, seed] = {
                'identity': expected, 'record_sha256': sha256(run_path),
                'checkpoints': checkpoints, 'weight_hashes': hashes,
            }
        roots = set(selections['roots']['indices'])
        mixed = set(selections['mixed_independent']['indices'])
        pairs = selections['mixed_independent']['pairs']
        parents, children = (set(indices) for indices in zip(*pairs))
        if (len(pairs) != 111 or len(parents) != 111 or selections['roots']['pairs']
                or not parents <= roots & mixed or children != mixed - roots
                or len(roots - mixed) != 111 or sum(generated['class_counts'].values()) != BUDGET):
            raise ValueError(f'Control and mixed selections do not match for seed {seed}.')
    if len(runs) != 10 or len(environments) != 1:
        raise ValueError('Expected ten completed runs in one training environment.')
    return runs, sorted(all_indices), frozen['plan_sha256']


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
    experiment = repo / 'experiments/18_root_replication'
    output = repo / 'results/root_replication'
    previous = load_module('checkpoint_evaluate', repo / 'experiments/17_checkpoint_average/evaluate.py')
    previous.torch.set_num_threads(1)
    legacy = load_module('root_selection_evaluate', repo / 'experiments/16_root_selection/evaluate.py')
    shared = legacy.load_shared_evaluation(repo)
    plan_path = experiment / 'plan.json'
    plan = read_plan(plan_path)
    base_snapshot = read_json(repo / 'experiments/01_cpu_selection/data/snapshot.json')
    runs, training_indices, plan_hash = verify_training(repo, plan, plan_path, output, base_snapshot, shared)
    print('Verified all ten training runs and final checkpoint weights.', flush=True)
    if args.check_only:
        return
    data, snapshot = shared.old.read_data()
    if snapshot != base_snapshot:
        raise ValueError('Dataset snapshot changed during verification.')
    inputs, manifest = previous.prepare_inputs(repo, data, snapshot, training_indices, args.sst_test, legacy, shared)
    manifest['plan_sha256'] = plan_hash
    manifest['selection_provenance_sha256'] = sha256(output / 'replication_provenance.json')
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
