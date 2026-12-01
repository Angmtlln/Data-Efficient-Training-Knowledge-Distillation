"""Copy the six baseline selections from Sonya's completed runs, unchanged."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys


SOURCE_COMMIT = '9d77d3a12ea87749b4425f22a7159e496cb91498'
SOURCE_EXPERIMENT = 'experiments/06_root_pair_training'
SOURCE_RESULTS = 'results/root_pairs'
RUNS = {
    'roots': {
        1103: '1106c6131f6d',
        1201: '3f64a4217820',
        1301: 'a13c7cf94a85',
    },
    'mixed_independent': {
        1103: '1862cca5d45d',
        1201: '5d3ec7db72a6',
        1301: '40394e76d9e8',
    },
}
BUDGET = 6534


def archive_file(repo, path):
    return subprocess.check_output(
        ['git', '-C', str(repo), 'show', f'{SOURCE_COMMIT}:{path}']
    )


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(subprocess.check_output(
        ['git', '-C', str(args.repo), 'rev-parse', '--show-toplevel'], text=True
    ).strip())
    source_bundle = json.loads(archive_file(repo, f'{SOURCE_RESULTS}/executed_bundle_SHA256.json'))
    sys.path.insert(0, str(repo / 'experiments/01_cpu_selection/code'))
    from common import digest, dump, read_data

    dataset, snapshot = read_data()
    archived_spec = archive_file(repo, f'{SOURCE_EXPERIMENT}/dataset_spec.json')
    require(sha256(archived_spec) == source_bundle['dataset_spec.json'], 'Archived dataset spec hash mismatch')
    require(json.loads(archived_spec) == snapshot, 'Local dataset snapshot differs from archived spec')
    archived_config = archive_file(repo, f'{SOURCE_EXPERIMENT}/config.json')
    require(sha256(archived_config) == source_bundle['config.json'], 'Archived training config hash mismatch')
    config = json.loads(archived_config)
    pool = dataset['pool']
    texts, labels = pool['sentence'], pool['label']
    glue_labels = dataset['test']['label']
    saved_selections = {}
    provenance = {
        'source_commit': SOURCE_COMMIT,
        'source_results': SOURCE_RESULTS,
        'snapshot': snapshot,
        'dataset_spec_sha256': sha256(archived_spec),
        'training_config_sha256': sha256(archived_config),
        'training_config': config,
        'validation_policy': 'Highest accuracy on legacy internal val of 2,000 rows, evaluated after each epoch.',
        'evaluation_split': 'GLUE validation (872 examples)',
        'runs': [],
    }

    for method, seeds in RUNS.items():
        for seed, suffix in seeds.items():
            name = f'{method}__s{seed}.json'
            run_id = f'{method}__ss{seed}__ts{seed}__{suffix}'
            run_path = f'{SOURCE_RESULTS}/runs/{run_id}'
            selection_path = f'{run_path}/selection.json'
            raw = archive_file(repo, selection_path)
            selection = json.loads(raw)
            declared_path = f'selections/{name}'
            declared = archive_file(repo, f'{SOURCE_EXPERIMENT}/{declared_path}')
            require(sha256(declared) == source_bundle[declared_path], f'{name}: declared SHA-256 mismatch')
            require(selection == json.loads(declared), f'{name}: archive differs from declared selection')
            selection_hash = selection['sha256']
            require(digest({k: v for k, v in selection.items() if k != 'sha256'}) == selection_hash,
                    f'{name}: manifest hash mismatch')
            require(selection['pool_sha256'] == snapshot['splits']['pool']['sha256'], f'{name}: local pool differs')
            require(selection['name'] == method and selection['selection_seed'] == seed,
                    f'{name}: unexpected method or seed')
            indices = selection['indices']
            require(len(indices) == len(set(indices)) == BUDGET, f'{name}: wrong budget or duplicate index')
            require(0 <= min(indices) and max(indices) < len(texts), f'{name}: out-of-bounds index')
            normalized = {' '.join(texts[i].casefold().split()) for i in indices}
            require(len(normalized) == BUDGET, f'{name}: duplicate normalized text')
            pairs = selection['pairs']
            require(len(pairs) == (111 if method == 'mixed_independent' else 0), f'{name}: wrong pair count')
            require(selection['batch_mode'] == 'independent' and selection['rank_weight'] == 0,
                    f'{name}: expected ordinary classification')

            identity_raw = archive_file(repo, f'{run_path}/identity.json')
            identity = json.loads(identity_raw)
            require(identity['selection_sha256'] == selection_hash and identity['seed'] == seed
                    and not identity['pilot'] and digest(identity)[:12] == suffix
                    and identity['config'] == config, f'{name}: unexpected archived run identity')
            metrics_raw = archive_file(repo, f'{run_path}/metrics.json')
            metrics = json.loads(metrics_raw)
            require(metrics['selection_sha256'] == selection_hash and metrics['training_seed'] == seed
                    and metrics['split'] == 'test' and not metrics['pilot'], f'{name}: mismatched archived metrics')
            best_step = int(metrics['best_checkpoint'].rsplit('-', 1)[-1])
            evaluation_log = [row for row in metrics['log_history'] if 'eval_accuracy' in row]
            best = max(evaluation_log, key=lambda row: row['eval_accuracy'])
            require(best['step'] == best_step, f'{name}: unexpected archived checkpoint policy')
            prediction_raw = archive_file(repo, f'{run_path}/predictions.csv')
            predictions = list(csv.DictReader(io.StringIO(prediction_raw.decode('utf-8'))))
            require([int(row['label']) for row in predictions] == glue_labels, f'{name}: GLUE labels differ')
            correct = sum(int(row['label']) == int(row['prediction']) for row in predictions)
            require(abs(correct / len(glue_labels) - metrics['metrics']['accuracy']) < 1e-12,
                    f'{name}: archived predictions disagree with reported accuracy')
            environment_raw = archive_file(repo, f'{run_path}/environment.json')
            saved_selections[name] = raw, selection
            provenance['runs'].append({
                'method': method,
                'seed': seed,
                'run_path': run_path,
                'selection_sha256': selection_hash,
                'selection_file_sha256': sha256(raw),
                'identity_file_sha256': sha256(identity_raw),
                'metrics_file_sha256': sha256(metrics_raw),
                'predictions_file_sha256': sha256(prediction_raw),
                'environment': json.loads(environment_raw),
                'environment_file_sha256': sha256(environment_raw),
                'size': len(indices),
                'class_counts': dict(sorted(Counter(int(labels[i]) for i in indices).items())),
                'best_validation_accuracy': best['eval_accuracy'],
                'best_epoch': best['epoch'],
                'best_step': best_step,
                'archived_glue_correct': correct,
                'archived_glue_accuracy': metrics['metrics']['accuracy'],
                'archived_glue_macro_f1': metrics['metrics']['macro_f1'],
            })

    for seed in RUNS['roots']:
        roots = set(saved_selections[f'roots__s{seed}.json'][1]['indices'])
        mixed_selection = saved_selections[f'mixed_independent__s{seed}.json'][1]
        mixed = set(mixed_selection['indices'])
        parents, children = (set(items) for items in zip(*mixed_selection['pairs']))
        require(parents <= roots & mixed and children == mixed - roots and len(roots - mixed) == 111,
                f'{seed}: archived pairs do not match selection differences')
        require(Counter(labels[i] for i in roots) == Counter(labels[i] for i in mixed),
                f'{seed}: archived class quotas differ')

    selections_dir = args.output / 'selections'
    selections_dir.mkdir(parents=True, exist_ok=True)
    for name, (raw, _) in saved_selections.items():
        path = selections_dir / name
        if path.exists():
            require(path.read_bytes() == raw, f'{path}: differs from exact archived file')
        else:
            path.write_bytes(raw)
    dump(args.output / 'provenance.json', provenance)
    print(f'Verified and materialized {len(saved_selections)} exact selections in {selections_dir}.')


if __name__ == '__main__':
    main()
