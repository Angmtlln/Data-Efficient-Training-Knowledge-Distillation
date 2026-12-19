"""Verify and seal one paired Late-SAM replication before its weights are pruned."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


SEEDS = [2207, 2311, 2423, 2521, 2633, 2741, 2851, 2963, 3079, 3191]
ARMS = ('adamw', 'late_sam')
ROW_FIELDS = ('row_ids', 'labels', 'clean', 'truncated')
SOURCE_COMMIT = 'e220944b1ebb31f49911c6bd8a8efe22cb8bb2c5'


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


class Evaluation:
    def __init__(self, repo):
        self.repo = repo.resolve()
        self.result = self.repo / 'results/sam_replication'
        self.evaluation = self.result / 'evaluation'
        self.experiment = self.repo / 'experiments/20_sam_replication'
        prior_exp = self.repo / 'experiments/19_late_sam'
        base = self.repo / 'experiments/01_cpu_selection'
        plan_path = self.experiment / 'plan.json'
        self.plan = read_json(plan_path)
        prior = read_json(prior_exp / 'plan.json')
        self.budget = self.plan['budget']
        if (self.plan['seeds'] != SEEDS or set(SEEDS) & set(prior['seeds']) or self.budget != 6534
                or any(self.plan[key] != prior[key] for key in ('training', 'sam', 'reference', 'budget'))
                or self.plan['trainer_source_sha256'] != sha256(prior_exp / 'train.py')
                or self.plan['selector_source_sha256'] != sha256(prior_exp / 'prepare.py')):
            raise ValueError('Replication plan or shared recipe differs from the frozen source.')
        self.frozen = {
            'plan_sha256': sha256(plan_path),
            'base_config_sha256': sha256(base / 'config.json'),
            'trainer_sha256': sha256(self.experiment / 'train.py'),
            'model_revision': read_json(base / 'config.json')['model_revision'],
        }
        self.snapshot = read_json(base / 'data/snapshot.json')
        self.previous = load_module('checkpoint_evaluate', self.repo / 'experiments/17_checkpoint_average/evaluate.py')
        self.previous.torch.set_num_threads(1)
        self.legacy = load_module('root_selection_evaluate', self.repo / 'experiments/16_root_selection/evaluate.py')
        self.shared = self.legacy.load_shared_evaluation(self.repo)
        self.selection_provenance = self.result / 'selection_provenance.json'
        self.selection_hashes, self.selections = self.verify_selections()
        self.union = sorted(set().union(*self.selections.values()))

    def verify_selections(self):
        pool, val = (self.snapshot['splits'][name] for name in ('pool', 'val'))
        provenance = read_json(self.selection_provenance)
        hashes = provenance['selections']
        if (provenance['pool_sha256'] != pool['sha256'] or provenance['val_sha256'] != val['sha256']
                or provenance['source_commit'] != SOURCE_COMMIT or provenance['lexical_root_count'] != 6670
                or set(hashes) != {str(seed) for seed in SEEDS}
                or set(provenance['verified_ordered_archive_sha256']) != {str(seed) for seed in range(10)}):
            raise ValueError('Replication selection provenance differs.')
        selections = {}
        for seed in SEEDS:
            row = read_json(self.result / 'selections' / f'lexical__s{seed}.json')
            checksum = row.pop('sha256')
            indices = row['indices']
            if (checksum != hashes[str(seed)] or self.shared.old.digest(row) != checksum
                    or row['name'] != 'lexical' or row['selection_seed'] != seed
                    or row['pool_sha256'] != pool['sha256'] or row['provenance']['val_sha256'] != val['sha256']
                    or row['provenance']['source_commit'] != SOURCE_COMMIT
                    or len(indices) != self.budget or len(set(indices)) != self.budget
                    or any(type(i) is not int or not 0 <= i < pool['n'] for i in indices)):
                raise ValueError(f'Invalid frozen training data for seed {seed}.')
            selections[seed] = indices
        return hashes, selections

    def pair(self, seed, require_weights):
        order_path = self.result / 'orders' / f's{seed}.json'
        order = read_json(order_path)
        if (order['seed'] != seed or len(order['indices']) != self.budget
                or any(type(i) is not int for i in order['indices'])
                or set(order['indices']) != set(self.selections[seed])):
            raise ValueError(f'Epoch-3 order differs from frozen subset: {seed}')
        order_hash = sha256(order_path)
        seal = {
            'schema': 1, 'seed': seed, **self.frozen, 'order_sha256': order_hash,
            'selection_sha256': self.selection_hashes[str(seed)],
            'trainer_source_sha256': self.plan['trainer_source_sha256'],
            'selector_source_sha256': self.plan['selector_source_sha256'],
            'arms': {},
        }
        shared = None
        runs = {}
        steps = math.ceil(self.budget / self.plan['training']['batch_size'])
        for method in ARMS:
            run = f'{method}__s{seed}'
            receipt = self.result / 'runs' / f'{run}.json'
            record = read_json(receipt)
            identity = record['identity']
            expected = {**self.frozen, 'method': method, 'seed': seed, 'device': 'mps',
                        'order_sha256': order_hash, 'selection_sha256': seal['selection_sha256'],
                        'recipe': {'steps': [615]}}
            if any(identity.get(key) != value for key, value in expected.items()):
                raise ValueError(f'Unexpected run identity: {run}')
            prefix = identity['prefix_sha256']
            history = record['log_history']
            rho = self.plan['sam']['rho'] if method == 'late_sam' else 0
            if (len(prefix) != 64 or any(c not in '0123456789abcdef' for c in prefix)
                    or [entry['epoch'] for entry in history] != [1, 2, 3]
                    or any(entry['steps'] != steps or not math.isfinite(entry['loss']) for entry in history)
                    or history[-1]['rho'] != rho):
                raise ValueError(f'Unexpected prefix or history: {run}')
            pair_identity = prefix, history[:2], tuple(identity[k] for k in ('torch', 'transformers', 'platform'))
            if shared is None:
                shared = pair_identity
                seal['prefix_sha256'] = prefix
                seal['environment'] = dict(zip(('torch', 'transformers', 'platform'), pair_identity[2]))
            elif pair_identity != shared:
                raise ValueError(f'Arms do not share one epoch-2 prefix or environment: {seed}')
            checkpoint_root = self.repo / 'outputs/sam_replication/checkpoints' / run
            checkpoint = checkpoint_root / 'checkpoint-615'
            state_path = checkpoint / 'trainer_state.json'
            state = read_json(state_path)
            weight = checkpoint / 'model.safetensors'
            hashes = record['weight_sha256']
            if set(hashes) != {'615'} or any(state.get(k) != v for k, v in
                    {'global_step': 615, 'max_steps': 615, 'epoch': 3}.items()):
                raise ValueError(f'Unexpected checkpoint step: {run}')
            checksum = hashes['615']
            if (len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum)
                    or ((require_weights or weight.exists()) and sha256(weight) != checksum)):
                raise ValueError(f'Weights differ from the final checkpoint commitment: {run}')
            seal['arms'][method] = {
                'receipt_sha256': sha256(receipt), 'weight_sha256': checksum,
                'config_sha256': sha256(checkpoint / 'config.json'), 'trainer_state_sha256': sha256(state_path),
            }
            runs[method] = {'identity': identity, 'checkpoints': checkpoint_root, 'weight_hashes': hashes,
                            'record_sha256': seal['arms'][method]['receipt_sha256']}
        return seal, runs

    def inputs(self, source):
        data, snapshot = self.shared.old.read_data()
        if snapshot != self.snapshot:
            raise ValueError('Dataset snapshot changed before evaluation.')
        inputs, manifest = self.previous.prepare_inputs(
            self.repo, data, snapshot, self.union, source, self.legacy, self.shared,
        )
        manifest.update(plan_sha256=self.frozen['plan_sha256'],
                        selection_provenance_sha256=sha256(self.selection_provenance))
        manifest['row_sha256'] = {name: self.row_checksum(rows) for name, rows in inputs.items()}
        path = self.evaluation / 'manifest.json'
        if path.exists():
            if read_json(path) != manifest:
                raise ValueError('Previous predictions use a different input or shared SST mask.')
        else:
            self.evaluation.mkdir(parents=True, exist_ok=True)
            self.previous.write_json(path, manifest)
        return inputs, manifest

    def row_checksum(self, rows):
        return self.shared.study_prepare.digest_arrays({key: rows[key] for key in ROW_FIELDS})

    def audit_predictions(self, seal):
        manifest_path = self.evaluation / 'manifest.json'
        manifest = read_json(manifest_path)
        sst = read_json(self.repo / 'results/literature_strict/original_sst_manifest.json')
        if (manifest['plan_sha256'] != self.frozen['plan_sha256']
                or manifest['selection_provenance_sha256'] != sha256(self.selection_provenance)
                or manifest['glue_data_sha256'] != self.snapshot['splits']['test']['sha256']
                or manifest['sst_source_sha256'] != sst['test_sha256']
                or manifest['sst_data_sha256'] != sst['data_sha256']
                or manifest['n_eval'] != {'glue': 872, 'sst': 1821}
                or manifest['training_reference_rows'] != len(self.union)):
            raise ValueError('Unexpected common test manifest.')
        manifest_sha = sha256(manifest_path)
        seal['manifest_sha256'] = manifest_sha
        scores_by_arm = {}
        for method, proof in seal['arms'].items():
            run = f"{method}__s{seal['seed']}"
            path = self.evaluation / f'{run}.npz'
            meta_path = path.with_suffix('.json')
            meta = read_json(meta_path)
            pred_hash = sha256(path)
            expected = {
                'method': method, 'training_method': method, 'seed': seal['seed'],
                'data_manifest_sha256': manifest_sha, 'plan_sha256': seal['plan_sha256'],
                'selection_sha256': seal['selection_sha256'], 'checkpoint_steps': [615],
                'checkpoint_coefficients': [1.0], 'training_record_sha256': proof['receipt_sha256'],
                'model_config_sha256': proof['config_sha256'], 'weight_sha256': proof['weight_sha256'],
                'training_weight_sha256': {'615': proof['weight_sha256']}, 'predictions_sha256': pred_hash,
            }
            if any(meta.get(key) != value for key, value in expected.items()):
                raise ValueError(f'Predictions do not match the final checkpoint commitment: {run}')
            predictions = {}
            with np.load(path, allow_pickle=False) as archive:
                for split, n in manifest['n_eval'].items():
                    rows = {key: archive[f'{split}_{key}'] for key in ROW_FIELDS}
                    if (any(values.shape != (n,) for values in rows.values())
                            or self.row_checksum(rows) != manifest['row_sha256'][split]):
                        raise ValueError(f'Predictions differ from the common test rows: {run}/{split}')
                    pred = self.previous.predictions(rows, archive[f'{split}_logits'])
                    if (not np.array_equal(pred['prediction'], archive[f'{split}_prediction'])
                            or not np.allclose(pred['p_positive'], archive[f'{split}_p_positive'], rtol=0, atol=1e-7)):
                        raise ValueError(f'Saved decisions or probabilities differ: {run}/{split}')
                    predictions[split] = pred
            scores = self.previous.score(predictions, self.shared)
            if scores != meta['scores']:
                raise ValueError(f'Saved scores differ from raw predictions: {run}')
            proof.update(evaluation_sha256=sha256(meta_path), predictions_sha256=pred_hash)
            scores_by_arm[method] = scores
        return scores_by_arm

    def seal_path(self, seed):
        return self.evaluation / 'seals' / f's{seed}.json'

    def verify_seal(self, seed):
        expected, _ = self.pair(seed, require_weights=False)
        scores = self.audit_predictions(expected)
        if read_json(self.seal_path(seed)) != expected:
            raise ValueError(f'Seal does not match the current artifacts: {seed}')
        return scores, expected['environment']

    def evaluate(self, seed, args):
        path = self.seal_path(seed)
        if args.verify_only or path.is_file():
            self.verify_seal(seed)
            print(f'Verified sealed pair {seed}', flush=True)
            return
        if args.sst_test is None:
            raise ValueError('--sst-test is required before a pair can be sealed.')
        seal, runs = self.pair(seed, require_weights=True)
        inputs, manifest = self.inputs(args.sst_test)
        for method in ARMS:
            self.previous.evaluate_model(method, seed, method, False, runs[method],
                                         inputs, manifest, self.repo, self.result, args, self.shared, None)
        self.audit_predictions(seal)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.previous.write_json(path, seal)
        print(f'Sealed verified pair {seed}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    parser.add_argument('--sst-test', type=Path, help='Pinned plaintext open SST test source.')
    parser.add_argument('--verify-only', action='store_true', help='Verify an existing seal without running inference.')
    parser.add_argument('--device', choices=('mps', 'cuda', 'cpu'))
    args = parser.parse_args()
    Evaluation(args.repo).evaluate(args.seed, args)


if __name__ == '__main__':
    main()
