"""Verify one SAM timing checkpoint against the exact archived Late-SAM baseline."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess

import numpy as np


SEEDS = [2207, 2311, 2423, 2521, 2633, 2741, 2851, 2963, 3079, 3191]
CANDIDATE = 'sam_epochs_2_3'
BASELINE = 'late_sam'
BASELINE_COMMIT = 'c81f25b93dc3514e35951fbf630ecc599246a30b'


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
        self.result = self.repo / 'results/sam_timing'
        self.evaluation = self.result / 'evaluation'
        self.experiment = self.repo / 'experiments/21_sam_timing'
        previous_exp = self.repo / 'experiments/20_sam_replication'
        plan_path = self.experiment / 'plan.json'
        self.plan = read_json(plan_path)
        archived_plan = read_json(previous_exp / 'plan.json')
        expected_training = {k: v for k, v in archived_plan['training'].items() if k != 'shared_epochs'}
        if (self.plan['seeds'] != SEEDS or any(self.plan[k] != archived_plan[k] for k in ('budget', 'reference'))
                or self.plan['training'] != expected_training or self.plan['sam'] != {'rho': .05, 'start_epoch': 2}
                or self.plan['trainer_source_sha256'] != sha256(self.repo / 'experiments/19_late_sam/train.py')
                or self.plan['baseline']['commit'] != BASELINE_COMMIT):
            raise ValueError('Timing plan differs from the frozen comparison.')
        baseline = load_module('baseline_sam_evaluation', previous_exp / 'evaluate.py')
        self.baseline = baseline.Evaluation(self.repo)
        self.previous = self.baseline.previous
        self.shared = self.baseline.shared
        self.baseline_manifest_path = self.baseline.evaluation / 'manifest.json'
        for key, path in (
            ('plan_sha256', previous_exp / 'plan.json'),
            ('selection_provenance_sha256', self.baseline.selection_provenance),
            ('evaluation_manifest_sha256', self.baseline_manifest_path),
        ):
            checksum = self.require_archived(path)
            if self.plan['baseline'][key] != checksum:
                raise ValueError(f'Baseline differs from the timing plan: {path}')
        self.baseline_manifest = read_json(self.baseline_manifest_path)
        self.manifest = {**self.baseline_manifest, 'plan_sha256': sha256(plan_path)}
        self.frozen = {
            'plan_sha256': self.manifest['plan_sha256'], 'trainer_sha256': sha256(self.experiment / 'train.py'),
            'base_config_sha256': self.baseline.frozen['base_config_sha256'],
            'model_revision': self.baseline.frozen['model_revision'],
        }

    def require_archived(self, path):
        rel = path.relative_to(self.repo).as_posix()
        raw = subprocess.check_output(['git', '-C', str(self.repo), 'show', f'{BASELINE_COMMIT}:{rel}'])
        checksum = sha256(path)
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f'Archived baseline bytes have changed: {path}')
        return checksum

    def pair(self, seed, require_weights):
        baseline_seal_hash = self.require_archived(self.baseline.seal_path(seed))
        baselines, env = self.baseline.verify_seal(seed)
        baseline_seal = read_json(self.baseline.seal_path(seed))
        prior_run = self.baseline.result / 'runs' / f'{BASELINE}__s{seed}.json'
        prior = read_json(prior_run)
        prior_checksum = baseline_seal['arms'][BASELINE]['receipt_sha256']
        prior_epoch1 = prior['log_history'][0]['loss']
        run = f'{CANDIDATE}__s{seed}'
        receipt = self.result / 'runs' / f'{run}.json'
        record = read_json(receipt)
        identity = record['identity']
        expected = {
            **self.frozen, **env, 'method': CANDIDATE, 'seed': seed, 'device': 'mps', 'recipe': {'steps': [615]},
            'selection_sha256': baseline_seal['selection_sha256'], 'order_sha256': baseline_seal['order_sha256'],
            'baseline_receipt_sha256': prior_checksum,
        }
        history = record['log_history']
        steps = math.ceil(self.plan['budget'] / self.plan['training']['batch_size'])
        if (any(identity.get(k) != v for k, v in expected.items())
                or [row['epoch'] for row in history] != [1, 2, 3]
                or [row['rho'] for row in history] != [0, self.plan['sam']['rho'], self.plan['sam']['rho']]
                or any(row['steps'] != steps or not math.isfinite(row['loss']) for row in history)
                or record['baseline_epoch1_loss'] != prior_epoch1
                or record['epoch1_loss_delta_vs_late_sam'] != history[0]['loss'] - prior_epoch1):
            raise ValueError(f'Timing training provenance differs: {run}')
        checkpoint_root = self.repo / 'outputs/sam_timing/checkpoints' / run
        checkpoint = checkpoint_root / 'checkpoint-615'
        weight = checkpoint / 'model.safetensors'
        weight_hashes = record['weight_sha256']
        checksum = weight_hashes['615']
        state = checkpoint / 'trainer_state.json'
        if (set(weight_hashes) != {'615'} or len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum)
                or any(read_json(state).get(k) != v for k, v in {'global_step': 615, 'max_steps': 615, 'epoch': 3}.items())
                or ((require_weights or weight.exists()) and sha256(weight) != checksum)):
            raise ValueError(f'Timing final checkpoint differs: {run}')
        seal = {
            **expected, 'schema': 1, 'baseline_commit': BASELINE_COMMIT,
            'baseline_seal_sha256': baseline_seal_hash,
            'baseline_evaluation_manifest_sha256': self.plan['baseline']['evaluation_manifest_sha256'],
            'trainer_source_sha256': self.plan['trainer_source_sha256'],
            'weight_sha256': checksum, 'receipt_sha256': sha256(receipt),
            'config_sha256': sha256(checkpoint / 'config.json'), 'trainer_state_sha256': sha256(state),
        }
        model = {'identity': identity, 'checkpoints': checkpoint_root, 'record_sha256': seal['receipt_sha256'],
                 'weight_hashes': weight_hashes}
        return seal, model, baselines[BASELINE]

    def inputs(self, source):
        data, snapshot = self.shared.old.read_data()
        if snapshot != self.baseline.snapshot:
            raise ValueError('Dataset snapshot changed before evaluation.')
        inputs, candidate = self.previous.prepare_inputs(
            self.repo, data, snapshot, self.baseline.union, source, self.baseline.legacy, self.shared,
        )
        candidate['row_sha256'] = {name: self.baseline.row_checksum(rows) for name, rows in inputs.items()}
        baseline_fields = ('plan_sha256', 'selection_provenance_sha256')
        candidate.update({key: self.baseline_manifest[key] for key in baseline_fields})
        if candidate != self.baseline_manifest:
            raise ValueError('Timing evaluation does not reproduce the archived baseline inputs.')
        manifest_path = self.evaluation / 'manifest.json'
        if manifest_path.exists():
            if read_json(manifest_path) != self.manifest:
                raise ValueError('Saved timing manifest does not match the baseline.')
        else:
            self.evaluation.mkdir(parents=True, exist_ok=True)
            self.previous.write_json(manifest_path, self.manifest)
        return inputs

    def audit_prediction(self, seal):
        manifest_path = self.evaluation / 'manifest.json'
        if read_json(manifest_path) != self.manifest:
            raise ValueError('Timing evaluation manifest is not matched to the archived baseline.')
        run = f"{CANDIDATE}__s{seal['seed']}"
        path = self.evaluation / f'{run}.npz'
        meta_path = path.with_suffix('.json')
        meta = read_json(meta_path)
        resolved = {
            'method': CANDIDATE, 'training_method': CANDIDATE, 'seed': seal['seed'],
            'data_manifest_sha256': sha256(manifest_path), 'plan_sha256': seal['plan_sha256'],
            'selection_sha256': seal['selection_sha256'], 'checkpoint_steps': [615],
            'checkpoint_coefficients': [1.0], 'training_record_sha256': seal['receipt_sha256'],
            'model_config_sha256': seal['config_sha256'], 'weight_sha256': seal['weight_sha256'],
            'training_weight_sha256': {'615': seal['weight_sha256']}, 'predictions_sha256': sha256(path),
        }
        if any(meta.get(key) != value for key, value in resolved.items()):
            raise ValueError(f'Timing predictions do not match the checkpoint: {run}')
        predictions = {}
        with np.load(path, allow_pickle=False) as archive:
            for split, n in self.manifest['n_eval'].items():
                rows = {key: archive[f'{split}_{key}'] for key in ('row_ids', 'labels', 'clean', 'truncated')}
                if (any(values.shape != (n,) for values in rows.values())
                        or self.baseline.row_checksum(rows) != self.manifest['row_sha256'][split]):
                    raise ValueError(f'Timing test rows do not match archived baseline rows: {run}/{split}')
                pred = self.previous.predictions(rows, archive[f'{split}_logits'])
                if (not np.array_equal(pred['prediction'], archive[f'{split}_prediction'])
                        or not np.allclose(pred['p_positive'], archive[f'{split}_p_positive'], rtol=0, atol=1e-7)):
                    raise ValueError(f'Timing predictions differ from raw logits: {run}/{split}')
                predictions[split] = pred
        scores = self.previous.score(predictions, self.shared)
        if scores != meta['scores']:
            raise ValueError(f'Timing metrics differ from raw predictions: {run}')
        seal.update(manifest_sha256=resolved['data_manifest_sha256'], evaluation_sha256=sha256(meta_path),
                    predictions_sha256=resolved['predictions_sha256'])
        return scores

    def seal_path(self, seed):
        return self.evaluation / 'seals' / f's{seed}.json'

    def verify_seal(self, seed):
        seal, _, prior = self.pair(seed, require_weights=False)
        candidate = self.audit_prediction(seal)
        if seal != read_json(self.seal_path(seed)):
            raise ValueError(f'Timing seal differs from current artifacts: {seed}')
        return {BASELINE: prior, CANDIDATE: candidate}

    def evaluate(self, seed, args):
        target = self.seal_path(seed)
        if args.verify_only or target.is_file():
            self.verify_seal(seed)
            print(f'Verified sealed timing pair {seed}', flush=True)
            return
        if args.sst_test is None:
            raise ValueError('--sst-test is required to evaluate a timing checkpoint.')
        seal, model, _ = self.pair(seed, require_weights=True)
        inputs = self.inputs(args.sst_test)
        self.previous.evaluate_model(CANDIDATE, seed, CANDIDATE, False, model, inputs, self.manifest,
                                     self.repo, self.result, args, self.shared, None)
        self.audit_prediction(seal)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.previous.write_json(target, seal)
        print(f'Sealed verified timing pair {seed}', flush=True)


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
