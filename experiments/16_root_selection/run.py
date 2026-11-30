"""Run the frozen training plan sequentially and retain each best model."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / 'results/root_selection'
WORK = REPO / 'outputs/root_selection'
CHECKPOINTS = WORK / 'checkpoints'
TRAINER = REPO / 'experiments/04_len_forgetting/train.py'


def retain_best(run_id):
    results = RESULTS / 'runs' / run_id
    metrics = json.loads((results / 'metrics.json').read_text())
    if metrics['pilot'] or metrics['split'] != 'test' or not (results / 'predictions.csv').is_file():
        raise ValueError(f'Incomplete training result {run_id}')
    root = CHECKPOINTS / run_id
    best = root / Path(metrics['best_checkpoint']).name
    if root.is_symlink() or best.is_symlink() or not (best / 'model.safetensors').is_file():
        raise ValueError(f'Missing or unsafe best checkpoint {best}')
    for checkpoint in root.glob('checkpoint-*'):
        if checkpoint.is_symlink():
            raise ValueError(f'Unexpected checkpoint symlink {checkpoint}')
        if checkpoint != best:
            shutil.rmtree(checkpoint)
    (best / 'optimizer.pt').unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, action='append', help='Limit to these seeds')
    args = parser.parse_args()
    plan = json.loads((RESULTS / 'plan.json').read_text())
    logs = WORK / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    seeds = args.seed or plan['seeds']
    if not set(seeds) <= set(plan['seeds']):
        parser.error('Seed must be in the frozen plan')
    for seed in seeds:
        for method in plan['methods']:
            run_id = f'{method}__ss{seed}__ts{seed}'
            print('Starting', run_id, flush=True)
            if shutil.disk_usage(WORK).free < 10 * 1024**3:
                raise SystemExit('Less than 10 GiB of free space')
            with (logs / f'{run_id}.log').open('ab') as log:
                result = subprocess.run([
                    sys.executable, str(TRAINER), '--selection',
                    str(RESULTS / 'selections' / f'{method}__s{seed}.json'),
                    '--validation-selection', str(RESULTS / 'selections' / f'validation__s{seed}.json'),
                    '--training-seed', str(seed), '--output', str(RESULTS / 'runs'),
                    '--checkpoint-root', str(CHECKPOINTS),
                ], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f'Training failed: {run_id}. See {log.name}.')
            retain_best(run_id)
            print('Completed', run_id, flush=True)


if __name__ == '__main__':
    main()
