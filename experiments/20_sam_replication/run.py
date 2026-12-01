"""Train and verify each frozen pair, then summarize the complete cohort."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = REPO / 'results/sam_replication'
OUTPUT = REPO / 'outputs/sam_replication'
METHODS = ('adamw', 'late_sam')


def discard_scratch_weights(seed):
    for method in METHODS:
        run_id = f'{method}__s{seed}'
        weight = OUTPUT / 'checkpoints' / run_id / 'checkpoint-615/model.safetensors'
        if not weight.exists():
            continue
        receipt = json.loads((RESULTS / 'runs' / f'{run_id}.json').read_text(encoding='utf-8'))
        if weight.is_symlink() or (OUTPUT / 'checkpoints').resolve() not in weight.resolve().parents:
            raise ValueError(f'Unexpected scratch model path: {weight}')
        with weight.open('rb') as stream:
            observed = hashlib.file_digest(stream, 'sha256').hexdigest()
        if observed != receipt['weight_sha256']['615']:
            raise ValueError(f'Scratch model does not match verified receipt: {run_id}')
        weight.unlink()


def run_cohort(seeds, sst_test):
    logs = OUTPUT / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        print(f'Starting paired seed {seed}', flush=True)
        s = str(seed)
        seal = RESULTS / 'evaluation/seals' / f's{seed}.json'
        evaluator = [sys.executable, str(HERE / 'evaluate.py'), '--seed', s, '--sst-test', str(sst_test)]
        with (logs / f's{seed}.log').open('ab') as log:
            if not seal.is_file():
                subprocess.run([sys.executable, str(HERE / 'train.py'), '--seed', s],
                               cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(evaluator + ['--device', 'mps'], cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run(evaluator + ['--verify-only'], cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        if seed != seeds[0]:
            discard_scratch_weights(seed)
        print(f'Verified paired seed {seed}', flush=True)
    subprocess.run([sys.executable, str(HERE / 'summarize.py')], cwd=REPO, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sst-test', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'cohort.lock').open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        run_cohort(plan['seeds'], args.sst_test.resolve(strict=True))


if __name__ == '__main__':
    main()
