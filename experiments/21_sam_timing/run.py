"""Train, evaluate and verify each fixed SAM timing run."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = REPO / 'results/sam_timing'
OUTPUT = REPO / 'outputs/sam_timing'
METHOD = 'sam_epochs_2_3'


def discard_scratch_weight(seed, seal):
    path = OUTPUT / 'checkpoints' / f'{METHOD}__s{seed}' / 'checkpoint-615/model.safetensors'
    if not path.exists():
        return
    if path.is_symlink() or (OUTPUT / 'checkpoints').resolve() not in path.resolve().parents:
        raise ValueError(f'Unexpected scratch model path: {path}')
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    proof = json.loads(seal.read_text(encoding='utf-8'))
    if actual != proof['weight_sha256']:
        raise ValueError(f'Scratch checkpoint differs from verified seal: {path}')
    path.unlink()


def run_cohort(seeds, sst_test):
    logs = OUTPUT / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        print(f'Starting SAM timing seed {seed}', flush=True)
        s = str(seed)
        seal = RESULTS / 'evaluation/seals' / f's{seed}.json'
        evaluator = [sys.executable, str(HERE / 'evaluate.py'), '--seed', s]
        with (logs / f's{seed}.log').open('ab') as log:
            if not seal.is_file():
                subprocess.run([sys.executable, str(HERE / 'train.py'), '--seed', s],
                               cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(evaluator + ['--sst-test', str(sst_test), '--device', 'mps'],
                               cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run(evaluator + ['--verify-only'], cwd=REPO, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        if seed != seeds[0]:
            discard_scratch_weight(seed, seal)
        print(f'Verified SAM timing seed {seed}', flush=True)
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
