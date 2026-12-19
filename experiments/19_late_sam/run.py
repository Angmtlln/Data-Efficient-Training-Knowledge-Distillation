"""Run each frozen AdamW/late-SAM pair in a separate process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOGS = REPO / 'outputs/late_sam/logs'


def main():
    seeds = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))['seeds']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=seeds)
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    for seed in seeds if args.seed is None else [args.seed]:
        print(f'Starting paired seed {seed}', flush=True)
        with (LOGS / f's{seed}.log').open('ab') as log:
            subprocess.run([sys.executable, str(HERE / 'train.py'), '--seed', str(seed)],
                           cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'Completed paired seed {seed}', flush=True)


if __name__ == '__main__':
    main()
