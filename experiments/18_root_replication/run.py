"""Run the prospective paired training jobs sequentially."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOGS = REPO / 'outputs/root_replication/logs'


def main():
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=plan['seeds'], help='Only run the two arms for this seed.')
    args = parser.parse_args()
    seeds = plan['seeds'] if args.seed is None else [args.seed]
    LOGS.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for method in plan['runs']:
            name = f'{method}__s{seed}'
            if shutil.disk_usage(LOGS).free < 8 * 1024**3:
                raise RuntimeError(f'Less than 8 GiB available for checkpoints at {name}')
            print(f'Starting {name}', flush=True)
            with (LOGS / f'{name}.log').open('ab') as log:
                subprocess.run([sys.executable, str(HERE / 'train.py'), method, str(seed)],
                               cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f'Completed {name}', flush=True)


if __name__ == '__main__':
    main()
