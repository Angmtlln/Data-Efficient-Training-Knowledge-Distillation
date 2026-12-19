"""Train all predeclared random-selection pairs sequentially."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOGS = REPO / 'outputs/selection_sam/logs'


def main():
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    LOGS.mkdir(parents=True, exist_ok=True)
    for seed in plan['seeds']:
        print(f'Starting paired seed {seed}', flush=True)
        with (LOGS / f's{seed}.log').open('ab') as log:
            subprocess.run([sys.executable, str(HERE / 'train.py'), '--seed', str(seed)],
                           cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'Completed paired seed {seed}', flush=True)


if __name__ == '__main__':
    main()
