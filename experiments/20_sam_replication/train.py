"""Run an AdamW/late-SAM pair using the frozen original trainer."""

import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    source = REPO / 'experiments/19_late_sam/train.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan['trainer_source_sha256']:
        raise ValueError(f'Frozen trainer does not match the replication plan: {source}')
    spec = importlib.util.spec_from_file_location('late_sam_trainer', source)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.HERE = HERE
    trainer.RESULTS = REPO / 'results/sam_replication'
    trainer.OUTPUT = REPO / 'outputs/sam_replication'
    trainer.main()


if __name__ == '__main__':
    main()
