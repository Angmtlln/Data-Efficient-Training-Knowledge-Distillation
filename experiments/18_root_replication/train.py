"""Run the frozen trainer with the prospective plan and output directories."""

import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = HERE.parent / '17_checkpoint_average/train.py'


def load_trainer():
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != plan['trainer_source_sha256']:
        raise ValueError(f'The frozen trainer differs from the replication plan: {SOURCE}')
    spec = importlib.util.spec_from_file_location('checkpoint_average_trainer', SOURCE)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.HERE = HERE
    trainer.RESULTS = REPO / 'results/root_replication'
    trainer.OUTPUT = REPO / 'outputs/root_replication'
    return trainer


if __name__ == '__main__':
    load_trainer().main()
