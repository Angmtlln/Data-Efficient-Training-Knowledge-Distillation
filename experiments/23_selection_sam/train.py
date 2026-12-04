"""Train the random-selection pairs with the archived late-SAM implementation."""

import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = REPO / 'experiments/19_late_sam/train.py'
SOURCE_PLAN = SOURCE.parent / 'plan.json'
PLAN = HERE / 'plan.json'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    if sha256(SOURCE) != plan['source_trainer_sha256']:
        raise ValueError('The archived late-SAM trainer has changed')
    if sha256(SOURCE_PLAN) != plan['source_plan_sha256']:
        raise ValueError('The archived late-SAM plan has changed')
    original_plan = json.loads(SOURCE_PLAN.read_text(encoding='utf-8'))
    if any(plan.get(key) != value for key, value in original_plan.items()):
        raise ValueError('Training settings must match the archived late-SAM plan')

    spec = importlib.util.spec_from_file_location('late_sam_trainer', SOURCE)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.HERE = HERE
    trainer.RESULTS = REPO / 'results/selection_sam'
    trainer.OUTPUT = REPO / 'outputs/selection_sam'
    trainer.main()


if __name__ == '__main__':
    main()
