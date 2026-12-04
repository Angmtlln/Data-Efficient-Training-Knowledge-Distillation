"""Freeze selections for the new seeds using the verified late-SAM selector."""

import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    source = REPO / 'experiments/19_late_sam/prepare.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan['selector_source_sha256']:
        raise ValueError(f'Frozen selector does not match the replication plan: {source}')
    spec = importlib.util.spec_from_file_location('late_sam_selector', source)
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    selector.SEEDS = tuple(plan['seeds'])
    selector.main()


if __name__ == '__main__':
    main()
