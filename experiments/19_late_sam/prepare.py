"""Freeze lexical-root selections after exact validation against Amir's archive."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


SOURCE_COMMIT = 'e220944b1ebb31f49911c6bd8a8efe22cb8bb2c5'
POOL_SHA256 = 'c0649daca41978a971b794e5a190068945eda3706c44338fc98c1aa0eaecaea3'
VAL_SHA256 = 'b288cf10da839ac7de62a900467275a886390ff0998a8e63e89216a7f5b968cc'
SEEDS = (1709, 1811, 1901, 2003, 2111)
BUDGET = 6534


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def lexical_roots(pool_texts, val_texts):
    texts = [text.strip() for text in (*pool_texts, *val_texts)]
    first = {}
    for index, text in enumerate(texts):
        first.setdefault(text, index)
    contained = set()
    for text in texts:
        words = text.split()
        size = len(words)
        for start in range(size):
            for end in range(start + 1, size + 1):
                if end - start == size:
                    continue
                index = first.get(' '.join(words[start:end]))
                if index is not None:
                    contained.add(index)
    root_positions = set(first.values()) - contained
    return np.array([i for i, t in enumerate(texts[:len(pool_texts)]) if first[t] in root_positions],
                    dtype=np.int64)


def draw(roots, seed):
    return np.random.default_rng(seed).choice(roots, BUDGET, replace=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(subprocess.check_output(
        ['git', '-C', str(args.repo), 'rev-parse', '--show-toplevel'], text=True
    ).strip())
    sys.path.insert(0, str(repo / 'experiments/09_contrast_polarity'))
    from prepare import digest, norm, read_data
    from common import dump

    data, snapshot = read_data()
    require(snapshot['splits']['pool']['sha256'] == POOL_SHA256
            and snapshot['splits']['val']['sha256'] == VAL_SHA256,
            'Local pool/val identity differs from the frozen experiment snapshot.')
    pool_texts = data['pool']['sentence']
    roots = lexical_roots(pool_texts, data['val']['sentence'])
    require(len(roots) == 6670, f'Expected 6670 lexical roots, got {len(roots)}')
    archived_hashes = {}
    for seed in range(10):
        archive_path = f'results/subsets/roots_s{seed}.npy'
        raw = subprocess.check_output(['git', '-C', str(repo), 'show', f'{SOURCE_COMMIT}:{archive_path}'])
        archived = np.load(io.BytesIO(raw), allow_pickle=False)
        require(np.array_equal(archived, draw(roots, seed)), f'Ordered indices differ from archive: {archive_path}')
        archived_hashes[str(seed)] = hashlib.sha256(raw).hexdigest()

    selections = {}
    for seed in SEEDS:
        indices = draw(roots, seed).tolist()
        require(len(indices) == len(set(indices)) == BUDGET
                and len({norm(pool_texts[i]) for i in indices}) == BUDGET,
                f'Expected {BUDGET} unique indices and normalized texts for seed {seed}')
        selection = {
            'name': 'lexical',
            'selection_seed': seed,
            'indices': indices,
            'pool_sha256': POOL_SHA256,
            'provenance': {
                'origin': 'generated_with_archived_lexical_selector',
                'source_commit': SOURCE_COMMIT,
                'source_algorithm': ['src/analysis/nested.py', 'src/selection/nested.py'],
                'val_sha256': VAL_SHA256,
            },
        }
        selection['sha256'] = digest(selection)
        path = args.output / 'selections' / f'lexical__s{seed}.json'
        if path.exists():
            require(json.loads(path.read_text(encoding='utf-8')) == selection,
                    f'Existing file differs from deterministic selection: {path}')
        else:
            dump(path, selection)
        selections[str(seed)] = selection['sha256']

    dump(args.output / 'selection_provenance.json', {
        'origin': 'generated_with_archived_lexical_selector',
        'source_commit': SOURCE_COMMIT,
        'pool_sha256': POOL_SHA256,
        'val_sha256': VAL_SHA256,
        'lexical_root_count': len(roots),
        'verified_ordered_archive_sha256': archived_hashes,
        'selections': selections,
    })
    print(f'Verified ten ordered archive arrays and froze {len(selections)} new lexical selections.')


if __name__ == '__main__':
    main()
