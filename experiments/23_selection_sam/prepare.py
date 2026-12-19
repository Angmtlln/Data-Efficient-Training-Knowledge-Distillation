"""Freeze a class-matched random selection for each existing late-SAM pair.

The full training pool is randomly permuted once per seed. Rows are accepted if
there is room in their class and their normalized text has not been accepted.
The algorithm samples rows without replacement, not unique texts uniformly.
It does not inspect validation or evaluation metrics.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np

SEEDS = (1709, 1811, 1901, 2003, 2111)
BUDGET = 6534
POOL_HASH = 'c0649daca41978a971b794e5a190068945eda3706c44338fc98c1aa0eaecaea3'
SOURCE_COMMIT = 'e220944b1ebb31f49911c6bd8a8efe22cb8bb2c5'
# Namespace separates selection RNG from the model/loader seed and other studies.
RNG_NAMESPACE = 20261202


def norm(text):
    text = unicodedata.normalize('NFKC', text).lower()
    for old, new in (('-lrb-', '('), ('-rrb-', ')'), ('\\/', '/'), ('\\*', '*')):
        text = text.replace(old, new)
    return ' '.join(text.split())


def sample_indices(texts, labels, quotas, seed):
    if len(texts) != len(labels) or not quotas or any(v < 0 for v in quotas.values()):
        raise ValueError('Invalid input lengths or quotas')
    rng = np.random.default_rng(np.random.SeedSequence([RNG_NAMESPACE, seed]))
    seen, selected, counts = set(), [], Counter()
    budget = sum(quotas.values())
    for idx in rng.permutation(len(texts)):
        idx = int(idx)
        label = int(labels[idx])
        text = norm(texts[idx])
        if counts[label] >= quotas.get(label, 0) or text in seen:
            continue
        selected.append(idx)
        seen.add(text)
        counts[label] += 1
        if len(selected) == budget:
            break
    if len(selected) != budget:
        raise ValueError(f'Cannot fill quotas after normalized-text deduplication: {dict(counts)}')
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / 'experiments/01_cpu_selection/code'))
    from common import digest, dump, read_data

    data, snapshot = read_data()
    if snapshot['splits']['pool']['sha256'] != POOL_HASH:
        raise ValueError('Training pool differs from the frozen late-SAM pool')
    texts, labels = data['pool']['sentence'], data['pool']['label']
    prior = repo / 'results/late_sam'
    prior_provenance = json.loads((prior / 'selection_provenance.json').read_text())
    if (prior_provenance['pool_sha256'] != POOL_HASH
            or prior_provenance['source_commit'] != SOURCE_COMMIT):
        raise ValueError('Prior lexical provenance mismatch')
    results = {}
    for seed in SEEDS:
        lexical = json.loads((prior / 'selections' / f'lexical__s{seed}.json').read_text())
        lexical_hash = lexical.pop('sha256')
        indices = lexical['indices']
        if (digest(lexical) != lexical_hash
                or prior_provenance['selections'][str(seed)] != lexical_hash
                or lexical['pool_sha256'] != POOL_HASH
                or lexical['name'] != 'lexical' or lexical['selection_seed'] != seed
                or lexical['provenance']['source_commit'] != SOURCE_COMMIT
                or len(indices) != BUDGET or len(set(indices)) != BUDGET
                or any(type(i) is not int or not 0 <= i < len(texts) for i in indices)
                or len({norm(texts[i]) for i in indices}) != BUDGET):
            raise ValueError(f'Invalid historical lexical selection for seed {seed}')
        quotas = dict(Counter(int(labels[i]) for i in indices))
        if set(quotas) != {0, 1}:
            raise ValueError('Expected binary classes in lexical selection')
        selected = sample_indices(texts, labels, quotas, seed)
        if (len(selected) != BUDGET or len(set(selected)) != BUDGET
                or len({norm(texts[i]) for i in selected}) != BUDGET
                or Counter(int(labels[i]) for i in selected) != Counter(quotas)):
            raise AssertionError('Random selection failed invariants')
        provenance = {
            'origin': 'class_matched_random_unique_normalized_text',
            'algorithm': 'one random permutation of pool rows; greedily accept until each class quota is filled',
            'generator': 'numpy.random.default_rng(SeedSequence([20261202, seed]))',
            'class_quotas': {str(k): v for k, v in sorted(quotas.items())},
            'matched_lexical_selection_sha256': lexical_hash,
            'source_commit': SOURCE_COMMIT,
            'numpy_version': np.__version__,
        }
        selection = {'name': 'random_class_matched', 'selection_seed': seed,
                     'indices': selected, 'pool_sha256': POOL_HASH, 'provenance': provenance}
        selection['sha256'] = digest(selection)
        path = args.output / 'selections' / f'lexical__s{seed}.json'
        if path.exists() and json.loads(path.read_text()) != selection:
            raise ValueError(f'Existing selection differs: {path}')
        dump(path, selection)
        results[str(seed)] = {'random_sha256': selection['sha256'],
                              'lexical_sha256': lexical_hash,
                              'class_quotas': provenance['class_quotas'],
                              'overlap_with_lexical': len(set(selected) & set(indices))}
    manifest = {'pool_sha256': POOL_HASH, 'budget': BUDGET, 'seeds': list(SEEDS),
                'selections': {seed: item['random_sha256'] for seed, item in results.items()},
                'details': results}
    path = args.output / 'selection_provenance.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Existing selection manifest differs')
    dump(path, manifest)
    print(f'Frozen {len(SEEDS)} class-matched random selections in {args.output}')


if __name__ == '__main__':
    main()
