"""Create nested, class-matched selections from previously reviewed pairs."""
import csv
import json
import os
from collections import Counter
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old

OUT = REPO / 'results/contrast_dose'


def write_manifest(path, manifest):
    # Wrap the long index array for compact, reviewable version-control diffs.
    indices = manifest['indices']
    chunks = [', '.join(map(str, indices[i:i + 40])) for i in range(0, len(indices), 40)]
    other = {key: value for key, value in manifest.items() if key != 'indices'}
    content = '{\n  \"indices\": [\n    ' + ',\n    '.join(chunks) + '\n  ],' + json.dumps(other, indent=2)[1:] + '\n'
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(content)
    os.replace(temporary, path)


def main():
    dataset, meta = old.read_data()
    roots, pairs62, lengths, token_lengths, labels, texts, _ = old.build_candidates(dataset)
    accepted = {(r['root'], r['child']) for r in json.loads((old.HERE / 'inputs/sonya_review.json').read_text()) if r['accepted']}
    with (old.HERE / 'inputs/sonya_eligible.csv').open(newline='') as f:
        pairs111 = [(int(r['root']), int(r['child'])) for r in csv.DictReader(f)
                    if (int(r['root']), int(r['child'])) in accepted]
    first = [(r['root'], r['opposite']) for r in pairs62]
    if len(pairs111) != 111 or not set(first).issubset(pairs111) or len(set(pairs111)) != 111:
        raise ValueError('Unexpected reviewed pair set')
    pairs111 = first + sorted(set(pairs111) - set(first))
    parents = {r for r, _ in pairs111}
    children = {c for _, c in pairs111}
    if len(parents) != 111 or len(children) != 111 or parents & children or not parents.issubset(roots):
        raise ValueError('Pair identity or root validation failed')
    if any(labels[r] == labels[c] for r, c in pairs111):
        raise ValueError('Pair labels do not differ')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'selections').mkdir(exist_ok=True)
    (OUT / 'pairs.json').write_text(json.dumps(pairs111, indent=2) + '\n')
    audit = []
    for seed in old.SEEDS:
        rng = np.random.default_rng(seed)
        rest = np.array(sorted(set(roots) - parents))
        base = set(parents) | set(rng.choice(rest, old.BUDGET - len(parents), replace=False).tolist())
        removable = base - parents
        removed = []
        for parent, child in pairs111:
            choices = [i for i in removable if labels[i] == labels[child]]
            index = min(choices, key=lambda i: (abs(int(lengths[i]) - int(lengths[child])), i))
            removable.remove(index)
            removed.append(index)
        for count in (0, 62, 111):
            indices = sorted((base - set(removed[:count])) | {c for _, c in pairs111[:count]})
            if len(indices) != old.BUDGET or not parents.issubset(indices) or Counter(labels[indices]) != Counter(labels[list(base)]):
                raise ValueError('Selection invariant failed')
            manifest = {'name': f'dose_{count}', 'selection_seed': seed, 'indices': indices, 'n': old.BUDGET,
                        'pool_sha256': meta['splits']['pool']['sha256'],
                        'provenance': {'protocol': 'experiments/10_contrast_dose/PROTOCOL.md',
                          'tree_sha256': old.TREE_SHA256, 'sonya_review_sha256': old.sha(old.HERE / 'inputs/sonya_review.json'),
                          'parents': sorted(parents), 'added': [c for _, c in pairs111[:count]], 'removed': removed[:count]}}
            manifest['sha256'] = old.digest(manifest)
            write_manifest(OUT / 'selections' / f'{count}__s{seed}.json', manifest)
            audit.append({'seed': seed, 'count': count, 'n': len(indices), 'positive': int(labels[indices].sum()),
                          'words_mean': float(lengths[indices].mean()), 'tokens_per_epoch': int(token_lengths[indices].sum()),
                          'sha256': manifest['sha256']})
    (OUT / 'selection_audit.json').write_text(json.dumps({'pairs': len(pairs111), 'runs': audit}, indent=2) + '\n')
    print('Validated 15 nested selections and 111 reviewed pairs.')

if __name__ == '__main__':
    main()
