"""Generate prospective seeds with the exact archived SST root-pair selector."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


SOURCE_COMMIT = '9d77d3a12ea87749b4425f22a7159e496cb91498'
SOURCE_EXPERIMENT = 'experiments/06_root_pair_training'
HISTORICAL_SEEDS = (1103, 1201, 1301)
PROSPECTIVE_SEEDS = (1709, 1811, 1901, 2003, 2111)
BUDGET = 6534
PAIR_COUNT = 111


def require(condition, details):
    if not condition:
        raise ValueError(details)


def archive_file(repo, relative_path):
    return subprocess.check_output([
        'git', '-C', str(repo), 'show', f'{SOURCE_COMMIT}:{SOURCE_EXPERIMENT}/{relative_path}',
    ])


def choose(seed, roots, pairs, texts, labels, pool_sha, source_sha, review_digest, digest, norm):
    rng = np.random.default_rng(seed)
    ordered = [pairs[i] for i in rng.permutation(len(pairs))]
    parents = {root for root, _, _, _ in ordered}
    children = {child for _, child, _, _ in ordered}
    sampled = rng.choice(sorted(roots - parents), BUDGET - len(parents), replace=False)
    base = parents | set(sampled.tolist())
    remaining = base - parents
    for _, _, child_label, child_words in ordered:
        eligible = (i for i in remaining if labels[i] == child_label)
        removal = min(eligible, key=lambda i: (abs(len(texts[i].split()) - child_words), i))
        remaining.remove(removal)

    selections = {
        'roots': (sorted(base), []),
        'mixed_independent': (sorted(remaining | parents | children), [[r, c] for r, c, _, _ in ordered]),
    }
    quotas = Counter(labels[i] for i in base)
    manifests = {}
    for name, (indices, selected_pairs) in selections.items():
        require(len(indices) == len(set(indices)) == BUDGET
                and len({norm(texts[i]) for i in indices}) == BUDGET,
                f'{name} seed {seed}: wrong size or duplicate text')
        require(Counter(labels[i] for i in indices) == quotas,
                f'{name} seed {seed}: class quotas differ from roots')
        selection = {
            'name': name, 'selection_seed': seed, 'indices': indices, 'pairs': selected_pairs,
            'batch_mode': 'independent', 'rank_weight': 0, 'rank_margin': .2,
            'pool_sha256': pool_sha, 'source_sha256': source_sha, 'review_sha256': review_digest,
        }
        selection['sha256'] = digest(selection)
        manifests[name] = selection
    return manifests, dict(sorted(quotas.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=PROSPECTIVE_SEEDS)
    args = parser.parse_args()
    require(len(set(args.seeds)) == len(args.seeds) and not set(args.seeds) & set(HISTORICAL_SEEDS),
            'Choose distinct prospective seeds outside the archive.')
    repo = Path(subprocess.check_output(
        ['git', '-C', str(args.repo), 'rev-parse', '--show-toplevel'], text=True
    ).strip())
    sys.path.insert(0, str(repo / 'experiments/09_contrast_polarity'))
    from prepare import HERE, TREE_SHA256, digest, norm, parse_tree, read_data
    from common import dump

    data, snapshot = read_data()
    require(snapshot == json.loads(archive_file(repo, 'dataset_spec.json')), 'Local snapshot differs from archive')
    expected_paths = {
        'sst_train.parquet': 'inputs/sst_train.parquet',
        'sonya_eligible.csv': 'reports/eligible_pairs.csv',
        'sonya_review.json': 'pair_review.json',
    }
    inputs = {}
    for local_name, archived_name in expected_paths.items():
        raw = (HERE / 'inputs' / local_name).read_bytes()
        require(raw == archive_file(repo, archived_name), f'{local_name}: differs from pinned archive')
        inputs[local_name] = hashlib.sha256(raw).hexdigest()
    source_sha = inputs['sst_train.parquet']
    require(source_sha == TREE_SHA256, 'Unexpected SST tree SHA-256')
    review = json.loads((HERE / 'inputs/sonya_review.json').read_text())
    review_digest = digest(review)
    accepted = {(row['root'], row['child']) for row in review if row['accepted']}
    eligible = list(csv.DictReader(io.StringIO((HERE / 'inputs/sonya_eligible.csv').read_text())))
    pool = data['pool']
    texts, labels = pool['sentence'], pool['label']
    lookup = {}
    for index, (text, label) in enumerate(zip(texts, labels)):
        lookup.setdefault((norm(text), label), index)
    excluded = {norm(text) for split in ('val', 'test') for text in data[split]['sentence']}
    roots = set()
    for tree in pd.read_parquet(HERE / 'inputs/sst_train.parquet')['ptb_tree']:
        (label, words), _ = parse_tree(tree)
        text = norm(' '.join(words))
        key = (text, int(label > 2))
        if label != 2 and text not in excluded and key in lookup:
            roots.add(lookup[key])
    pairs = [tuple(int(row[key]) for key in ('root', 'child', 'child_label', 'child_words'))
             for row in eligible if (int(row['root']), int(row['child'])) in accepted]
    require(len(roots) == 6658 and len(eligible) == 166 and len(pairs) == len(accepted) == PAIR_COUNT,
            'Unexpected number of roots or reviewed pairs')
    all_pair_indices = {index for root, child, _, _ in pairs for index in (root, child)}
    require(len(all_pair_indices) == 2 * PAIR_COUNT
            and all(root in roots and child not in roots and labels[child] == label != labels[root]
                    for root, child, label, _ in pairs), 'Incompatible pair identities or class labels')
    pool_sha = snapshot['splits']['pool']['sha256']
    pending = {}
    audits = []
    for seed in (*HISTORICAL_SEEDS, *args.seeds):
        selections, quotas = choose(seed, roots, pairs, texts, labels, pool_sha, source_sha, review_digest, digest, norm)
        for name, selection in selections.items():
            file_name = f'{name}__s{seed}.json'
            if seed in HISTORICAL_SEEDS:
                expected = json.loads(archive_file(repo, f'selections/{file_name}'))
                require(selection == expected, f'{file_name}: fails exact historical regeneration')
            else:
                pending[file_name] = selection
        if seed not in HISTORICAL_SEEDS:
            audits.append({'seed': seed, 'class_counts': quotas,
                           'selection_sha256': {name: selection['sha256'] for name, selection in selections.items()}})

    for name, selection in pending.items():
        target = args.output / 'selections' / name
        if target.exists():
            require(json.loads(target.read_text()) == selection, f'{target}: differs from generated selection')
        else:
            dump(target, selection)
    dump(args.output / 'replication_provenance.json', {
        'origin': 'generated_with_archived_selector',
        'source_commit': SOURCE_COMMIT,
        'source_experiment': SOURCE_EXPERIMENT,
        'source_input_sha256': inputs,
        'pool_sha256': pool_sha,
        'review_sha256': review_digest,
        'verified_historical_seeds': HISTORICAL_SEEDS,
        'generated_runs': audits,
    })
    print(f'Validated six archive selections and generated {len(pending)} prospective selections.')


if __name__ == '__main__':
    main()
