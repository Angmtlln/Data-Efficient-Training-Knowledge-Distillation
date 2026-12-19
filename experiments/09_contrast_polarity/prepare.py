"""Construct matched root, opposite-polarity and same-polarity selections."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.optimize import linear_sum_assignment
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / 'results/contrast_polarity'
sys.path.insert(0, str(REPO / 'experiments/01_cpu_selection/code'))
from common import digest, read_data

SEEDS = (1103, 1201, 1301, 1401, 1501)
METHODS = ('roots', 'opposite', 'same')
BUDGET = 6534
PER_CLASS = 31
TREE_SHA256 = '4e55a3cf2c4de55a121b51af013250841c92f0abf1aae93e289b09df01814144'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text):
    text = unicodedata.normalize('NFKC', text).lower()
    for old, new in (('-lrb-', '('), ('-rrb-', ')'), ('\\/', '/'), ('\\*', '*')):
        text = text.replace(old, new)
    return ' '.join(text.split())


def parse_tree(text):
    tokens = re.findall(r'\(|\)|[^\s()]+', text)
    position = 0
    nodes = []

    def visit():
        nonlocal position
        if tokens[position] != '(':
            raise ValueError('Invalid tree')
        label = int(tokens[position + 1])
        position += 2
        words = []
        while tokens[position] != ')':
            if tokens[position] == '(':
                words.extend(visit()[1])
            else:
                words.append(tokens[position])
                position += 1
        position += 1
        node = (label, words)
        nodes.append(node)
        return node

    root = visit()
    if position != len(tokens):
        raise ValueError('Unexpected trailing input')
    return root, nodes


def build_candidates(dataset):
    tree_path = HERE / 'inputs/sst_train.parquet'
    if sha(tree_path) != TREE_SHA256:
        raise ValueError('SST treebank hash mismatch')
    pool = dataset['pool']
    texts = pool['sentence']
    labels = np.asarray(pool['label'])
    lengths = np.asarray([len(t.split()) for t in texts])
    tokenized = load_from_disk(str(REPO / 'experiments/01_cpu_selection/data/tokenized'))['pool']['input_ids']
    token_lengths = np.asarray([len(tokens) for tokens in tokenized])
    tokenizer = AutoTokenizer.from_pretrained(str(REPO / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
    lookup = defaultdict(list)
    for index, (text, label) in enumerate(zip(texts, labels)):
        lookup[(norm(text), int(label))].append(index)
    excluded = {norm(text) for split in ('val', 'test') for text in dataset[split]['sentence']}
    trees = pd.read_parquet(tree_path)['ptb_tree']
    roots = set()
    parsed = []
    for tree in trees:
        root, nodes = parse_tree(tree)
        parsed.append((root, nodes))
        label, words = root
        if label == 2:
            continue
        text = norm(' '.join(words))
        ids = lookup.get((text, int(label > 2)), [])
        if ids and text not in excluded:
            roots.add(min(ids))
    if len(roots) < BUDGET:
        raise ValueError(f'Only {len(roots)} eligible roots')

    reviewed = json.loads((HERE / 'inputs/sonya_review.json').read_text())
    approved = {(row['root'], row['child']) for row in reviewed if row['accepted']}
    with (HERE / 'inputs/sonya_eligible.csv').open(newline='') as file:
        previous = [row for row in csv.DictReader(file) if (int(row['root']), int(row['child'])) in approved]
    if len(previous) != len(approved):
        raise ValueError('Prior review does not match the candidate list')
    candidates = []
    for pair in previous:
        root_id, opposite_id, tree_id = int(pair['root']), int(pair['child']), int(pair['tree_id'])
        (root_label, root_words), nodes = parsed[tree_id]
        if (root_id not in roots or opposite_id in roots or root_label == 2 or
                int(root_label > 2) != labels[root_id] or norm(' '.join(root_words)) != norm(texts[root_id])):
            raise ValueError(f'Invalid prior parent {root_id}')
        opposite_nodes = [(label, words) for label, words in nodes[:-1] if label != 2 and
                          int(label > 2) == labels[opposite_id] and norm(' '.join(words)) == norm(texts[opposite_id])]
        if (not opposite_nodes or labels[opposite_id] == labels[root_id] or norm(texts[opposite_id]) in excluded or
                any(len(tokenizer(texts[index], truncation=False)['input_ids']) > 64 for index in (root_id, opposite_id))):
            raise ValueError(f'Invalid prior opposite child {opposite_id}')
        possible = []
        for label, words in nodes[:-1]:
            if label == 2 or int(label > 2) != labels[root_id] or len(words) < 8 or len(words) / len(root_words) < .5:
                continue
            text = norm(' '.join(words))
            ids = lookup.get((text, int(label > 2)), [])
            if not ids or text in excluded:
                continue
            child = min(ids)
            if (child in roots or child == opposite_id or len(tokenizer(texts[child], truncation=False)['input_ids']) > 64 or
                    len(texts[child].split()) < 8):
                continue
            possible.append((abs(int(lengths[child] - lengths[opposite_id])), child))
        if possible:
            gap, same_id = min(possible)
            candidates.append({'root': root_id, 'opposite': opposite_id, 'same': same_id,
                               'tree_id': tree_id, 'root_label': int(labels[root_id]), 'length_gap': int(gap)})
    chosen = []
    for label in (0, 1):
        group = sorted((row for row in candidates if row['root_label'] == label),
                       key=lambda row: (row['length_gap'], row['root']))
        if len(group) < PER_CLASS:
            raise ValueError(f'Only {len(group)} candidates for class {label}')
        chosen.extend(group[:PER_CLASS])
    for field in ('root', 'opposite', 'same'):
        if len({row[field] for row in chosen}) != 2 * PER_CLASS:
            raise ValueError(f'Duplicate selected {field}')
    if ({row['opposite'] for row in chosen} & {row['same'] for row in chosen} or
            {row['root'] for row in chosen} & ({row['opposite'] for row in chosen} | {row['same'] for row in chosen})):
        raise ValueError('Selected rows overlap')
    return sorted(roots), chosen, lengths, token_lengths, labels, texts, len(candidates)


def select(roots, pairs, lengths, labels, seed):
    rng = np.random.default_rng(seed)
    parents = {row['root'] for row in pairs}
    rest = np.asarray(sorted(set(roots) - parents))
    base = np.sort(np.asarray(list(parents) + rng.choice(rest, BUDGET - len(parents), replace=False).tolist()))
    removable = set(base.tolist()) - parents
    removed = []
    for label in (0, 1):
        opposite = [row['opposite'] for row in pairs if 1 - row['root_label'] == label]
        same = [row['same'] for row in pairs if row['root_label'] == label]
        cost = np.abs(lengths[opposite, None] - lengths[same][None, :])
        opposite_order, same_order = linear_sum_assignment(cost)
        for i, j in zip(opposite_order, same_order):
            candidates = [index for index in removable if labels[index] == label]
            if not candidates:
                raise ValueError('No removable root with matching class')
            length_sum = int(lengths[opposite[i]] + lengths[same[j]])
            index = min(candidates, key=lambda item: (abs(2 * int(lengths[item]) - length_sum), item))
            removed.append(index)
            removable.remove(index)
    background = set(base) - set(removed)
    selections = {'roots': base,
                  'opposite': np.asarray(sorted(background | {row['opposite'] for row in pairs})),
                  'same': np.asarray(sorted(background | {row['same'] for row in pairs}))}
    for name, indices in selections.items():
        if len(indices) != BUDGET or len(np.unique(indices)) != BUDGET:
            raise ValueError(f'Invalid size for {name}')
        if Counter(labels[indices]) != Counter(labels[base]) or not parents.issubset(indices):
            raise ValueError(f'Class or parent mismatch for {name}')
    return selections, sorted(removed)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    destination = ROOT / 'selections'
    destination.mkdir(exist_ok=True)
    dataset, meta = read_data()
    roots, pairs, lengths, token_lengths, labels, texts, candidate_count = build_candidates(dataset)
    audit = []
    for seed in SEEDS:
        selections, removed = select(roots, pairs, lengths, labels, seed)
        for name, indices in selections.items():
            manifest = {'name': f'cp_{name}', 'selection_seed': seed, 'indices': indices.tolist(), 'n': BUDGET,
                        'pool_sha256': meta['splits']['pool']['sha256'],
                        'provenance': {'protocol': 'experiments/09_contrast_polarity/PROTOCOL.md',
                                       'tree_sha256': TREE_SHA256,
                                       'sonya_review_sha256': sha(HERE / 'inputs/sonya_review.json'),
                                       'sonya_candidates_sha256': sha(HERE / 'inputs/sonya_eligible.csv'),
                                       'parents': [row['root'] for row in pairs], 'removed': removed}}
            manifest['sha256'] = digest(manifest)
            (destination / f'{name}__s{seed}.json').write_text(json.dumps(manifest, indent=2) + '\n')
            changed = indices if name == 'roots' else np.setdiff1d(indices, selections['roots'])
            audit.append({'method': name, 'seed': seed, 'n': len(indices), 'positive': int(labels[indices].sum()),
                          'mean_words': float(lengths[indices].mean()), 'tokens_per_epoch': int(token_lengths[indices].sum()),
                          'replaced_n': 0 if name == 'roots' else len(changed),
                          'added_mean_words': None if name == 'roots' else float(lengths[changed].mean()),
                          'added_mean_tokens': None if name == 'roots' else float(token_lengths[changed].mean()),
                          'overlap_roots': int(np.isin(indices, selections['roots']).sum())})
    for row in pairs:
        for field in ('root', 'opposite', 'same'):
            row[f'{field}_text'] = texts[row[field]]
            row[f'{field}_words'] = int(lengths[row[field]])
            row[f'{field}_tokens'] = int(token_lengths[row[field]])
    with (ROOT / 'pairs.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    result = {'source': 'Sonia sphsv_experiments commit 9d77d3a', 'tree_sha256': TREE_SHA256,
              'eligible_roots': len(roots), 'reviewed_opposite_pairs': 111,
              'eligible_same_parent_controls': candidate_count, 'selected_pairs': len(pairs), 'runs': audit}
    (ROOT / 'selection_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
