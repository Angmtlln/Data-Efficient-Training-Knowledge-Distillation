"""Freeze a full-sentence control and two matched alternatives from SST trees."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from datasets import load_from_disk

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as sst
from audit_external import grams, words

OUT = REPO / 'results/root_selection'
BUDGET = 6534
SEEDS = (1103, 1201, 1301, 1401, 1501)
METHODS = ('roots', 'matched_fragments', 'strong_fragments')
HOLDOUT_SEED = 20261201
HOLDOUT_ROOTS_PER_CLASS = 32
TARGET_SWAPS_PER_CLASS = 109
MIN_COVERAGE = .65
TOKEN_CALIPER = 3


def freeze(path, obj, check_only):
    payload = json.dumps(obj, indent=2, ensure_ascii=False) + '\n'
    if path.exists():
        if json.loads(path.read_text()) != json.loads(payload):
            raise ValueError(f'Frozen record disagrees with reconstruction: {path}')
        return
    if check_only:
        raise ValueError(f'Missing frozen record: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(payload)
    temp.replace(path)


def load_trees(texts, labels):
    lookup = {}
    labels_for_text = defaultdict(set)
    for i, (text, label) in enumerate(zip(texts, labels)):
        key = sst.norm(text), int(label)
        lookup.setdefault(key, i)
        labels_for_text[key[0]].add(key[1])
    tree_path = sst.HERE / 'inputs/sst_train.parquet'
    if sst.sha(tree_path) != sst.TREE_SHA256:
        raise ValueError('Tree source checksum mismatch')
    sources = defaultdict(set)
    root_nodes = {}
    children = defaultdict(dict)
    for tree_id, tree in enumerate(pd.read_parquet(tree_path, columns=['ptb_tree'])['ptb_tree']):
        _, nodes = sst.parse_tree(tree)
        for position, (score, tokens) in enumerate(nodes):
            if score == 2:
                continue
            key = sst.norm(' '.join(tokens)), int(score > 2)
            if key not in lookup or len(labels_for_text[key[0]]) != 1:
                continue
            row = lookup[key]
            sources[row].add(tree_id)
            if position == len(nodes) - 1:
                root_nodes[tree_id] = (row, score)
            else:
                previous = children[tree_id].get(row, score)
                children[tree_id][row] = score if previous == score else None
    roots = {tree: details for tree, details in root_nodes.items() if sources[details[0]] == {tree}}
    return roots, children, sources


def references(indices, texts):
    exact, ngrams = set(), set()
    for i in indices:
        exact.add(tuple(words(texts[i])))
        ngrams.update(grams(texts[i]))
    return exact, ngrams


def overlaps(text, reference):
    exact, ngrams = reference
    return tuple(words(text)) in exact or bool(grams(text) & ngrams)


def split(data, texts, labels, roots, sources):
    rng = np.random.default_rng(HOLDOUT_SEED)
    reserved = set()
    for label in (0, 1):
        candidates = sorted(tree for tree, (row, _) in roots.items() if labels[row] == label)
        reserved.update(map(int, rng.choice(candidates, HOLDOUT_ROOTS_PER_CLASS, replace=False)))
    # Trees without a usable full binary example can contribute validation phrases at no root cost.
    validation_trees = reserved | (set().union(*sources.values()) - roots.keys())
    training_roots = {tree: record for tree, record in roots.items() if tree not in validation_trees}
    training_reference = references((r for r, _ in training_roots.values()), texts)
    validation = [roots[tree][0] for tree in sorted(reserved)]
    validation_quota = Counter(data['val']['label'])
    initial = Counter(labels[row] for row in validation)
    options = {0: [], 1: []}
    for row, tree_ids in sorted(sources.items()):
        if len(tree_ids) != 1 or not tree_ids <= validation_trees or row in validation:
            continue
        if not overlaps(texts[row], training_reference):
            options[int(labels[row])].append(row)
    for label in (0, 1):
        validation.extend(map(int, rng.choice(options[label], validation_quota[label] - initial[label], replace=False)))
    validation.sort()
    if len(set(validation)) != 2000 or Counter(labels[validation]) != validation_quota:
        raise ValueError('Unexpected validation composition')
    if any(overlaps(texts[i], training_reference) for i in validation):
        raise ValueError('Validation leaks against candidate roots')
    return training_roots, validation, validation_trees, reserved, {str(k): len(v) for k, v in options.items()}


def matched_options(roots, children, sources, texts, labels, token_counts, validation):
    validation_reference = references(validation, texts)
    root_rows = {row for row, _ in roots.values()}
    lengths = [len(text.split()) for text in texts]
    options = {0: {}, 1: {}}
    for tree, (root, root_score) in roots.items():
        if root_score not in (1, 3) or token_counts[root] >= 64:
            continue
        label = int(labels[root])
        valid = [(row, score) for row, score in children[tree].items()
                 if row not in root_rows and sources[row] == {tree} and labels[row] == label
                 and lengths[row] >= 8 and lengths[row] >= MIN_COVERAGE * lengths[root]
                 and token_counts[row] < 64 and not overlaps(texts[row], validation_reference)]
        ordinary = sorted(row for row, score in valid if score == root_score)
        strong = sorted((row for row, score in valid if score in (0, 4)),
                        key=lambda row: (-lengths[row], row))
        for row in strong:
            comparable = [other for other in ordinary if abs(token_counts[other] - token_counts[row]) <= TOKEN_CALIPER]
            if comparable:
                options[label][tree] = (row, comparable)
                break
    return options


def select(roots, options, labels, seed, swaps_per_class):
    rng = np.random.default_rng(seed)
    available = Counter(labels[row] for row, _ in roots.values())
    positive = round(BUDGET * available[1] / sum(available.values()))
    quotas = {0: BUDGET - positive, 1: positive}
    root_indices = []
    replacements = []
    for label in (0, 1):
        changed_trees = sorted(map(int, rng.choice(sorted(options[label]), swaps_per_class, replace=False)))
        other_trees = sorted(tree for tree, (row, _) in roots.items()
                             if labels[row] == label and tree not in changed_trees)
        unchanged = rng.choice(other_trees, quotas[label] - swaps_per_class, replace=False)
        root_indices.extend(roots[tree][0] for tree in [*changed_trees, *unchanged])
        for tree in changed_trees:
            strong, comparable = options[label][tree]
            replacements.append({'tree': tree, 'root': roots[tree][0], 'strong': strong,
                                 'matched': int(rng.choice(comparable)), 'label': label})
    original = set(root_indices)
    changed = {item['root'] for item in replacements}
    selections = {
        'roots': sorted(original),
        'matched_fragments': sorted((original - changed) | {r['matched'] for r in replacements}),
        'strong_fragments': sorted((original - changed) | {r['strong'] for r in replacements}),
    }
    return selections, replacements, quotas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    data, snapshot = sst.read_data()
    pool = data['pool']
    texts = pool['sentence']
    labels = np.asarray(pool['label'])
    tokenized = load_from_disk(str(REPO / 'experiments/01_cpu_selection/data/tokenized'))
    token_counts = [len(ids) for ids in tokenized['pool']['input_ids']]
    roots, children, sources = load_trees(texts, labels)
    train, validation, validation_trees, reserved, val_choices = split(data, texts, labels, roots, sources)
    options = matched_options(train, children, sources, texts, labels, token_counts, validation)
    swaps = min(TARGET_SWAPS_PER_CLASS, len(options[0]), len(options[1]))
    if swaps < 40:
        raise ValueError('Too few eligible matched pairs for the planned comparison')
    print(f'{len(roots)} source roots; {len(train)} train roots; {len(validation)} held-out rows. '
          f'Eligible replacement sources: {len(options[0])}/{len(options[1])}; swaps per class: {swaps}.', flush=True)
    validation_reference = references(validation, texts)
    plan = {
        'seeds': list(SEEDS), 'methods': list(METHODS), 'baseline': 'roots', 'primary': 'sst',
        'comparisons': [['strong_fragments', 'roots'], ['matched_fragments', 'roots'],
                        ['strong_fragments', 'matched_fragments']],
        'labels': {'roots': 'Целые предложения', 'matched_fragments': 'Подфразы с той же оценкой',
                   'strong_fragments': 'Подфразы с более выраженной оценкой'},
        'budget': BUDGET, 'swaps_per_class': swaps, 'train_roots': len(train),
        'eligible_swap_trees': {str(k): len(v) for k, v in options.items()},
        'validation_roots': len(reserved), 'reserved_tree_ids': sorted(validation_trees),
        'validation_candidate_counts': val_choices, 'minimum_word_coverage': MIN_COVERAGE,
        'token_caliper': TOKEN_CALIPER, 'source_tree_sha256': sst.TREE_SHA256,
        'training_config_sha256': sst.sha(REPO / 'experiments/01_cpu_selection/config.json'),
        'runs': [],
    }
    for seed in SEEDS:
        selections, replacements, quota = select(train, options, labels, seed, swaps)
        source_trees = {next(iter(sources[i])) for i in selections['roots']}
        hashes = {}
        for method, ids in selections.items():
            if len(set(ids)) != BUDGET or Counter(labels[ids]) != quota:
                raise ValueError(f'Bad size or label balance: {method}/{seed}')
            if len(source_trees) != BUDGET or {next(iter(sources[i])) for i in ids} != source_trees:
                raise ValueError(f'Source trees changed: {method}/{seed}')
            if any(sources[i] & validation_trees or overlaps(texts[i], validation_reference) for i in ids):
                raise ValueError(f'Validation overlap: {method}/{seed}')
            record = {'name': method, 'selection_seed': seed, 'indices': ids, 'n': BUDGET,
                      'ratio': .1, 'pool_sha256': snapshot['splits']['pool']['sha256'],
                      'provenance': 'experiments/16_root_selection/PROTOCOL.md'}
            record['sha256'] = sst.digest(record)
            hashes[method] = record['sha256']
            freeze(OUT / 'selections' / f'{method}__s{seed}.json', record, args.check_only)
        val = {'selection_seed': seed, 'indices': validation,
               'tree_ids': [next(iter(sources[i])) for i in validation], 'n': len(validation),
               'training_selection_sha256': hashes, 'source_tree_sha256': sst.TREE_SHA256,
               'pool_sha256': snapshot['splits']['pool']['sha256'],
               'prior_val_sha256': snapshot['splits']['val']['sha256']}
        val['sha256'] = sst.digest(val)
        freeze(OUT / 'selections' / f'validation__s{seed}.json', val, args.check_only)
        freeze(OUT / 'selections' / f'replacements__s{seed}.json', replacements, args.check_only)
        plan['runs'].append({'seed': seed, 'selection_hashes': hashes, 'validation_sha256': val['sha256'],
                             'class_counts': quota, 'token_totals': {m: sum(token_counts[i] for i in ids)
                                                                   for m, ids in selections.items()}})
    freeze(OUT / 'plan.json', plan, args.check_only)
    print('Verified all 15 selections and the common validation.', flush=True)


if __name__ == '__main__':
    main()
