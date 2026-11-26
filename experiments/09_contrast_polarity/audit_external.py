"""Audit exact and shared 8-token overlaps; do not alter evaluation rows."""
import argparse
import json
from pathlib import Path
import re

import evaluate
import prepare


def words(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def grams(text):
    tokens = words(text)
    return {tuple(tokens[i:i + 8]) for i in range(len(tokens) - 7)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--imdb-source', type=Path, required=True)
    parser.add_argument('--sst-test', type=Path, required=True)
    args = parser.parse_args()
    datasets = evaluate.load_sources(args.imdb_source, args.sst_test)
    dataset, _ = prepare.read_data()
    texts = dataset['pool']['sentence']
    result = []
    masks = {}
    for name, source in datasets.items():
        source_norm = [' '.join(words(text)) for text in source['texts']]
        source_grams = [grams(text) for text in source['texts']]
        excluded = set()
        for seed in prepare.SEEDS:
            for method in prepare.METHODS:
                manifest = json.loads((prepare.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
                checksum = manifest.pop('sha256')
                if prepare.digest(manifest) != checksum:
                    raise ValueError('Invalid selection hash')
                ids = manifest['indices']
                train_norm = {' '.join(words(texts[i])) for i in ids}
                train_grams = set()
                for i in ids:
                    train_grams.update(grams(texts[i]))
                exact = [i for i, text in enumerate(source_norm) if text in train_norm]
                shared = [i for i, row in enumerate(source_grams) if row & train_grams]
                excluded.update(exact)
                excluded.update(shared)
                result.append({'dataset': name, 'method': method, 'seed': seed, 'selection_sha256': checksum, 'n_eval': len(source['ids']),
                               'eval_exact_overlap': len(exact), 'eval_shared_8gram': len(shared)})
        masks[name] = {'data_sha256': source['data_sha256'], 'excluded_indices': sorted(excluded),
                       'clean_indices': [i for i in range(len(source['ids'])) if i not in excluded]}
    out = {'caveat': 'An 8-token match need not identify a shared source; other forms of overlap and pretraining contamination are not ruled out.',
           'rows': result, 'masks': masks}
    (prepare.ROOT / 'external_overlap.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
