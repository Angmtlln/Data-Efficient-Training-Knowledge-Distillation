"""Freeze parent/child evaluation groups without model predictions."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/pair_diagnostic'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import words, grams
from transformers import AutoTokenizer


def main():
    data, _ = old.read_data()
    tokenizer = AutoTokenizer.from_pretrained(str(REPO / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
    ids, selection_hashes = set(), []
    for seed in old.SEEDS:
        for method in old.METHODS:
            s = json.loads((old.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
            checksum = s.pop('sha256')
            if old.digest(s) != checksum:
                raise ValueError('Selection checksum mismatch')
            ids.update(s['indices'])
            selection_hashes.append(checksum)
    blacklist = [data['pool'][int(i)]['sentence'] for i in sorted(ids)] + data['val']['sentence']
    exact = {' '.join(words(t)) for t in blacklist}
    blacklist_grams = set()
    for text in blacklist:
        blacklist_grams.update(grams(text))
    manifest = {'source': 'stanfordnlp/sentiment-treebank fa0a89e0cabf5eac3ff4e1d27551fad4046ec012',
                'selection_sha256': selection_hashes, 'union_train_rows': len(ids), 'internal_val_rows': len(data['val']), 'splits': {}}
    for split in ('dev', 'test'):
        source = HERE / 'inputs' / f'{split}.txt'
        rows, seen, counts = [], set(), Counter()
        for i, tree in enumerate(source.read_text().splitlines()):
            counts['trees'] += 1
            root, nodes = old.parse_tree(tree)
            rlabel, rwords = root
            if rlabel == 2:
                counts['neutral_root'] += 1
                continue
            root_text = ' '.join(rwords)
            root_norm = old.norm(root_text)
            if root_norm in seen:
                counts['duplicate_root'] += 1
                continue
            seen.add(root_norm)
            if len(tokenizer(root_text, truncation=False)['input_ids']) > 64:
                counts['root_over_64_tokens'] += 1
                continue
            candidates = {0: [], 1: []}
            for label, child_words in nodes[:-1]:
                text = ' '.join(child_words)
                if (label == 2 or len(child_words) < 8 or len(child_words) < .5 * len(rwords)
                    or old.norm(text) == root_norm or len(tokenizer(text, truncation=False)['input_ids']) > 64):
                    continue
                polarity = int((label > 2) != (rlabel > 2))
                candidates[polarity].append((-len(child_words), old.norm(text), text, int(label > 2)))
            if not all(candidates.values()):
                counts['missing_child_type'] += 1
                continue
            same, opposite = min(candidates[0]), min(candidates[1])
            texts = [root_text, opposite[2], same[2]]
            if any(' '.join(words(t)) in exact or bool(grams(t) & blacklist_grams) for t in texts):
                counts['excluded_train_or_val_overlap'] += 1
                continue
            rows.append({'tree_id': i, 'root': root_text, 'root_label': int(rlabel > 2),
                         'opposite': opposite[2], 'opposite_label': opposite[3], 'same': same[2], 'same_label': same[3]})
        counts['retained'] = len(rows)
        out = OUT / f'{split}.json'
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
        manifest['splits'][split] = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                                     'data_sha256': hashlib.sha256(out.read_bytes()).hexdigest(), 'counts': counts}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest['splits'], indent=2))

if __name__ == '__main__':
    main()
