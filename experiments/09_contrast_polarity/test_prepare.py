"""Check saved selections and their parent/child relationships."""
from collections import Counter
import csv
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
import prepare


class SelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.meta = prepare.read_data()
        cls.labels = np.asarray(cls.dataset['pool']['label'])
        cls.texts = cls.dataset['pool']['sentence']
        with (prepare.ROOT / 'pairs.csv').open(newline='') as file:
            cls.pairs = list(csv.DictReader(file))

    def test_pairs_are_subtrees_with_expected_labels(self):
        trees = pd.read_parquet(prepare.HERE / 'inputs/sst_train.parquet')['ptb_tree']
        tokenizer = AutoTokenizer.from_pretrained(str(prepare.REPO / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
        review = json.loads((prepare.HERE / 'inputs/sonya_review.json').read_text())
        approved = {(row['root'], row['child']) for row in review if row['accepted']}
        self.assertEqual(len(self.pairs), 62)
        self.assertEqual(Counter(int(p['root_label']) for p in self.pairs), {0: 31, 1: 31})
        for pair in self.pairs:
            root_id, opposite_id, same_id = (int(pair[k]) for k in ('root', 'opposite', 'same'))
            self.assertIn((root_id, opposite_id), approved)
            root, nodes = prepare.parse_tree(trees[int(pair['tree_id'])])
            self.assertEqual(prepare.norm(' '.join(root[1])), prepare.norm(self.texts[root_id]))
            self.assertNotEqual(self.labels[root_id], self.labels[opposite_id])
            self.assertEqual(self.labels[root_id], self.labels[same_id])
            for index in (opposite_id, same_id):
                matching = [(lab, words) for lab, words in nodes[:-1] if lab != 2 and int(lab > 2) == self.labels[index]
                            and prepare.norm(' '.join(words)) == prepare.norm(self.texts[index])]
                self.assertTrue(matching)
                self.assertGreaterEqual(len(matching[0][1]), 8)
                self.assertGreaterEqual(len(matching[0][1]) / len(root[1]), .5)
                self.assertLessEqual(len(tokenizer(self.texts[index], truncation=False)['input_ids']), 64)

    def test_all_three_arms_have_same_background_and_class_counts(self):
        parents = {int(pair['root']) for pair in self.pairs}
        for seed in prepare.SEEDS:
            selections = {}
            for method in prepare.METHODS:
                item = json.loads((prepare.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
                saved_hash = item.pop('sha256')
                self.assertEqual(saved_hash, prepare.digest(item))
                self.assertEqual(item['pool_sha256'], self.meta['splits']['pool']['sha256'])
                ids = item['indices']
                self.assertEqual(len(ids), 6534)
                self.assertEqual(len(set(ids)), 6534)
                self.assertTrue(parents.issubset(ids))
                selections[method] = set(ids)
            baseline = selections['roots']
            self.assertEqual(len(baseline & selections['opposite'] & selections['same']), 6472)
            self.assertEqual(len(baseline - selections['opposite']), 62)
            self.assertEqual(baseline - selections['opposite'], baseline - selections['same'])
            for method in ('opposite', 'same'):
                self.assertEqual(Counter(self.labels[list(selections[method])]), Counter(self.labels[list(baseline)]))
                self.assertEqual(Counter(self.labels[list(selections[method] - baseline)]), {0: 31, 1: 31})

    def test_reconstructs_recorded_indices(self):
        roots, pairs, lengths, _, labels, _, count = prepare.build_candidates(self.dataset)
        self.assertEqual(count, 71)
        for seed in prepare.SEEDS:
            selections, _ = prepare.select(roots, pairs, lengths, labels, seed)
            for method in prepare.METHODS:
                saved = json.loads((prepare.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
                self.assertTrue(np.array_equal(selections[method], saved['indices']))

    def test_external_overlap_masks_are_common_and_complete(self):
        audit = json.loads((prepare.ROOT / 'external_overlap.json').read_text())
        records = {(r['dataset'], r['method'], r['seed']): r for r in audit['rows']}
        for name, size in (('original_sst', 1821), ('imdb', 2000)):
            mask = audit['masks'][name]
            clean, excluded = set(mask['clean_indices']), set(mask['excluded_indices'])
            self.assertFalse(clean & excluded)
            self.assertEqual(clean | excluded, set(range(size)))
            for seed in prepare.SEEDS:
                for method in prepare.METHODS:
                    saved = json.loads((prepare.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
                    self.assertEqual(records[name, method, seed]['selection_sha256'], saved['sha256'])


if __name__ == '__main__':
    unittest.main()
