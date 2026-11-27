"""Check the saved selections rather than reproducing the selection algorithm."""
import json
from collections import Counter
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old


class SavedSelections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.meta = old.read_data()
        cls.labels = cls.dataset['pool']['label']
        cls.out = REPO / 'results/contrast_dose'
        cls.pairs = json.loads((cls.out / 'pairs.json').read_text())

    def test_pairs_match_review_and_previous_62(self):
        reviewed = {(r['root'], r['child']) for r in json.loads((old.HERE / 'inputs/sonya_review.json').read_text()) if r['accepted']}
        pairs = [tuple(pair) for pair in self.pairs]
        self.assertEqual(len(pairs), 111)
        self.assertEqual(set(pairs), reviewed)
        self.assertEqual(len(set(r for r, _ in pairs)), 111)
        self.assertEqual(len(set(c for _, c in pairs)), 111)
        with (old.ROOT / 'pairs.csv').open() as f:
            import csv
            prior = {(int(r['root']), int(r['opposite'])) for r in csv.DictReader(f)}
        self.assertEqual(set(pairs[:62]), prior)
        self.assertTrue(all(self.labels[p] != self.labels[c] for p, c in pairs))

    def test_validation_tree_examples(self):
        import pandas as pd
        report = json.loads((self.out / 'validation_tree_overlap.json').read_text())
        trees = pd.read_parquet(old.HERE / 'inputs/sst_train.parquet')['ptb_tree']
        selected = json.loads((self.out / 'selections' / '0__s1103.json').read_text())
        for ex in report['examples']:
            self.assertIn(ex['pool_index'], selected['indices'])
            self.assertEqual(self.dataset['pool'][ex['pool_index']]['sentence'], ex['root_text'])
            self.assertEqual(self.dataset['val'][ex['val_index']]['sentence'], ex['val_text'])
            root, nodes = old.parse_tree(trees[ex['tree_id']])
            self.assertEqual(old.norm(' '.join(root[1])), old.norm(ex['root_text']))
            self.assertEqual(int(root[0] > 2), ex['root_label'])
            self.assertTrue(any(label != 2 and int(label > 2) == ex['val_label'] and
                                old.norm(' '.join(words)) == old.norm(ex['val_text'])
                                for label, words in nodes[:-1]))

    def test_nested_matched_selections(self):
        parents = {p for p, _ in self.pairs}
        for seed in old.SEEDS:
            selections = {}
            for n in (0, 62, 111):
                obj = json.loads((self.out / 'selections' / f'{n}__s{seed}.json').read_text())
                checksum = obj.pop('sha256')
                self.assertEqual(old.digest(obj), checksum)
                self.assertEqual(obj['pool_sha256'], self.meta['splits']['pool']['sha256'])
                ix = obj['indices']
                self.assertEqual(len(ix), 6534)
                self.assertEqual(len(set(ix)), 6534)
                self.assertTrue(parents.issubset(ix))
                selections[n] = set(ix)
            for n in (62, 111):
                self.assertEqual(selections[n] - selections[0], {c for _, c in self.pairs[:n]})
                self.assertEqual(len(selections[0] - selections[n]), n)
                self.assertEqual(Counter(self.labels[i] for i in selections[n]), Counter(self.labels[i] for i in selections[0]))
            self.assertTrue((selections[0] - selections[62]).issubset(selections[0] - selections[111]))

if __name__ == '__main__':
    unittest.main()
