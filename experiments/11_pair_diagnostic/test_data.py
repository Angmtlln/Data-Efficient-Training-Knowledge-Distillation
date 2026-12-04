"""Validate frozen diagnostic groups against source trees and data provenance."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/pair_diagnostic'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import words, grams


class FrozenGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = old.read_data()
        cls.manifest = json.loads((OUT / 'manifest.json').read_text())
        ids = set()
        for seed in old.SEEDS:
            for method in old.METHODS:
                s = json.loads((old.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
                checksum = s.pop('sha256')
                assert old.digest(s) == checksum
                ids.update(s['indices'])
        blacklist = [cls.data['pool'][i]['sentence'] for i in ids] + cls.data['val']['sentence']
        cls.exact = {' '.join(words(t)) for t in blacklist}
        cls.ngrams = set()
        for text in blacklist:
            cls.ngrams.update(grams(text))

    def test_sources_labels_and_overlap(self):
        for split in ('dev', 'test'):
            source = HERE / 'inputs' / f'{split}.txt'
            target = OUT / f'{split}.json'
            meta = self.manifest['splits'][split]
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), meta['source_sha256'])
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), meta['data_sha256'])
            trees = source.read_text().splitlines()
            rows = json.loads(target.read_text())
            self.assertEqual(len(rows), meta['counts']['retained'])
            self.assertEqual(len(rows), len({r['tree_id'] for r in rows}))
            for row in rows:
                root, nodes = old.parse_tree(trees[row['tree_id']])
                self.assertNotEqual(root[0], 2)
                self.assertEqual(old.norm(' '.join(root[1])), old.norm(row['root']))
                self.assertEqual(int(root[0] > 2), row['root_label'])
                for field in ('opposite','same'):
                    matches = [(label, w) for label,w in nodes[:-1] if label != 2 and old.norm(' '.join(w)) == old.norm(row[field]) and int(label > 2) == row[f'{field}_label']]
                    self.assertTrue(matches)
                    self.assertGreaterEqual(len(row[field].split()), 8)
                    self.assertGreaterEqual(len(row[field].split()), .5 * len(root[1]))
                self.assertNotEqual(row['root_label'], row['opposite_label'])
                self.assertEqual(row['root_label'], row['same_label'])
                for field in ('root','opposite','same'):
                    self.assertNotIn(' '.join(words(row[field])), self.exact)
                    self.assertFalse(grams(row[field]) & self.ngrams)

if __name__ == '__main__':
    unittest.main()
