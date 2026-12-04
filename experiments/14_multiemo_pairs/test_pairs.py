"""Check that the frozen inputs preserve parent/child relations across conditions."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('multiemo_experiment', HERE/'experiment.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class FrozenPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.data, cls.jobs = study.load()

    def test_ids_and_labels(self):
        opposite = self.data['opposite_512']; same = self.data['same_512']
        op_ids=opposite['row_ids'][::2]; same_ids=same['row_ids'][::2]
        self.assertEqual(len(set(op_ids.tolist())),len(op_ids))
        self.assertTrue(set(same_ids.tolist()).issubset(set(op_ids.tolist())))
        self.assertTrue(np.all(opposite['labels'][::2]!=opposite['labels'][1::2]))
        self.assertTrue(np.all(same['labels'][::2]==same['labels'][1::2]))
        self.assertTrue(np.array_equal(opposite['row_ids'][::2],opposite['row_ids'][1::2]))
        self.assertTrue(np.array_equal(same['row_ids'][::2],same['row_ids'][1::2]))

    def test_lengths_use_same_rows(self):
        for kind in ('opposite','same'):
            a,b=self.data[kind+'_64'],self.data[kind+'_512']
            self.assertTrue(np.array_equal(a['labels'],b['labels']))
            self.assertTrue(np.array_equal(a['row_ids'],b['row_ids']))
            self.assertTrue(np.all(np.diff(a['offsets'])<=64))
            self.assertTrue(np.all(np.diff(b['offsets'])<=512))
        self.assertEqual(len(self.jobs),21)


if __name__ == '__main__':
    unittest.main()
