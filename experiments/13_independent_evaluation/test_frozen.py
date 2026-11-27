"""Verify fixed inputs, paired labels, visibility and model provenance."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('independent_eval',HERE/'evaluate.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class FrozenInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest,cls.data=m.load_frozen()

    def test_models_and_selection_provenance(self):
        runs=m.jobs()
        self.assertEqual(len(runs),21)
        self.assertEqual([r['selection_sha256'] for r in runs if r['regime']=='dose'],self.manifest['training_hashes'])
        self.assertEqual(len({(r['regime'],r['dose'],r['seed']) for r in runs}),21)

    def test_pairs_and_cutoffs(self):
        for source in ('cad','expert'):
            a,b=self.data[source+'_64'],self.data[source+'_512']
            self.assertEqual(len(a['labels']),976)
            for key in ('labels','row_ids','clean','prior_imdb_overlap'):
                np.testing.assert_array_equal(a[key],b[key])
            self.assertTrue(np.all(a['labels'][::2]!=a['labels'][1::2]))
            self.assertTrue(np.all(a['clean'][::2]==a['clean'][1::2]))
            self.assertFalse(b['truncated'].any())
            for data,limit in ((a,64),(b,512)):
                lengths=np.diff(data['offsets'])
                self.assertTrue(np.all((lengths>0)&(lengths<=limit)))
                for pair in range(len(data['pair_visible'])):
                    i=2*pair;off=data['offsets'];t=data['input_ids']
                    different=not np.array_equal(t[off[i]:off[i+1]],t[off[i+1]:off[i+2]])
                    self.assertEqual(bool(data['pair_visible'][pair]),different)

    def test_yelp_sample_and_labels(self):
        full,sub=self.data['yelp_64'],self.data['yelp_512']
        self.assertEqual(len(full['labels']),38000)
        self.assertEqual(int((full['labels']==0).sum()),19000)
        self.assertEqual(len(sub['labels']),2000)
        self.assertEqual(int((sub['labels']==0).sum()),1000)
        ids=sub['row_ids']
        self.assertEqual(len(set(ids.tolist())),2000)
        self.assertTrue(np.all(ids[:-1]<ids[1:]))
        for key in ('labels','clean','prior_imdb_overlap'):
            np.testing.assert_array_equal(sub[key],full[key][ids])

if __name__=='__main__':unittest.main()
