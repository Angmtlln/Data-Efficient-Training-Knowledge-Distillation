"""Check pair consistency and filtered accuracy on a known miniature example."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('independent_eval_metrics',HERE/'evaluate.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class MetricChecks(unittest.TestCase):
    def test_pair_joint_and_filters(self):
        data={'labels':np.array([0,1,1,0],dtype=np.uint8),
              'clean':np.array([True,True,False,False]),
              'prior_imdb_overlap':np.array([False,False,True,True]),
              'pair_visible':np.array([True,False])}
        predictions=np.array([0,1,0,1],dtype=np.uint8)
        out=m.scores('cad_64',data,predictions)
        self.assertEqual(out['all']['n'],2)
        self.assertEqual(out['all']['original_accuracy'],.5)
        self.assertEqual(out['all']['revised_accuracy'],.5)
        self.assertEqual(out['all']['both_correct'],.5)
        self.assertEqual(out['all']['flip_rate'],1.0)
        self.assertEqual(out['clean']['n'],1)
        self.assertEqual(out['clean']['both_correct'],1.0)
        self.assertEqual(out['visible']['n'],1)
        self.assertEqual(out['clean_no_prior_imdb_overlap']['n'],1)

    def test_binary_clean_accuracy(self):
        data={'labels':np.array([0,1,1,0],dtype=np.uint8),
              'clean':np.array([True,True,False,True]),
              'prior_imdb_overlap':np.array([False,True,False,False])}
        pred=np.array([0,0,1,0],dtype=np.uint8)
        out=m.scores('yelp_64',data,pred)
        self.assertEqual(out['all']['accuracy'],.75)
        self.assertEqual(out['clean_no_prior_imdb_overlap']['n'],2)
        self.assertEqual(out['clean_no_prior_imdb_overlap']['accuracy'],1.0)

if __name__=='__main__':unittest.main()
