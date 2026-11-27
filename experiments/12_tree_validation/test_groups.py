"""Independently verify the saved validation split and source-tree exclusion."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import unittest

import pandas as pd

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/tree_validation'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import grams
from masks import clean_indices


class GroupValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.meta=old.read_data()
        cls.pool=cls.data['pool']
        cls.labels=cls.pool['label']
        cls.texts=cls.pool['sentence']
        cls.group={}
        cls.train={}
        relevant=set()
        for seed in (1103,1201,1301):
            group=json.loads((OUT/'selections'/f'group_val__s{seed}.json').read_text())
            sha=group.pop('sha256')
            assert old.digest(group)==sha
            cls.group[seed]=group
            relevant.update(group['indices'])
            for dose in (0,111):
                selection=json.loads((REPO/'results/contrast_dose/selections'/f'{dose}__s{seed}.json').read_text())
                checksum=selection.pop('sha256')
                assert old.digest(selection)==checksum
                assert group['training_selection_sha256'][str(dose)]==checksum
                cls.train[(seed,dose)]=selection['indices']
                relevant.update(selection['indices'])
        keys={i:(old.norm(cls.texts[i]),int(cls.labels[i])) for i in relevant}
        cls.keys=keys
        keyset=set(keys.values())
        cls.trees=defaultdict(set)
        for tree_id,tree in enumerate(pd.read_parquet(old.HERE/'inputs/sst_train.parquet')['ptb_tree']):
            _,nodes=old.parse_tree(tree)
            for label,words in nodes:
                if label==2:continue
                key=(old.norm(' '.join(words)),int(label>2))
                if key in keyset:cls.trees[key].add(tree_id)

    def test_external_mask_validation(self):
        self.assertEqual(clean_indices({'n':5,'excluded_indices':[1,3]}),[0,2,4])
        for bad in ([1,1],[-1],[5]):
            with self.assertRaises(ValueError):
                clean_indices({'n':5,'excluded_indices':bad})

    def test_group_source_separation_and_quota(self):
        expected=Counter(self.data['val']['label'])
        for seed,group in self.group.items():
            ids=group['indices']
            self.assertEqual(group['pool_sha256'],self.meta['splits']['pool']['sha256'])
            self.assertEqual(len(ids),2000)
            self.assertEqual(len(set(ids)),2000)
            self.assertEqual(Counter(self.labels[i] for i in ids),expected)
            for i,tree_id in zip(ids,group['tree_ids']):
                self.assertEqual(self.trees[self.keys[i]],{tree_id})
            union=set(self.train[(seed,0)])|set(self.train[(seed,111)])
            self.assertFalse(union & set(ids))
            train_trees=set()
            train_grams=set()
            for i in union:
                self.assertTrue(self.trees[self.keys[i]])
                train_trees.update(self.trees[self.keys[i]])
                train_grams.update(grams(self.texts[i]))
            self.assertFalse(set(group['tree_ids']) & train_trees)
            train_exact={old.norm(self.texts[i]) for i in union}
            for i in ids:
                self.assertNotIn(old.norm(self.texts[i]),train_exact)
                self.assertFalse(grams(self.texts[i]) & train_grams)

if __name__=='__main__': unittest.main()
