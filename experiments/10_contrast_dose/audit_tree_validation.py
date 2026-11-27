"""Conservatively trace inner validation phrases to uniquely identified training trees."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

REPO=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--study',choices=['dose','polarity'],default='dose')
args=parser.parse_args()
OUT=REPO/('results/contrast_dose' if args.study=='dose' else 'results/contrast_polarity')
methods=(0,62,111) if args.study=='dose' else ('roots','opposite','same')
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old

data,meta=old.read_data()
pool=data['pool']
val=data['val']
pool_key_to_min={}
for i,(text,label) in enumerate(zip(pool['sentence'],pool['label'])):
    key=(old.norm(text),int(label))
    if key not in pool_key_to_min: pool_key_to_min[key]=i
val_lookup=defaultdict(list)
for i,(text,label) in enumerate(zip(val['sentence'],val['label'])):
    val_lookup[(old.norm(text),int(label))].append(i)
selection_ids=set()
selections={}
for seed in old.SEEDS:
    for n in methods:
        s=json.loads((OUT/'selections'/f'{n}__s{seed}.json').read_text())
        sha=s.pop('sha256')
        if old.digest(s)!=sha: raise ValueError('Selection hash mismatch')
        selections[(seed,n)]=(set(s['indices']),sha)
        selection_ids.update(s['indices'])
tree_path=old.HERE/'inputs/sst_train.parquet'
if old.sha(tree_path)!=old.TREE_SHA256: raise ValueError('Source changed')
root_tree_ids=defaultdict(set)
val_tree_ids=defaultdict(set)
for tree_id,tree in enumerate(pd.read_parquet(tree_path)['ptb_tree']):
    root,nodes=old.parse_tree(tree)
    if root[0]!=2:
        root_key=(old.norm(' '.join(root[1])),int(root[0]>2))
        root_id=pool_key_to_min.get(root_key)
        if root_id in selection_ids: root_tree_ids[root_id].add(tree_id)
    for score,words in nodes[:-1]:
        if score==2: continue
        for val_id in val_lookup.get((old.norm(' '.join(words)),int(score>2)),()):
            val_tree_ids[val_id].add(tree_id)
rows=[]
examples=[]
for (seed,n),(indices,checksum) in selections.items():
    unique_train_trees={next(iter(root_tree_ids[i])) for i in indices if len(root_tree_ids[i])==1}
    overlap=[i for i,trees in val_tree_ids.items() if len(trees)==1 and next(iter(trees)) in unique_train_trees]
    if seed == old.SEEDS[0] and n == methods[0]:
        tree_to_root = {next(iter(root_tree_ids[i])): i for i in indices if len(root_tree_ids[i]) == 1}
        for val_id in overlap[:5]:
            tree_id = next(iter(val_tree_ids[val_id]))
            root_id = tree_to_root[tree_id]
            if old.norm(val['sentence'][val_id]) == old.norm(pool['sentence'][root_id]):
                raise ValueError('Validation phrase is identical to selected root')
            examples.append({'tree_id':tree_id,'val_index':val_id,'val_text':val['sentence'][val_id],
                             'val_label':int(val['label'][val_id]),'pool_index':root_id,
                             'root_text':pool['sentence'][root_id],'root_label':int(pool['label'][root_id])})
    rows.append({'seed':seed,'count':n,'selection_sha256':checksum,'unique_train_roots':len(unique_train_trees),
                 'val_unique_source_and_selected_root':len(overlap),'validation_n':len(val)})
result={'tree_sha256':old.TREE_SHA256,'validation_sha256':meta['splits']['val']['sha256'],
        'val_matching_any_training_tree':len(val_tree_ids),'val_with_unique_source_tree':sum(len(v)==1 for v in val_tree_ids.values()),
        'runs':rows,'examples':examples,'caveat':'Exact text and binary label match to one tree in this source; duplicated source trees, ambiguous text/labels or alternative tree versions are excluded, not resolved. A shared source is not independent validation.'}
(OUT/'validation_tree_overlap.json').write_text(json.dumps(result,indent=2)+'\n')
for n in methods:
    group=[r['val_unique_source_and_selected_root'] for r in rows if r['count']==n]
    print(n,'uniquely linked val phrases sharing selected root tree:',min(group),'-',max(group),'of',len(val))
print('Validation phrases with unique source tree:',result['val_with_unique_source_tree'],'of',len(val))
