"""Construct common, source-tree-disjoint checkpoint validation sets."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from datasets import load_from_disk

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/tree_validation'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import grams

SEEDS=(1103,1201,1301)
DOSES=(0,111)


def write_manifest(path, obj):
    arrays = []
    for name in ('indices', 'tree_ids'):
        values = obj[name]
        chunks = [', '.join(map(str, values[i:i + 40])) for i in range(0, len(values), 40)]
        arrays.append('  \"' + name + '\": [\n    ' + ',\n    '.join(chunks) + '\n  ]')
    other = {k:v for k,v in obj.items() if k not in ('indices','tree_ids')}
    content = '{\n' + ',\n'.join(arrays) + ',' + json.dumps(other,indent=2)[1:] + '\n'
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(content)
    os.replace(temporary,path)


def main():
    data,meta=old.read_data()
    pool=data['pool']; texts=pool['sentence']; labels=pool['label']
    keys=[(old.norm(t),int(y)) for t,y in zip(texts,labels)]
    keyset=set(keys)
    path=old.HERE/'inputs/sst_train.parquet'
    if old.sha(path)!=old.TREE_SHA256: raise ValueError('Training tree source changed')
    tree_map=defaultdict(set)
    for tree_id,tree in enumerate(pd.read_parquet(path)['ptb_tree']):
        _,nodes=old.parse_tree(tree)
        for score,words in nodes:
            if score==2: continue
            key=(old.norm(' '.join(words)),int(score>2))
            if key in keyset: tree_map[key].add(tree_id)
    quota=Counter(int(y) for y in data['val']['label'])
    if sum(quota.values())!=2000: raise ValueError('Unexpected old validation size')
    tokenized=load_from_disk(str(REPO/'experiments/01_cpu_selection/data/tokenized'))
    val_words=np.array([len(t.split()) for t in data['val']['sentence']])
    reports=[]
    (OUT/'selections').mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        selections={}
        for dose in DOSES:
            sel=json.loads((REPO/'results/contrast_dose/selections'/f'{dose}__s{seed}.json').read_text())
            sha=sel.pop('sha256')
            if old.digest(sel)!=sha or sel['pool_sha256']!=meta['splits']['pool']['sha256']:
                raise ValueError('Training selection mismatch')
            selections[dose]=(set(sel['indices']),sha)
        union=set.union(*(x[0] for x in selections.values()))
        occupied=set(); training_grams=set(); training_exact=set()
        for i in union:
            trees=tree_map.get(keys[i],set())
            if not trees: raise ValueError(f'Unmapped training row {i}')
            occupied.update(trees)
            training_grams.update(grams(texts[i]))
            training_exact.add(old.norm(texts[i]))
        candidates={0:[],1:[]}
        for i,(key,text,label) in enumerate(zip(keys,texts,labels)):
            trees=tree_map.get(key,set())
            if (i not in union and len(trees)==1 and not (trees & occupied) and
                    old.norm(text) not in training_exact and not (grams(text)&training_grams)):
                candidates[int(label)].append(i)
        rng=np.random.default_rng(20261127+seed)
        selected=[]
        for label in (0,1):
            if len(candidates[label])<quota[label]: raise ValueError('Insufficient validation candidates')
            selected.extend(int(i) for i in rng.choice(candidates[label],quota[label],replace=False))
        selected.sort()
        tree_ids=[next(iter(tree_map[keys[i]])) for i in selected]
        if len(selected)!=2000 or len(set(selected))!=2000 or set(tree_ids)&occupied or set(selected)&union:
            raise ValueError('Group disjointness failed')
        if any(old.norm(texts[i]) in training_exact or grams(texts[i]) & training_grams for i in selected):
            raise ValueError('Exact or 8-gram overlap')
        source_selection={str(dose):selections[dose][1] for dose in DOSES}
        obj={'selection_seed':seed,'indices':selected,'tree_ids':tree_ids,'n':len(selected),
             'class_counts':dict(sorted(quota.items())),'pool_sha256':meta['splits']['pool']['sha256'],
             'prior_val_sha256':meta['splits']['val']['sha256'],'source_tree_sha256':old.TREE_SHA256,
             'training_selection_sha256':source_selection,'occupied_tree_sha256':old.digest(sorted(occupied)),
             'rng_seed':20261127+seed,'protocol':'experiments/12_tree_validation/PROTOCOL.md'}
        obj['sha256']=old.digest(obj)
        write_manifest(OUT/'selections'/f'group_val__s{seed}.json',obj)
        counts=Counter(tree_ids)
        reports.append({'seed':seed,'sha256':obj['sha256'],'candidate_counts':{str(k):len(v) for k,v in candidates.items()},
                        'unique_trees':len(counts),'max_rows_per_tree':max(counts.values()),'occupied_trees':len(occupied),
                        'validation_mean_words':float(np.mean([len(texts[i].split()) for i in selected])),
                        'validation_mean_tokens':float(np.mean([len(tokenized['pool'][i]['input_ids']) for i in selected])),
                        'previous_val_mean_words':float(val_words.mean()),
                        'previous_val_mean_tokens':float(np.mean([len(v) for v in tokenized['val']['input_ids']])),
                        'class_counts':dict(sorted(quota.items())),'train_val_exact':0,'train_val_shared_8gram':0})
    (OUT/'selection_audit.json').write_text(json.dumps({'runs':reports},indent=2)+'\n')
    for row in reports: print(json.dumps(row,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
