"""Trace conflicting word sequences back to labeled nodes in source training trees."""
from collections import defaultdict, Counter
import json
from pathlib import Path
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'results/pair_diagnostic'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import words

data,_=old.read_data()
texts=data['pool']['sentence']
labels=data['pool']['label']
groups=defaultdict(list)
for i,text in enumerate(texts):
    key=tuple(words(text))
    if key: groups[key].append(i)
conflicts={key:ids for key,ids in groups.items() if len({int(labels[i]) for i in ids})>1}
lookup=defaultdict(set)
for key,ids in conflicts.items():
    for i in ids:
        lookup[(old.norm(texts[i]),int(labels[i]))].add(key)
tree_ids=defaultdict(lambda: [set(),set()])
source=old.HERE/'inputs/sst_train.parquet'
if old.sha(source)!=old.TREE_SHA256: raise ValueError('Tree source mismatch')
for tree_id,tree in enumerate(pd.read_parquet(source)['ptb_tree']):
    root,nodes=old.parse_tree(tree)
    for score,node_words in nodes:
        if score == 2: continue
        label=int(score>2)
        for key in lookup.get((old.norm(' '.join(node_words)),label),()):
            tree_ids[key][label].add(tree_id)
counts=Counter(); long_counts=Counter(); examples=[]
for key,ids in conflicts.items():
    negatives,positives=tree_ids[key]
    if not negatives or not positives: status='no_matching_source_node'
    elif negatives & positives: status='both_labels_in_same_tree'
    else: status='labels_only_in_different_trees'
    counts[status]+=1
    if len(key) >= 8: long_counts[status]+=1
    if status=='both_labels_in_same_tree' and len(examples)<5:
        examples.append({'words':' '.join(key),'shared_tree_ids':sorted(negatives & positives)[:3],
                         'entries':[{'pool_index':int(i),'label':int(labels[i]),'text':texts[i]} for i in ids[:4]]})
result={'tree_sha256':old.TREE_SHA256,'candidate_groups':len(conflicts),'groups_by_source_relationship':counts,'groups_at_least_8_words_by_source_relationship':long_counts,'examples':examples,
        'caveat':'Token normalization removes punctuation; matching opposite labels within one tree is a warning for review, not proof of incorrect sentiment.'}
(OUT/'tree_conflicts.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='examples'},indent=2))
