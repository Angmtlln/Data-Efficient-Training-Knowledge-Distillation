"""Measure exact root-text overlap with previously inspected sentence evaluations."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'results/pair_diagnostic'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old

p=argparse.ArgumentParser()
p.add_argument('--sst-test',type=Path,required=True)
a=p.parse_args()
manifest=json.loads((REPO/'results/literature_strict/original_sst_manifest.json').read_text())
if old.sha(a.sst_test)!=manifest['test_sha256']:
    raise ValueError('Original SST file mismatch')
data,meta=old.read_data()
known={'dev':defaultdict(set),'test':defaultdict(set)}
for row in data['test']:
    known['dev'][old.norm(row['sentence'])].add(int(row['label']))
for line in a.sst_test.read_text().splitlines():
    label,text=line.split(' ',1)
    known['test'][old.norm(text)].add(int(label))
result={'sst_test_sha256':manifest['test_sha256'],'glue_validation_sha256':meta['splits']['test']['sha256'],'splits':{}}
for split in ('dev','test'):
    rows=json.loads((OUT/f'{split}.json').read_text())
    overlap=[r for r in rows if old.norm(r['root']) in known[split]]
    mismatched=[r['tree_id'] for r in overlap if r['root_label'] not in known[split][old.norm(r['root'])]]
    result['splits'][split]={'groups':len(rows),'prior_full_sentence_text_match':len(overlap),
                             'same_text_different_label':mismatched,'matched_tree_ids':[r['tree_id'] for r in overlap]}
(OUT/'test_exposure.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['splits'],indent=2))
