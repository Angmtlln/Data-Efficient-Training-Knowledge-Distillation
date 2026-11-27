"""Describe contradictory text forms in frozen checkpoint-validation sets."""
from collections import defaultdict
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'results/tree_validation'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import words

data,_=old.read_data()

def audit(rows):
    out={}
    for name,norm in [('exact_normalized',old.norm),('words_without_punctuation',lambda s:' '.join(words(s)))]:
        groups=defaultdict(list)
        for row in rows:
            key=norm(row['sentence'])
            if key:groups[key].append(row)
        conflicts=[group for group in groups.values() if len({int(r['label']) for r in group})>1]
        out[name]={'conflicting_groups':len(conflicts),'rows':sum(map(len,conflicts)),
                   'examples':[[{'text':r['sentence'],'label':int(r['label'])} for r in group] for group in conflicts[:5]]}
    return out

result={'old':audit(data['val'])}
for seed in (1103,1201,1301):
    group=json.loads((OUT/'selections'/f'group_val__s{seed}.json').read_text())
    sha=group.pop('sha256')
    if old.digest(group)!=sha:raise ValueError('Group checksum mismatch')
    result[str(seed)]=audit(data['pool'].select(group['indices']))
(OUT/'label_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print({key:{rule:{k:v for k,v in entry.items() if k!='examples'} for rule,entry in value.items()} for key,value in result.items()})
