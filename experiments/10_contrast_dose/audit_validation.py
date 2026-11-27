"""Measure overlap with the phrase-level checkpoint-selection validation split."""
from pathlib import Path
import json
import sys

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'results/contrast_dose'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import grams

data,meta=old.read_data()
pool=data['pool']['sentence']
val=data['val']['sentence']
val_exact=[old.norm(t) for t in val]
val_grams=[grams(t) for t in val]
rows=[]
all_indices=set()
for seed in old.SEEDS:
    for n in (0,62,111):
        selection=json.loads((OUT/'selections'/f'{n}__s{seed}.json').read_text())
        checksum=selection.pop('sha256')
        if old.digest(selection)!=checksum: raise ValueError('Selection checksum mismatch')
        all_indices.update(selection['indices'])
        texts=[pool[i] for i in selection['indices']]
        exact={old.norm(t) for t in texts}
        train_grams=set()
        for t in texts: train_grams.update(grams(t))
        exact_ids=[i for i,t in enumerate(val_exact) if t in exact]
        gram_ids=[i for i,g in enumerate(val_grams) if g & train_grams]
        rows.append({'seed':seed,'count':n,'selection_sha256':checksum,'validation_n':len(val),
                     'exact_count':len(exact_ids),'shared_8gram_count':len(gram_ids)})
union_exact={old.norm(pool[i]) for i in all_indices}
union_grams=set()
for i in all_indices: union_grams.update(grams(pool[i]))
glue=data['test']['sentence']
glue_exact=[i for i,t in enumerate(glue) if old.norm(t) in union_exact]
glue_gram=[i for i,t in enumerate(glue) if grams(t) & union_grams]
result={'val_sha256':meta['splits']['val']['sha256'],'runs':rows,
        'glue_validation':{'sha256':meta['splits']['test']['sha256'],'n':len(glue),'exact_indices':glue_exact,'shared_8gram_indices':glue_gram},
        'note':'Overlap does not prove a shared parent tree and absence of an 8-gram does not exclude related phrases.'}
(OUT/'validation_overlap.json').write_text(json.dumps(result,indent=2)+'\n')
print('GLUE validation:',len(glue),'exact:',len(glue_exact),'shared 8-gram:',len(glue_gram))
for n in (0,62,111):
    group=[r for r in rows if r['count']==n]
    print(n,'exact range',min(r['exact_count'] for r in group),'-',max(r['exact_count'] for r in group),
          '8-gram range',min(r['shared_8gram_count'] for r in group),'-',max(r['shared_8gram_count'] for r in group),'of',len(val))
