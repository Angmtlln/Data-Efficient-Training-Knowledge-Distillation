"""Count contradictory surface forms in the source training pool; not inferred errors."""
from collections import defaultdict
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'results/pair_diagnostic'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import words

data,_ = old.read_data()
roots,_,_,_,labels,texts,_ = old.build_candidates(data)

def summarize(indices, norm):
    groups = defaultdict(list)
    for i in indices:
        key = norm(texts[i])
        if key:
            groups[key].append(i)
    conflicting = [ids for ids in groups.values() if len({int(labels[i]) for i in ids}) > 1]
    return {'n_rows':len(indices), 'n_distinct_normalized_texts':len(groups), 'conflicting_groups':len(conflicting),
            'rows_in_conflicting_groups':sum(map(len,conflicting)),
            'conflicting_groups_at_least_8_words':sum(len(words(texts[ids[0]])) >= 8 for ids in conflicting),
            'examples':[[{'pool_index':int(i),'label':int(labels[i]),'text':texts[i]} for i in ids[:4]] for ids in conflicting[:8]]}

report = {}
for name, indices in [('pool',list(range(len(texts)))),('eligible_full_sentences',roots)]:
    report[name] = {'normalized_punctuation_preserved':summarize(indices,old.norm),
                    'word_sequence_ignores_punctuation':summarize(indices,lambda s:' '.join(words(s)))}
(OUT/'pool_label_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({group:{rule:{k:v for k,v in value.items() if k!='examples'} for rule,value in results.items()} for group,results in report.items()},indent=2))
