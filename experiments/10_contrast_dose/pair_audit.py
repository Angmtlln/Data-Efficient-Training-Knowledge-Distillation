"""Describe composition of the nested pair sets without evaluating a model."""
import json
import itertools
from collections import Counter, defaultdict
from pathlib import Path
import re
import statistics
import sys

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'results/contrast_dose'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import words

data,_ = old.read_data()
pairs = json.loads((OUT/'pairs.json').read_text())
neg = re.compile(r"\b(?:no|not|never|neither|nor|cannot)\b|n['’]t\b", re.I)
result = {}
for name, selected in [('first_62',pairs[:62]),('additional_49',pairs[62:]),('all_111',pairs)]:
    parents = [data['pool'][r] for r,c in selected]
    children = [data['pool'][c] for r,c in selected]
    result[name] = {'n':len(selected), 'parent_class_counts':dict(Counter(str(x['label']) for x in parents)),
                    'parent_mean_words':statistics.mean(len(x['sentence'].split()) for x in parents),
                    'child_mean_words':statistics.mean(len(x['sentence'].split()) for x in children),
                    'parent_with_negation_marker':sum(bool(neg.search(x['sentence'])) for x in parents),
                    'child_with_negation_marker':sum(bool(neg.search(x['sentence'])) for x in children),
                    'same_words_ignoring_punctuation':sum(words(a['sentence'])==words(b['sentence']) for a,b in zip(parents,children))}
selections = [set(json.loads((OUT/'selections'/f'0__s{seed}.json').read_text())['indices']) for seed in old.SEEDS]
overlap = [len(a & b) for a,b in itertools.combinations(selections,2)]
result['selection_conflicting_word_groups'] = {}
for seed in old.SEEDS:
    for n in (0,62,111):
        selection = json.loads((OUT/'selections'/f'{n}__s{seed}.json').read_text())
        groups = defaultdict(set)
        for i in selection['indices']:
            key = tuple(words(data['pool'][i]['sentence']))
            if key: groups[key].add(data['pool'][i]['label'])
        result['selection_conflicting_word_groups'][f'{n}__s{seed}'] = sum(len(v) > 1 for v in groups.values())
result['root_overlap_across_seeds'] = {'mean': statistics.mean(overlap), 'min': min(overlap), 'max': max(overlap), 'all_five': len(set.intersection(*selections))}
(OUT/'pair_audit.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
