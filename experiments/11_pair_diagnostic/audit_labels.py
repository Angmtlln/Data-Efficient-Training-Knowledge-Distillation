"""Describe ambiguous opposite labels; this does not change the frozen cohort."""
import json
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/pair_diagnostic'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
from audit_external import words

report = {}
for split in ('dev', 'test'):
    rows = json.loads((OUT / f'{split}.json').read_text())
    ambiguous = [r for r in rows if words(r['same']) == words(r['opposite'])]
    report[split] = {'n': len(rows), 'same_words_opposite_labels_n': len(ambiguous),
                     'tree_ids': [r['tree_id'] for r in ambiguous],
                     'mean_words': {key: sum(len(r[key].split()) for r in rows) / len(rows) for key in ('root','opposite','same')},
                     'root_label_counts': dict(Counter(r['root_label'] for r in rows)),
                     'examples': ambiguous}
(OUT / 'label_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print({split: {k: v for k, v in data.items() if k != 'examples'} for split, data in report.items()})
