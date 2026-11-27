"""Make a blinded, randomly ordered annotation sample without model outputs or gold labels."""
import csv
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / 'results/pair_diagnostic'
source = json.loads((OUT / 'test.json').read_text())
rng = random.Random(20261127)
chosen = rng.sample(source, 30)
entries = [(row, field) for row in chosen for field in ('root','opposite','same')]
rng.shuffle(entries)
keys = []
review = []
for index, (row, field) in enumerate(entries, 1):
    code = f'R{index:03d}'
    review.append({'id':code, 'text':row[field], 'independent_label':'', 'confidence':'', 'comment':''})
    keys.append({'id':code, 'tree_id':row['tree_id'], 'role':field, 'sst_label':row[f'{field}_label']})
for name in ('reviewer_a.csv','reviewer_b.csv'):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(review[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(review)
(OUT / 'review_key.json').write_text(json.dumps({'seed':20261127, 'entries':keys}, indent=2) + '\n')
print('Prepared 30 randomly sampled parent groups, 90 blinded rows per reviewer.')
