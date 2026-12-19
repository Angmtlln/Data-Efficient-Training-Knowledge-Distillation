"""Post-hoc descriptive checks for class, length, and literal negation."""
import csv
import json
from pathlib import Path
import re
import statistics

OUT = Path(__file__).resolve().parents[2] / 'results/pair_diagnostic'
rows = json.loads((OUT / 'test.json').read_text())
neg = re.compile(r"\b(?:no|not|never|neither|nor|cannot)\b|n['’]t\b", re.I)
groups = {
    'root_negative': [i for i,r in enumerate(rows) if r['root_label'] == 0],
    'root_positive': [i for i,r in enumerate(rows) if r['root_label'] == 1],
    'opposite_has_negation': [i for i,r in enumerate(rows) if neg.search(r['opposite'])],
    'opposite_no_negation': [i for i,r in enumerate(rows) if not neg.search(r['opposite'])],
}
results = {}
for method in ('roots','opposite','same'):
    data = []
    for seed in (1103,1201,1301,1401,1501):
        with (OUT/'runs/test'/f'cp_{method}__ss{seed}__ts{seed}'/'predictions.csv').open() as f:
            preds = list(csv.DictReader(f))
        if [int(r['tree_id']) for r in preds] != [r['tree_id'] for r in rows]:
            raise ValueError('Order mismatch')
        data.append(preds)
    results[method] = {}
    for group, indices in groups.items():
        results[method][group] = {'n':len(indices), 'accuracy':{kind:statistics.mean(
            sum(model[i][f'{kind}_pred'] == model[i][f'{kind}_label'] for i in indices)/len(indices) for model in data)
            for kind in ('root','opposite','same')}}
(OUT/'strata.json').write_text(json.dumps(results, indent=2)+'\n')
with (OUT/'REPORT.md').open('a') as f:
    f.write('\n## Разрезы, изученные после оценки\n\n')
    f.write('Описательно, только test и модель, обученная на целых предложениях; объединённые средние по пяти seed. '
            'Размеры малы; текстовый поиск отрицаний не определяет смысл и не доказывает причину ошибки.\n\n')
    f.write('| Срез | Родителей | Accuracy контрастной подфразы, % | Accuracy неконтрастной, % |\n|---|---:|---:|---:|\n')
    for group, a in results['roots'].items():
        f.write(f"| {group} | {a['n']} | {100*a['accuracy']['opposite']:.2f} | {100*a['accuracy']['same']:.2f} |\n")
print(json.dumps(results['roots'], indent=2))
