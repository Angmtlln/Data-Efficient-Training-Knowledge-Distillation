"""Exploratory paired bootstrap over fixed-model seeds and test parent groups."""
import csv
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'results/pair_diagnostic'
seeds = (1103,1201,1301,1401,1501)
methods = ('roots','opposite','same')
matrices = {}
ids_reference = None
for method in methods:
    matrices[method] = []
    for seed in seeds:
        path = OUT / 'runs/test' / f'cp_{method}__ss{seed}__ts{seed}' / 'predictions.csv'
        with path.open() as f:
            rows = list(csv.DictReader(f))
        ids = [int(r['tree_id']) for r in rows]
        if ids_reference is None:
            ids_reference = ids
        if ids != ids_reference:
            raise ValueError('Parent group order differs')
        matrices[method].append(np.asarray([[int(r[f'{k}_pred'] == r[f'{k}_label']) for k in ('opposite','same')] for r in rows]))
    matrices[method] = np.asarray(matrices[method])

rng = np.random.default_rng(3407)
seed_samples = rng.integers(0, len(seeds), size=(10000, len(seeds)))
parent_samples = rng.integers(0, len(ids_reference), size=(10000, len(ids_reference)))

def bootstrap(x):
    estimates = np.empty(len(seed_samples))
    for i, (s, p) in enumerate(zip(seed_samples, parent_samples)):
        estimates[i] = x[s][:, p].mean()
    return {'mean_pp': float(100*x.mean()), 'percentile_95_pp': (100*np.quantile(estimates,[.025,.975])).tolist()}

out = {}
for method in methods:
    x = matrices[method]
    out[f'{method}_opposite_minus_same_children'] = bootstrap(x[:,:,0] - x[:,:,1])
out['training_opposite_minus_same_on_opposite_children'] = bootstrap(matrices['opposite'][:,:,0] - matrices['same'][:,:,0])
out['bootstrap_draws'] = len(seed_samples)
out['note'] = 'Exploratory; resampling parent groups and five seeds conditions on fixed data, labels and training pair selection. No correction for multiple comparisons.'
(OUT / 'bootstrap.json').write_text(json.dumps(out, indent=2) + '\n')
with (OUT / 'REPORT.md').open('a') as f:
    f.write('\n## Исследовательская оценка неопределённости\n\n')
    f.write('Попарный bootstrap по 86 родителям и пяти seed, 10 000 повторов; анализ добавлен после просмотра результатов. '
            'Интервалы зависят от конкретного набора деревьев и неизменных меток, не учитывают отбор гипотез и не исправляют ошибки разметки.\n\n')
    for name, label in [('roots_opposite_minus_same_children','Целые предложения: accuracy контрастных минус неконтрастных подфраз'),
                        ('training_opposite_minus_same_on_opposite_children','Контрастное минус неконтрастное обучение на контрастных подфразах')]:
        row=out[name]; lo,hi=row['percentile_95_pp']
        f.write(f"- {label}: {row['mean_pp']:+.2f} п.п., 95% bootstrap-интервал [{lo:+.2f}; {hi:+.2f}] п.п.\n")
print(json.dumps(out, indent=2))
