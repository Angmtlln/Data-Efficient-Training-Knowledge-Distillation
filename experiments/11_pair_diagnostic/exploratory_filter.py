"""Post-hoc sensitivity: remove only pairs with identical word sequences."""
import csv
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'results/pair_diagnostic'
audit = json.loads((OUT / 'label_audit.json').read_text())
summary = {}
for split in ('dev', 'test'):
    excluded = set(audit[split]['tree_ids'])
    summary[split] = {}
    for method in ('roots', 'opposite', 'same'):
        scores = []
        for seed in (1103,1201,1301,1401,1501):
            path = OUT / 'runs' / split / f'cp_{method}__ss{seed}__ts{seed}' / 'predictions.csv'
            with path.open() as f:
                rows = [r for r in csv.DictReader(f) if int(r['tree_id']) not in excluded]
            scores.append({key: sum(r[f'{key}_label'] == r[f'{key}_pred'] for r in rows) / len(rows) for key in ('opposite','same')})
        summary[split][method] = {'n': len(rows), 'scores': scores}
(OUT / 'exploratory_filter.json').write_text(json.dumps(summary, indent=2) + '\n')
with (OUT / 'REPORT.md').open('a') as f:
    f.write('\n## Дополнительная проверка после просмотра результатов\n\n')
    f.write('После обнаружения неоднозначных меток исключены пары, где дочерние фразы состоят из одинаковых слов без пунктуации. Это незапланированный поисковый срез, а не исправленная независимая разметка.\n\n')
    f.write('| Часть | Обучение | Пар | Контрастная accuracy, % | Неконтрастная accuracy, % |\n|---|---|---:|---:|---:|\n')
    for split, methods in summary.items():
        for method, data in methods.items():
            opp = 100 * statistics.mean(r['opposite'] for r in data['scores'])
            same = 100 * statistics.mean(r['same'] for r in data['scores'])
            f.write(f"| {split} | {method} | {data['n']} | {opp:.2f} | {same:.2f} |\n")
    f.write('\nРазрыв сохраняется, однако правило устраняет лишь один заметный тип противоречий; остальные метки и различия фраз не проверены независимой разметкой.\n')
