"""Plot the frozen pair diagnostic and explicitly post-hoc sensitivity slice."""
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'results/pair_diagnostic'
methods = ('roots', 'opposite', 'same')
labels = ('Целые\nпредложения', 'Контрастные\nподфразы', 'Неконтрастные\nподфразы')
seeds = (1103, 1201, 1301, 1401, 1501)
excluded = set(json.loads((OUT / 'label_audit.json').read_text())['test']['tree_ids'])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, filtered in zip(axes, (False, True)):
    matrix = {kind: [] for kind in ('opposite', 'same')}
    for method in methods:
        per_seed = {kind: [] for kind in matrix}
        for seed in seeds:
            path = OUT / 'runs/test' / f'cp_{method}__ss{seed}__ts{seed}' / 'predictions.csv'
            with path.open() as f:
                rows = [r for r in csv.DictReader(f) if not filtered or int(r['tree_id']) not in excluded]
            for kind in matrix:
                per_seed[kind].append(100 * sum(r[f'{kind}_label'] == r[f'{kind}_pred'] for r in rows) / len(rows))
        for kind in matrix:
            matrix[kind].append(per_seed[kind])
    x = np.arange(len(methods)); width = .32
    for offset, kind, label, color in [(-width / 2, 'opposite', 'Контрастная подфраза', '#9b4d60'),
                                        (width / 2, 'same', 'Неконтрастная подфраза', '#316d87')]:
        values = matrix[kind]
        ax.bar(x + offset, [statistics.mean(a) for a in values], width,
               yerr=[statistics.stdev(a) for a in values], capsize=3, label=label, color=color)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_title('После исключения 6 спорных пар (n=80)' if filtered else 'Все заранее выбранные пары (n=86)', fontsize=10)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Accuracy подфраз, %')
axes[1].legend(loc='lower left', fontsize=8)
fig.suptitle('Как модели отвечают на подфразы SST', fontsize=14, weight='bold')
fig.text(.5, -.02, 'Среднее ± SD по пяти seed; фильтрация справа придумана после оценки. Новой независимой проверки меток не было.', ha='center', fontsize=9)
fig.tight_layout(rect=(0, .02, 1, .93))
fig.savefig(OUT / 'contrast_accuracy.png', dpi=160, bbox_inches='tight')
plt.close(fig)
