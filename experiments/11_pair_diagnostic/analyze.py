"""Summarize all paired seeds without selecting favorable runs."""
import json
from pathlib import Path
import statistics as stats
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/pair_diagnostic'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old

lines = ['# Диагностика пар предложений и подфраз', '',
         'Пять парных seed; проценты — среднее ± выборочное SD. Описание выборки и ограничения: `experiments/11_pair_diagnostic/PROTOCOL.md`.', '']
summary = {}
for split in ('dev', 'test'):
    values = {}
    for method in old.METHODS:
        values[method] = []
        for seed in old.SEEDS:
            path = OUT / 'runs' / split / f'cp_{method}__ss{seed}__ts{seed}' / 'metrics.json'
            values[method].append(json.loads(path.read_text()))
    n = values['roots'][0]['n']
    lines += [f'## {split}: {n} родителей', '',
              '| Обучение | Целое предложение | Контрастная подфраза | Пара: оба верны | Неконтрастная подфраза | Пара: оба верны |',
              '|---|---:|---:|---:|---:|---:|']
    keys = ['root_accuracy', 'opposite_accuracy', 'opposite_pair_both_correct', 'same_accuracy', 'same_pair_both_correct']
    for method in old.METHODS:
        cells = []
        for key in keys:
            v = [100 * r[key] for r in values[method]]
            cells.append(f'{stats.mean(v):.2f} ± {stats.stdev(v):.2f}')
        lines.append('| ' + method + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Парные разницы между обучением с контрастными и неконтрастными подфразами, п.п. по seed 1103 / 1201 / 1301 / 1401 / 1501:']
    summary[split] = {}
    for key in ('opposite_accuracy', 'opposite_pair_both_correct', 'same_accuracy', 'same_pair_both_correct'):
        ds = [100 * (a[key] - b[key]) for a, b in zip(values['opposite'], values['same'])]
        summary[split][key] = ds
        lines.append(f'- {key}: ' + ' / '.join(f'{d:+.2f}' for d in ds) + f'; среднее {stats.mean(ds):+.2f}.')
    lines.append('')
lines += ['Эти же полные предложения ранее изучались, поэтому проверка поисковая. Дочерние метки не прошли новую независимую проверку, '
          'пять seed используют один и тот же набор пар, а один неверный ответ на test меняет метрику примерно на 1.16 п.п. '
          'Контрастные и неконтрастные фразы могут отличаться другими свойствами, кроме тональности.', '']
(OUT / 'REPORT.md').write_text('\n'.join(lines))
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('\n'.join(lines))
audit = json.loads((OUT / 'label_audit.json').read_text())
with (OUT / 'REPORT.md').open('a') as f:
    f.write('\n## Проверка разметки и состава\n\n')
    for split in ('dev', 'test'):
        a = audit[split]
        f.write(f"- {split}: в {a['same_words_opposite_labels_n']} из {a['n']} случаев тексты двух дочерних фраз состоят из одинаковых слов после удаления пунктуации, хотя их метки противоположны. ")
        f.write(f"Средняя длина контрастной / неконтрастной подфразы: {a['mean_words']['opposite']:.1f} / {a['mean_words']['same']:.1f} слова.\n")
    ex = audit['test']['examples'][0]
    f.write('\nНапример, тестовое дерево ' + str(ex['tree_id']) + ': «' + ex['opposite'] + '» размечено как отрицательное, а «' + ex['same'] + '» — как положительное. ')
    f.write('Это тревожный признак неоднозначной разметки, а не самостоятельное доказательство ошибки модели; одинаковые слова определены грубым правилом, игнорирующим пунктуацию. ')
    f.write('Аудит выполнен после просмотра предсказаний, состав основной выборки не изменялся. Вывод о понимании контекста требует независимой ручной проверки и нового набора.\n')
