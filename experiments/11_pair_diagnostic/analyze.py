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
         'Пять парных seed; проценты — среднее ± выборочное SD. Описание выборки и ограничения: `experiments/11_pair_diagnostic/PROTOCOL.md`.', '',
         '![Сравнение подфраз на исходном и дополнительном срезах](contrast_accuracy.png)', '']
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
lines += ['Большинство полных предложений ранее изучалось, поэтому проверка поисковая. Исходные SST-метки получены от людей; дочерние метки выбранных пар не прошли новую независимую проверку, '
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
pool = json.loads((OUT / 'pool_label_audit.json').read_text())
exact = pool['pool']['normalized_punctuation_preserved']
loose = pool['pool']['word_sequence_ignores_punctuation']
full = pool['eligible_full_sentences']['word_sequence_ignores_punctuation']
with (OUT / 'REPORT.md').open('a') as f:
    f.write('\n## Противоречивые метки одинаковых форм в обучающем пуле\n\n')
    f.write(f"Отдельно после основной оценки проверены все {exact['n_rows']:,} фраз пула и {full['n_rows']:,} доступных полных предложений. ")
    f.write(f"После нормализации регистра и пробелов **с сохранением пунктуации** во всём пуле найдены {exact['conflicting_groups']} группы ({exact['rows_in_conflicting_groups']} строк) с одинаковым текстом и разными метками: все четыре — отдельные слова. ")
    f.write(f"По более грубому правилу, которое оставляет только последовательность буквенно-цифровых токенов и игнорирует пунктуацию, найдено {loose['conflicting_groups']} групп ({loose['rows_in_conflicting_groups']} строк), из них {loose['conflicting_groups_at_least_8_words']} содержат минимум восемь токенов. ")
    f.write(f"Среди доступных целых предложений таких групп {full['conflicting_groups']} по более грубому правилу. Подробные определения и примеры — в `pool_label_audit.json`, код — `experiments/11_pair_diagnostic/audit_pool.py`.\n\n")
    f.write('Это не число доказанных ошибок: удаление пунктуации меняет текст и иногда смысл, отдельные слова могут иметь неоднозначную тональность вне контекста, а разные исходные фразы могут иметь одинаковую поверхность. Проверка обнаруживает лишь точные совпадения по выбранным правилам, не все подозрительные метки. Отсутствие обнаруженных групп у целых предложений само по себе не объясняет их качество: различаются и другие свойства данных.\n')

trees = json.loads((OUT / 'tree_conflicts.json').read_text())
within = trees['groups_by_source_relationship']['both_labels_in_same_tree']
with (OUT / 'REPORT.md').open('a') as f:
    f.write(f"\nИз {trees['candidate_groups']} групп, совпадающих по словам, {within} удалось сопоставить с узлами **одного и того же исходного дерева**, имеющими противоположные бинарные метки. ")
    f.write('Это указывает на возможный вклад аннотации узлов; совпадение без пунктуации не доказывает ошибки. Подробности и примеры в `tree_conflicts.json`.\n')

exposure = json.loads((OUT / 'test_exposure.json').read_text())['splits']
with (OUT / 'REPORT.md').open('a') as f:
    f.write('\n## Сопоставление с ранее изученными тестами\n\n')
    f.write(f"Точное совпадение после нормализации текста полного предложения с ранее изученными наборами: dev {exposure['dev']['prior_full_sentence_text_match']} из {exposure['dev']['groups']} с GLUE validation, test {exposure['test']['prior_full_sentence_text_match']} из {exposure['test']['groups']} с открытым SST test. ")
    f.write('У совпавших текстов метка родителя совпала. Несовпадение по этому простому правилу не доказывает независимость; версии деревьев отличаются. Аудит доступен в `test_exposure.json`.\n')
