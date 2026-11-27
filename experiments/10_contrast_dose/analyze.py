"""Validate and summarize all planned runs, with paired differences and plots."""
import csv
import json
from pathlib import Path
import statistics as stats
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/contrast_dose'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old


def checked(path, dataset):
    info = json.loads((path / 'metrics.json').read_text())
    with (path / 'predictions.csv').open() as f:
        rows = list(csv.DictReader(f))
    labels = [int(r['label']) for r in rows]
    predictions = [int(r['prediction']) for r in rows]
    reported = info['metrics'] if dataset == 'glue' else info
    for name, value in [('accuracy', accuracy_score(labels, predictions)), ('macro_f1', f1_score(labels, predictions, average='macro'))]:
        if abs(reported[name] - value) > 1e-10:
            raise ValueError(f'Metric mismatch in {path}: {name}')
    ids = [r.get('orig_idx', r.get('source_idx')) for r in rows]
    return info, ids, labels, predictions, reported


def main():
    datasets = [('glue', 'GLUE validation'), ('original_sst', 'Открытый SST test'), ('imdb', 'IMDb')]
    lines = ['# Количество контрастных подфраз', '',
             'Пять связанных seed; проценты — среднее ± выборочное SD, F1 — macro-F1. Протокол зафиксирован до обучения: `experiments/10_contrast_dose/PROTOCOL.md`.', '']
    summary = {}
    run_metadata = []
    external_masks = json.loads((OUT / 'external_overlap.json').read_text())['masks']
    glue_mask = json.loads((OUT / 'validation_overlap.json').read_text())['glue_validation']
    for dataset, title in datasets:
        values = {n: [] for n in (0, 62, 111)}
        reference = None
        for seed in old.SEEDS:
            for n in (0, 62, 111):
                runid = f'dose_{n}__ss{seed}__ts{seed}'
                directory = OUT / ('runs' if dataset == 'glue' else f'{dataset}_runs') / runid
                info, ids, labels, pred, metrics = checked(directory, dataset)
                selection = json.loads((OUT / 'selections' / f'{n}__s{seed}.json').read_text())
                if info['selection_sha256'] != selection['sha256']:
                    raise ValueError('Run selection mismatch')
                if dataset == 'glue':
                    if (info['name'] != f'dose_{n}' or info['selection_seed'] != seed or
                            info['training_seed'] != seed or info['pilot'] or info['split'] != 'test'):
                        raise ValueError('Unexpected training configuration')
                    run_metadata.append({key: info[key] for key in ('name','selection_seed','training_seed','seconds',
                                         'device','torch','transformers','model_revision','best_metric')})
                if reference is None:
                    reference = (ids, labels)
                elif (ids, labels) != reference:
                    raise ValueError(f'Inconsistent dataset order for {dataset}')
                if dataset == 'glue':
                    if glue_mask['n'] != len(ids): raise ValueError('GLUE mask length mismatch')
                    excluded=set(glue_mask['exact_indices']) | set(glue_mask['shared_8gram_indices'])
                    clean=[i for i in range(len(ids)) if i not in excluded]
                else:
                    clean=external_masks[dataset]['clean_indices']
                cy=[labels[i] for i in clean]; cp=[pred[i] for i in clean]
                clean_acc=float(accuracy_score(cy,cp)); clean_f1=float(f1_score(cy,cp,average='macro'))
                if dataset != 'glue' and (abs(metrics['clean_accuracy']-clean_acc)>1e-10 or
                                          abs(metrics['clean_macro_f1']-clean_f1)>1e-10):
                    raise ValueError('Clean metric mismatch')
                metrics=dict(metrics, clean_accuracy=clean_acc, clean_macro_f1=clean_f1, clean_n=len(clean))
                values[n].append(metrics)
        lines += [f'## {title} (n={len(reference[0])})', '', '| Подфразы | Accuracy ± SD, % | Macro-F1, % | Δ к 0, п.п. |', '|---|---:|---:|---:|']
        summary[dataset] = {}
        for n in (0, 62, 111):
            acc = [100 * v['accuracy'] for v in values[n]]
            f1 = [100 * v['macro_f1'] for v in values[n]]
            delta = [100 * (a['accuracy'] - b['accuracy']) for a, b in zip(values[n], values[0])]
            summary[dataset][str(n)] = {'accuracy': acc, 'macro_f1': f1, 'delta_vs_zero': delta}
            lines.append(f'| {n} | {stats.mean(acc):.2f} ± {stats.stdev(acc):.2f} | {stats.mean(f1):.2f} | {stats.mean(delta):+.2f} |')
        lines += ['', f"Очищенный срез без точных совпадений и общих 8-грамм с обучающими выборками: {values[0][0]['clean_n']} строк.", '',
                  '| Подфразы | Очищенная accuracy ± SD, % | Δ к 0, п.п. |', '|---|---:|---:|']
        for n in (0,62,111):
            acc=[100*r['clean_accuracy'] for r in values[n]]
            delta=[100*(a['clean_accuracy']-b['clean_accuracy']) for a,b in zip(values[n],values[0])]
            lines.append(f'| {n} | {stats.mean(acc):.2f} ± {stats.stdev(acc):.2f} | {stats.mean(delta):+.2f} |')
        lines += ['', 'Разницы accuracy по seed 1103 / 1201 / 1301 / 1401 / 1501, п.п.:']
        for a, b in ((111, 0), (111, 62), (62, 0)):
            d = [100 * (x['accuracy'] - y['accuracy']) for x,y in zip(values[a], values[b])]
            lines.append(f'- {a} − {b}: ' + ' / '.join(f'{x:+.2f}' for x in d) + f'; среднее {stats.mean(d):+.2f}.')
        lines.append('')
    glue_delta=summary['glue']['111']['delta_vs_zero']
    sst_delta=summary['original_sst']['111']['delta_vs_zero']
    imdb_delta=summary['imdb']['111']['delta_vs_zero']
    report_62=[a-b for a,b in zip(summary['glue']['111']['accuracy'],summary['glue']['62']['accuracy'])]
    lines += ['## Интерпретация', '',
              f"На GLUE validation 111 пар превосходят контроль в {sum(d>0 for d in glue_delta)} из пяти seed, в среднем на {stats.mean(glue_delta):+.2f} п.п.; разница с 62 парами составляет {stats.mean(report_62):+.2f} п.п. На открытом SST test разница с контролем составляет {stats.mean(sst_delta):+.2f} п.п., на IMDb — {stats.mean(imdb_delta):+.2f} п.п.; направления по seed различаются.", '',
              'Все тесты ранее изучались, а пять seed используют один набор пар. Эти результаты не подтверждают устойчивого преимущества на новых данных и не отделяют влияние контраста от других свойств выбранных фраз.', '']
    signatures = {tuple(r[k] for k in ('device','torch','transformers','model_revision')) for r in run_metadata}
    summary['run_metadata'] = run_metadata
    summary['environment_signature_count'] = len(signatures)
    audit = json.loads((OUT / 'selection_audit.json').read_text())['runs']
    lines += ['## Состав и ограничения', '',
              'Сравниваются ровно 6 534 примера; все 111 родителей оставлены в каждом варианте, состав классов совпадает в пределах seed. 62 пары вложены в 111, причём все пять seed используют одни и те же пары.', '',
              '| Подфразы | Среднее число слов | Токены на эпоху до padding |', '|---|---:|---:|']
    for n in (0,62,111):
        rows = [r for r in audit if r['count'] == n]
        lines.append(f"| {n} | {stats.mean(r['words_mean'] for r in rows):.2f} | {stats.mean(r['tokens_per_epoch'] for r in rows):,.0f} |")
    lines += ['', f"Для {len(run_metadata)} обучений число различных сочетаний device / PyTorch / Transformers / версии модели: {len(signatures)}. Время запуска, включая обучение и проверку, от {min(r['seconds'] for r in run_metadata)/60:.1f} до {max(r['seconds'] for r in run_metadata)/60:.1f} минуты; эти времена зависят от нагрузки устройства."]
    pairs = json.loads((OUT / 'pair_audit.json').read_text())
    first, extra = pairs['first_62'], pairs['additional_49']
    collisions = pairs['selection_conflicting_word_groups']
    lines += ['', f"В 15 выборках число групп с противоположными метками и одинаковыми словами без пунктуации: от {min(collisions.values())} до {max(collisions.values())}. Это не исключает другие проблемы меток."]
    overlap_audit = json.loads((OUT / 'validation_overlap.json').read_text())
    val_audit = overlap_audit['runs']
    counts = [r['shared_8gram_count'] for r in val_audit]
    glue_audit = overlap_audit['glue_validation']
    lines += ['', f"У GLUE validation относительно объединения обучающих выборок {len(glue_audit['exact_indices'])} точных совпадений и {len(glue_audit['shared_8gram_indices'])} из {glue_audit['n']} предложений с общей 8-граммой; другие формы пересечений не исключены."]
    lines += ['', f"С внутренней val, по которой выбирается эпоха, общую 8-грамму имеют {min(counts)}–{max(counts)} из 2 000 фраз; точных совпадений нет. Это признак возможной связи фраз, но не доказательство общего дерева. Подробнее: `validation_overlap.json`."]
    tree_audit = json.loads((OUT / 'validation_tree_overlap.json').read_text())['runs']
    tree_counts = [r['val_unique_source_and_selected_root'] for r in tree_audit]
    lines += ['', f"Строгое сопоставление с оригинальными деревьями обнаружило {min(tree_counts)}–{max(tree_counts)} из 2 000 фраз внутренней val как узлы того же дерева, что и полное предложение в обучении. Неоднозначные совпадения исключены. Эта внутренняя val используется при выборе эпохи; GLUE validation — нет. Подробности в `validation_tree_overlap.json`."]
    overlap = pairs['root_overlap_across_seeds']
    lines += ['', f"В разных seed базовые наборы сильно пересекаются: в среднем {overlap['mean']:.1f} общих строк из 6 534; seed одновременно меняет обучение и небольшую часть фона."]
    lines += ['', f"У первых 62 и следующих 49 подфраз средняя длина составляет {first['child_mean_words']:.1f} и {extra['child_mean_words']:.1f} слова; родители имеют отрицательную / положительную метку соответственно {first['parent_class_counts']['0']} / {first['parent_class_counts']['1']} и {extra['parent_class_counts']['0']} / {extra['parent_class_counts']['1']}. Эти отличия не позволяют считать 111−62 эффектом только количества.", '', 'Токены до padding не равны FLOPs. Вместе с числом меняется и состав добавленных примеров. '
              'Выборки GLUE validation, открытый SST test и IMDb уже изучались в проекте, поэтому это поисковая, а не слепая проверка; '
              'существуют другие различия между условиями и риск пересечения фраз с внутренней val. '
              'Неоднозначные метки подфраз, фиксированный набор пар и небольшое число seed ограничивают обобщение. '
              'Расход на просмотр меток всего пула не входит в бюджет 10%.',
              '', 'Дополнительные оценки без точных и 8-граммных пересечений с объединением обучающих выборок сохранены в `*_runs/*/metrics.json`; исключение пересечений не устраняет другие формы утечки.', '', '![Парные различия по seed](comparison.png)', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, (dataset, title) in zip(axes, datasets):
        base = summary[dataset]['0']['accuracy']
        for i in range(len(old.SEEDS)):
            ax.plot([0, 62, 111], [summary[dataset][str(n)]['accuracy'][i] - base[i] for n in (0,62,111)], alpha=.55, marker='o', label=str(old.SEEDS[i]))
        means = [stats.mean(summary[dataset][str(n)]['delta_vs_zero']) for n in (0,62,111)]
        ax.plot([0,62,111], means, color='black', linewidth=2.5, marker='o', label='Среднее')
        ax.axhline(0, color='grey', linewidth=.7)
        ax.set(title=title, xlabel='Количество подфраз', ylabel='Δ accuracy, п.п.')
        ax.set_xticks([0,62,111])
        ax.grid(alpha=.2)
    handles,labels=axes[-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=6,fontsize=8,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1))
    fig.savefig(OUT / 'comparison.png', dpi=170)
    plt.close(fig)
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
