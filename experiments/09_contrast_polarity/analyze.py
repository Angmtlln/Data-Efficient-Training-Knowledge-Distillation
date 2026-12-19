"""Verify all saved predictions and summarize matched comparisons by seed."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import evaluate
import prepare

NAMES = {'roots': 'Целые предложения', 'opposite': 'Контрастные подфразы', 'same': 'Неконтрастные подфразы'}
TITLES = {'glue_val': 'GLUE validation', 'original_sst': 'Открытый SST test',
          'original_sst_clean': 'Открытый SST test без пересечений', 'imdb': 'IMDb', 'imdb_clean': 'IMDb без пересечений'}


def predictions(path, expected_ids, expected_labels):
    with path.open(newline='') as file:
        reader = csv.DictReader(file)
        first = reader.fieldnames[0]
        rows = list(reader)
    if [int(row[first]) for row in rows] != list(expected_ids):
        raise ValueError(f'Prediction indices differ: {path}')
    if [int(row['label']) for row in rows] != list(expected_labels):
        raise ValueError(f'Prediction labels differ: {path}')
    return np.asarray([int(row['prediction']) for row in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--imdb-source', type=Path, required=True)
    parser.add_argument('--sst-test', type=Path, required=True)
    args = parser.parse_args()
    sources = evaluate.load_sources(args.imdb_source, args.sst_test)
    dataset, _ = prepare.read_data()
    sources['glue_val'] = {'ids': dataset['test']['orig_idx'], 'labels': dataset['test']['label']}
    audit = json.loads((prepare.ROOT / 'external_overlap.json').read_text())
    overlap = {(row['dataset'], row['method'], row['seed']): row for row in audit['rows']}
    for name in ('original_sst', 'imdb'):
        mask = audit['masks'][name]
        if mask['data_sha256'] != sources[name]['data_sha256']:
            raise ValueError('Overlap audit dataset mismatch')
        sources[name]['clean_indices'] = np.asarray(mask['clean_indices'], dtype=int)

    all_runs = []
    saved_predictions = {}
    environments = {}
    for seed in prepare.SEEDS:
        for method in prepare.METHODS:
            runid = f'cp_{method}__ss{seed}__ts{seed}'
            selection = json.loads((prepare.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
            expected = selection.pop('sha256')
            if prepare.digest(selection) != expected:
                raise ValueError(f'Selection hash mismatch: {runid}')
            train_info = json.loads((prepare.ROOT / 'runs' / runid / 'metrics.json').read_text())
            if (train_info['selection_sha256'] != expected or train_info['pilot'] or train_info['training_seed'] != seed or
                    train_info['split'] != 'test'):
                raise ValueError(f'Invalid training result: {runid}')
            environments[(method, seed)] = {field: train_info.get(field) for field in
                                            ('device', 'model_revision', 'python', 'platform', 'torch', 'transformers')}
            checkpoint = prepare.REPO / 'outputs/contrast_polarity/checkpoints' / runid / Path(train_info['best_checkpoint']).name
            checkpoint_sha = evaluate.file_hash(checkpoint / 'model.safetensors')
            for name in ('glue_val', 'original_sst', 'imdb'):
                source = sources[name]
                run_dir = prepare.ROOT / ('runs' if name == 'glue_val' else f'{name}_runs') / runid
                info = train_info if name == 'glue_val' else json.loads((run_dir / 'metrics.json').read_text())
                if info['selection_sha256'] != expected:
                    raise ValueError(f'Evaluation selection mismatch: {name}/{runid}')
                if name != 'glue_val' and (info['data_sha256'] != source['data_sha256'] or
                                           info['checkpoint_sha256'] != checkpoint_sha or
                                           overlap[name, method, seed]['selection_sha256'] != expected):
                    raise ValueError(f'External provenance mismatch: {name}/{runid}')
                pred = predictions(run_dir / 'predictions.csv', source['ids'], source['labels'])
                labels = np.asarray(source['labels'])
                metric = info['metrics'] if name == 'glue_val' else info
                accuracy = float(accuracy_score(labels, pred))
                f1 = float(f1_score(labels, pred, average='macro'))
                if abs(accuracy - metric['accuracy']) > 1e-12 or abs(f1 - metric['macro_f1']) > 1e-12:
                    raise ValueError(f'Full metric mismatch: {name}/{runid}')
                all_runs.append({'dataset': name, 'method': method, 'seed': seed, 'accuracy': accuracy, 'macro_f1': f1})
                saved_predictions[name, method, seed] = (pred, labels)
                if name != 'glue_val':
                    ids = source['clean_indices']
                    clean_acc = float(accuracy_score(labels[ids], pred[ids]))
                    clean_f1 = float(f1_score(labels[ids], pred[ids], average='macro'))
                    if (len(ids) != metric['clean_n'] or abs(clean_acc - metric['clean_accuracy']) > 1e-12 or
                            abs(clean_f1 - metric['clean_macro_f1']) > 1e-12):
                        raise ValueError(f'Clean metric mismatch: {name}/{runid}')
                    all_runs.append({'dataset': f'{name}_clean', 'method': method, 'seed': seed,
                                     'accuracy': clean_acc, 'macro_f1': clean_f1})
                    saved_predictions[f'{name}_clean', method, seed] = (pred[ids], labels[ids])
    lookup = {(r['dataset'], r['method'], r['seed']): r for r in all_runs}
    summary = []
    for name in TITLES:
        for method in prepare.METHODS:
            accuracy = np.asarray([lookup[name, method, seed]['accuracy'] for seed in prepare.SEEDS])
            macro_f1 = np.asarray([lookup[name, method, seed]['macro_f1'] for seed in prepare.SEEDS])
            baseline = np.asarray([lookup[name, 'roots', seed]['accuracy'] for seed in prepare.SEEDS])
            summary.append({'dataset': name, 'method': method, 'accuracy_mean': float(accuracy.mean()),
                            'accuracy_sd': float(accuracy.std(ddof=1)), 'macro_f1_mean': float(macro_f1.mean()),
                            'accuracy_by_seed': accuracy.tolist(), 'delta_vs_roots_pp': ((accuracy - baseline) * 100).tolist()})
    difference = []
    changed_answers = []
    for name in TITLES:
        values = [(lookup[name, 'opposite', seed]['accuracy'] - lookup[name, 'same', seed]['accuracy']) * 100
                  for seed in prepare.SEEDS]
        difference.append({'dataset': name, 'opposite_minus_same_pp': values, 'mean_pp': float(np.mean(values))})
        for seed in prepare.SEEDS:
            for method, reference in (('opposite', 'same'), ('opposite', 'roots'), ('same', 'roots')):
                pred, labels = saved_predictions[name, method, seed]
                control, control_labels = saved_predictions[name, reference, seed]
                if not np.array_equal(labels, control_labels):
                    raise ValueError('Comparison labels differ')
                changed_answers.append({'dataset': name, 'seed': seed, 'method': method, 'reference': reference,
                                        'correct_only_method': int(((pred == labels) & (control != labels)).sum()),
                                        'correct_only_reference': int(((pred != labels) & (control == labels)).sum())})
    env_differences = []
    for seed in prepare.SEEDS:
        for method in ('opposite', 'same'):
            for key, value in environments[(method, seed)].items():
                if value != environments[('roots', seed)][key]:
                    env_differences.append({'seed': seed, 'method': method, 'field': key})
    (prepare.ROOT / 'analysis.json').write_text(json.dumps({'runs': all_runs, 'summary': summary,
                  'opposite_vs_same': difference, 'changed_answers': changed_answers,
                  'environment_differences': env_differences}, indent=2) + '\n')

    selection_audit = json.loads((prepare.ROOT / 'selection_audit.json').read_text())
    grouped = {(row['dataset'], row['method']): row for row in summary}
    comparisons = {row['dataset']: row for row in difference}
    lines = ['# Контрастные и неконтрастные подфразы', '',
             '15 обучений ModernBERT: три варианта × пять связанных seed. Протокол, критерии отбора и '
             'ограничения: `experiments/09_contrast_polarity/PROTOCOL.md`.', '',
             '## Состав выборок', '',
             f"Всего {selection_audit['selected_pairs']} одинаковых родителей во всех опытах; их проверенные ранее "
             'контрастные дети и выбранные по деревьям неконтрастные дети входят в разные варианты. '
             'Общий фон — 6472 строки, размер каждого набора 6534; добавки сбалансированы по классам.', '',
             '| Метод | Средняя длина подвыборки, слова | Длина добавленных подфраз, слова | Токены / эпоха |',
             '|---|---:|---:|---:|']
    for method in prepare.METHODS:
        rows = [row for row in selection_audit['runs'] if row['method'] == method]
        added = '—' if method == 'roots' else f"{np.mean([row['added_mean_words'] for row in rows]):.2f}"
        lines.append(f"| {NAMES[method]} | {np.mean([row['mean_words'] for row in rows]):.2f} | {added} | "
                     f"{np.mean([row['tokens_per_epoch'] for row in rows])/1000:.1f} тыс. |")
    lines += ['', 'У неконтрастных подфраз средняя длина выше: тональность и длина изменены совместно. '
              'Общее число токенов указано до padding и не равно FLOPs.', '']
    characteristics = prepare.ROOT / 'pair_characteristics.json'
    if characteristics.exists():
        groups = json.loads(characteristics.read_text())['groups']
        opposite, same = groups['opposite'], groups['same']
        lines += [f"Буквальные маркеры противопоставления обнаружены в {opposite['contrast_marker_count']} из "
                  f"{opposite['n']} контрастных и {same['contrast_marker_count']} из {same['n']} неконтрастных подфраз; "
                  f"маркеры отрицания — в {opposite['negation_marker_count']} и {same['negation_marker_count']} соответственно. "
                  'Это автоматические текстовые признаки, а не разметка смысла; они показывают дополнительное различие условий.', '']
    lines += ['## Метрики', '',
              'Accuracy: среднее ± выборочное стандартное отклонение по пяти seed; macro-F1 усреднён по seed. '
              'Δ — разница с целыми предложениями в процентных пунктах.', '']
    for name, title in TITLES.items():
        lines += [f'### {title}', '', '| Метод | Accuracy ± SD, % | Macro-F1, % | Δ к целым, п.п. |', '|---|---:|---:|---:|']
        for method in prepare.METHODS:
            row = grouped[name, method]
            lines.append(f"| {NAMES[method]} | {100*row['accuracy_mean']:.2f} ± {100*row['accuracy_sd']:.2f} | "
                         f"{100*row['macro_f1_mean']:.2f} | {np.mean(row['delta_vs_roots_pp']):+.2f} |")
        c = comparisons[name]
        values = ' / '.join(f'{value:+.2f}' for value in c['opposite_minus_same_pp'])
        lines += ['', f"Контрастные − неконтрастные: **{c['mean_pp']:+.2f} п.п.**; "
                  f'по seed 1103 / 1201 / 1301 / 1401 / 1501: {values} п.п.', '']
    lines += ['## Интерпретация', '',
              'Средние разницы малы относительно разброса между запусками; направление можно оценить по отдельным seed, но не считать доказанным преимуществом.', '']
    for name in ('glue_val', 'original_sst', 'imdb'):
        row = comparisons[name]
        positive = sum(value > 1e-10 for value in row['opposite_minus_same_pp'])
        negative = sum(value < -1e-10 for value in row['opposite_minus_same_pp'])
        ties = len(row['opposite_minus_same_pp']) - positive - negative
        lines.append(f"- {TITLES[name]}: контрастные − неконтрастные {row['mean_pp']:+.2f} п.п.; "
                     f"положительных / отрицательных / нулевых разниц: {positive} / {negative} / {ties} из пяти.")
    lines += ['', '![Парные разницы accuracy](comparison.png)', '',
              '### Изменения ответов на GLUE validation', '',
              '| Seed | Верно только с контрастными | Верно только с неконтрастными |', '|---|---:|---:|']
    for row in changed_answers:
        if row['dataset'] == 'glue_val' and row['method'] == 'opposite' and row['reference'] == 'same':
            lines.append(f"| {row['seed']} | {row['correct_only_method']} | {row['correct_only_reference']} |")
    lines += ['', '## Важные ограничения', '',
              '- Все пять seed используют один и тот же набор из 62 пар; одновременно меняются выборка фона и seed обучения.',
              '- Унаследованная val разделена по фразам, а не по деревьям. Точное удаление совпадений с val/test не устраняет все общие исходные предложения.',
              '- GLUE validation и оба внешних набора ранее изучались в проекте; это поисковая проверка, не новый слепой тест.',
              '- Контрастные пары прошли один текстовый просмотр ассистентом в опыте Сони; неконтрастные отобраны по исходным меткам деревьев без независимой человеческой проверки.',
              '- Подфразы отличаются по длине, маркерам отрицания и противопоставления и прочему содержанию; сравнение не изолирует причинный эффект смены тональности.',
              '- Оценки без пересечений исключают объединение строк с точным совпадением или общим 8-граммом с любой из 15 выборок: 4 строки SST и 3 IMDb. Другие формы пересечения и данные предобучения не проверены.',
              '- 10% — бюджет обучения ModernBERT, не бюджет разметки и поиска по исходным деревьям.',
              f"- По сохранённым метаданным различий окружения внутри пяти парных сравнений: {len(env_differences)}. Это не гарантирует полной идентичности вычислений.", '']
    (prepare.ROOT / 'REPORT.md').write_text('\n'.join(lines))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    methods = ('opposite', 'same')
    for ax, name in zip(axes, ('glue_val', 'original_sst', 'imdb')):
        for i, method in enumerate(methods):
            values = grouped[name, method]['delta_vs_roots_pp']
            ax.scatter(values, i + np.linspace(-.15, .15, len(values)), s=28, color='#588693')
            ax.scatter([np.mean(values)], [i], marker='D', s=40, color='#d86e56', zorder=3)
        ax.axvline(0, color='#888', linewidth=1)
        ax.grid(axis='x', alpha=.2)
        ax.set_title(TITLES[name])
        ax.set_xlabel('Δ accuracy к целым, п.п.')
        ax.set_yticks(range(2), [NAMES[m] for m in methods])
        ax.invert_yaxis()
    fig.suptitle('Точки — отдельные seed, ромб — среднее')
    fig.tight_layout()
    fig.savefig(prepare.ROOT / 'comparison.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
