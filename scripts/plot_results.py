"""Figures computed from saved metrics and per-epoch logs."""

import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/enn-report-mpl')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE = '#3B73A5'
GREEN = '#268576'
RED = '#C46B59'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold', 'axes.titlepad': 16,
})


def save(fig, out, name):
    fig.savefig(out / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def delta_chart(summary, part, names, labels, base, title, out, file):
    metrics = summary[summary.part == part].set_index('name')
    differences = metrics.loc[names].accuracy_pct - metrics.loc[base, 'accuracy_pct']
    fig, ax = plt.subplots(figsize=(9, 3.8), layout='constrained')
    positions = np.arange(len(differences))
    ax.barh(positions, differences, color=[GREEN if value >= 0 else RED for value in differences], height=.55)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.axvline(0, color='#687782', lw=1)
    ax.spines[['left', 'bottom']].set_visible(False)
    ax.tick_params(axis='both', length=0)
    ax.set_xlim(min(-.2, float(differences.min()) - .35), max(.3, float(differences.max()) + .35))
    for position, value in enumerate(differences):
        ax.text(value + (.035 if value >= 0 else -.035), position, f'{value:+.2f}',
                va='center', ha='left' if value >= 0 else 'right', fontweight='bold')
    ax.set_xlabel('Разница со случайным отбором, п.п.')
    ax.set_title(title)
    ax.grid(axis='x', alpha=.12)
    ax.set_axisbelow(True)
    save(fig, out, file)


def plot_target_vs_total(part2, out):
    baseline = part2.loc['skill_random']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    configs = zip(axes, ['negation', 'contrast'], ['negation_pct', 'contrast_pct'],
                  ['Отрицания', 'Противопоставления'])
    for ax, prefix, column, title in configs:
        names = [prefix + '_keyword', prefix + '_embedding']
        all_values = part2.loc[names].accuracy_pct - baseline.accuracy_pct
        target_values = part2.loc[names, column] - baseline[column]
        for values, offset, color, label in [(all_values, -.18, BLUE, 'Весь тест'),
                                             (target_values, .18, GREEN, 'Целевые фразы')]:
            bars = ax.bar(np.arange(2) + offset, values, width=.32, color=color, label=label)
            ax.bar_label(bars, labels=[f'{value:+.2f}' for value in values], padding=4, fontsize=10)
        ax.set_xticks([0, 1], ['По словам', 'По сходству'])
        ax.axhline(0, color='#7b8794', lw=1)
        ax.set_title(title)
        ax.set_ylabel('Разница с контролем, п.п.')
        ax.grid(axis='y', alpha=.12)
        ax.set_axisbelow(True)
        limits = list(all_values) + list(target_values)
        ax.set_ylim(min(limits + [0]) - 1.1, max(limits + [0]) + 1.1)
    axes[0].legend(frameon=False, loc='lower right')
    save(fig, out, 'skills_target_vs_total.png')


def plot_gradient_accuracy(part2, out):
    names = ['skill_random', 'negation_gradient', 'negation_randomref_gradient',
             'contrast_gradient', 'contrast_randomref_gradient']
    labels = ['Случайный\nотбор', 'Отрицания', 'Отрицания:\nслучайный\nориентир',
              'Противо-\nпоставления', 'Противо-\nпоставления:\nслучайный ориентир']
    values = part2.loc[names].accuracy_pct
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    bars = ax.bar(labels, values, color=[GREEN] + [RED] * 4, width=.6)
    ax.bar_label(bars, labels=[f'{value:.2f}%' for value in values], padding=5)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Верных ответов, %')
    ax.set_title('Градиентный отбор: все четыре варианта хуже контроля')
    ax.grid(axis='y', alpha=.13)
    ax.set_axisbelow(True)
    save(fig, out, 'gradient_accuracy.png')


def plot_pair_seeds(runs, out):
    names = ['pair_random', 'pair_matched_random', 'pair_pairs', 'pair_broken_pairs']
    labels = ['Случайный', 'С похожей\nдлиной', 'Целые пары', 'Замена\nучастника']
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    for position, (seed, color) in enumerate(zip([17, 42, 101], [BLUE, GREEN, RED])):
        values = [100 * runs[(runs.part == 'part2') & (runs.name == name) & (runs.seed == seed)].accuracy.iloc[0]
                  for name in names]
        ax.scatter(np.arange(4) + (position - 1) * .15, values, color=color, s=65, label=f'Запуск {seed}')
    ax.set_xticks(range(4), labels)
    ax.set_ylabel('Верных ответов, %')
    ax.set_title('Пары: результат зависит от запуска')
    ax.grid(axis='y', alpha=.15)
    ax.legend(frameon=False, ncol=3, loc='lower center')
    ax.margins(y=.25)
    save(fig, out, 'pairs_seeds.png')


def validation_history(runs):
    records = []
    for run in runs.itertuples():
        path = ROOT / 'results/raw' / run.part / 'runs' / run.run_id / 'progress.json'
        for entry in json.loads(path.read_text(encoding='utf-8')).get('log_history', []):
            if 'eval_accuracy' in entry:
                records.append({'part': run.part, 'name': run.name, 'seed': run.seed,
                                'epoch': entry['epoch'], 'accuracy_pct': 100 * entry['eval_accuracy']})
    return pd.DataFrame(records).drop_duplicates(['part', 'name', 'seed', 'epoch'], keep='last')


def plot_validation_history(history, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    configs = [
        (['skill_random', 'negation_keyword', 'negation_embedding'],
         ['Случайный', 'По словам', 'По сходству'], 'Отрицания: слова и сходство'),
        (['skill_random', 'negation_gradient', 'contrast_gradient'],
         ['Случайный', 'Градиент: отрицания', 'Градиент: противопоставления'], 'Отбор по градиенту'),
    ]
    for ax, (names, labels, title) in zip(axes, configs):
        for name, label, color in zip(names, labels, [GREEN, RED, BLUE]):
            values = history[(history.part == 'part2') & (history.name == name)]
            grouped = values.groupby('epoch').accuracy_pct.agg(['mean', 'min', 'max', 'count'])
            if len(grouped) != 3 or not (grouped['count'] == 3).all():
                raise ValueError(f'Expected three runs for each validation epoch: {name}')
            ax.plot(grouped.index, grouped['mean'], marker='o', color=color, label=label)
            ax.fill_between(grouped.index, grouped['min'], grouped['max'], alpha=.12, color=color)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel('Эпоха')
        ax.set_ylabel('Верных на внутренней проверке, %')
        ax.set_title(title)
        ax.grid(alpha=.13)
        ax.legend(frameon=False, fontsize=9, loc='best')
    save(fig, out, 'learning_validation.png')


def plot_results(summary, out):
    delta_chart(summary, 'part1', ['heldout_forgetting', 'dedup_exact', 'lexical_diversity', 'rare_words'],
                ['Нестабильные примеры', 'Без повторов', 'Разнообразие слов', 'Редкие слова'],
                'random', 'Что изменилось относительно случайных 10%', out, 'part1_all_accuracy.png')
    delta_chart(summary, 'part3', ['grad_raw_mix25', 'grad_nobias_mix25', 'grad_randomref_nobias_mix25', 'neg_embedding_mix25'],
                ['Градиент', 'Градиент без bias', 'Градиент, случайный ориентир', 'Сходство с отрицаниями'],
                'skill_matched_random_v2', 'Исправления: удалось ли обойти контроль?', out, 'part3_skills_all_accuracy.png')
    part2 = summary[summary.part == 'part2'].set_index('name')
    plot_target_vs_total(part2, out)
    plot_gradient_accuracy(part2, out)
    runs = pd.read_csv(out / 'all_runs.csv')
    plot_pair_seeds(runs, out)
    history = validation_history(runs)
    history.to_csv(out / 'learning_validation.csv', index=False)
    plot_validation_history(history, out)


if __name__ == '__main__':
    output = ROOT / 'results/analysis'
    plot_results(pd.read_csv(output / 'all_summary.csv'), output)
