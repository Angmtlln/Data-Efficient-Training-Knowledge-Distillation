"""Training diagnostics from saved Trainer logs, without rerunning training."""

import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/enn-report-mpl')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def collect_diagnostics(runs):
    """Return per-step metrics and per-run validation epoch summaries."""
    records = []
    checks = []
    for run in runs.itertuples():
        path = ROOT / 'results/raw' / run.part / 'runs' / run.run_id / 'progress.json'
        history = json.loads(path.read_text(encoding='utf-8'))['log_history']
        for entry in history:
            for metric in ['loss', 'eval_loss', 'eval_accuracy']:
                if metric in entry:
                    records.append(dict(part=run.part, name=run.name, seed=run.seed, step=entry['step'],
                                        epoch=entry['epoch'], metric=metric, value=entry[metric]))
        evaluations = [entry for entry in history if 'eval_accuracy' in entry]
        if len(evaluations) != 3:
            raise ValueError(f'{path}: expected three validation evaluations, got {len(evaluations)}')
        best = max(evaluations, key=lambda entry: entry['eval_accuracy'])
        checks.append(dict(part=run.part, name=run.name, seed=run.seed, best_epoch=best['epoch'],
                           val_epoch1_pct=100 * evaluations[0]['eval_accuracy'],
                           val_epoch3_pct=100 * evaluations[-1]['eval_accuracy'],
                           test_accuracy_pct=100 * run.accuracy))
    data = pd.DataFrame(records).drop_duplicates(['part', 'name', 'seed', 'step', 'metric'])
    return data, pd.DataFrame(checks)


def curve(ax, data, part, name, metric, label, color):
    selected = data[(data.part == part) & (data.name == name) & (data.metric == metric)]
    grouped = selected.groupby('step').agg(value=('value', 'mean'), low=('value', 'min'),
                                            high=('value', 'max'), epoch=('epoch', 'mean'),
                                            n=('value', 'count'))
    if not (grouped.n == 3).all():
        raise ValueError(f'Expected three runs for each plotted step: {part}/{name}/{metric}')
    factor = 100 if metric == 'eval_accuracy' else 1
    ax.plot(grouped.epoch, grouped.value * factor, color=color, label=label, lw=2,
            marker='o' if metric.startswith('eval') else None)
    ax.fill_between(grouped.epoch, grouped.low * factor, grouped.high * factor, color=color, alpha=.10)


def save(fig, out, name):
    fig.savefig(out / name, dpi=170, bbox_inches='tight')
    plt.close(fig)


def plot_part1(data, out):
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    methods = [('random', 'Случайный', '#71818a'),
               ('heldout_forgetting', 'Нестабильные примеры', '#31877b'),
               ('rare_words', 'Редкие слова', '#bf6b58')]
    for name, label, color in methods:
        curve(ax, data, 'part1', name, 'eval_accuracy', label, color)
    ax.set(xlabel='Эпоха ModernBERT', ylabel='Верных на внутренней проверке, %',
           title='Первая серия: как менялась точность', xticks=[1, 2, 3])
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    save(fig, out, 'training_part1.png')


def plot_losses(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    configs = [
        ('part1', [('random', 'Случайный', '#71818a'),
                   ('heldout_forgetting', 'Нестабильные', '#31877b'),
                   ('rare_words', 'Редкие слова', '#bf6b58')], 'Первая серия'),
        ('part2', [('skill_random', 'Случайный', '#71818a'),
                   ('negation_gradient', 'Градиент: отрицания', '#bf6b58'),
                   ('contrast_gradient', 'Градиент: противопоставления', '#467ea5')], 'Градиентный отбор'),
    ]
    for column, (part, methods, title) in enumerate(configs):
        for row, metric in enumerate(['loss', 'eval_loss']):
            ax = axes[row, column]
            for name, label, color in methods:
                curve(ax, data, part, name, metric, label, color)
            suffix = ' · обучение' if row == 0 else ' · внутренняя проверка'
            ax.set(xlabel='Эпоха ModernBERT', ylabel='Ошибка (cross-entropy)', title=title + suffix)
            ax.grid(alpha=.15)
            ax.set_ylim(bottom=0)
            if row == 1:
                ax.set_xticks([1, 2, 3])
        axes[0, column].legend(frameon=False, fontsize=9)
    save(fig, out, 'training_losses.png')


def main():
    out = ROOT / 'results/analysis'
    runs = pd.read_csv(out / 'all_runs.csv')
    data, checks = collect_diagnostics(runs)
    data.to_csv(out / 'training_diagnostics.csv', index=False)
    checks.to_csv(out / 'training_epochs.csv', index=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    plot_part1(data, out)
    plot_losses(data, out)
    print(checks.query("name in ['random','heldout_forgetting','rare_words','skill_random','negation_gradient','contrast_gradient']").to_string(index=False))
    print('Saved', len(data), 'log records; all plotted steps have 3 runs.')


if __name__ == '__main__':
    main()
