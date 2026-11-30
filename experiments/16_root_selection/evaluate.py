"""Verify completed runs, evaluate open SST test and summarize paired comparisons."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.stats import t as student_t
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_shared_evaluation(repo):
    path = repo / 'experiments/13_independent_evaluation/evaluate.py'
    spec = importlib.util.spec_from_file_location('sst_independent_evaluation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_plan(path):
    plan = load_json(path)
    methods, seeds = plan['methods'], plan['seeds']
    if (len(methods) < 2 or len(set(methods)) != len(methods)
            or any(not re.fullmatch(r'[a-zA-Z0-9_]+', method) for method in methods)
            or plan['baseline'] not in methods or plan['primary'] != 'sst'):
        raise ValueError(f'Invalid experiment methods or primary metric: {path}')
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or not all(type(seed) is int for seed in seeds):
        raise ValueError(f'Invalid paired seeds: {path}')
    comparisons = []
    for first, second in plan.get('comparisons', []):
        if first not in methods or second not in methods or first == second:
            raise ValueError(f'Invalid additional comparison: {first}/{second}')
        if (first, second) not in comparisons:
            comparisons.append((first, second))
    comparisons.extend((method, plan['baseline']) for method in methods
                       if method != plan['baseline'] and (method, plan['baseline']) not in comparisons)
    return plan, comparisons


def load_sst(repo, source, shared):
    manifest = load_json(repo / 'results/literature_strict/original_sst_manifest.json')
    if shared.previous.file_hash(source) != manifest['test_sha256']:
        raise ValueError('Open SST test file checksum differs from the frozen source.')
    texts, labels = [], []
    for line in source.read_text(encoding='utf-8').splitlines():
        label, text = line.split(' ', 1)
        if label not in ('0', '1'):
            raise ValueError('Non-binary SST label.')
        text = text.replace('-lrb-', '(').replace('-rrb-', ')')
        texts.append(re.sub(r'\\+/', '/', text))
        labels.append(int(label))
    ids = list(range(len(texts)))
    if len(ids) != manifest['n'] or shared.old.digest(list(zip(ids, texts, labels))) != manifest['data_sha256']:
        raise ValueError('Open SST test rows differ from the frozen source.')
    return ids, texts, labels, manifest


def load_selection(path, digest, snapshot, pool_n):
    selection = load_json(path)
    sha = selection.pop('sha256')
    if digest(selection) != sha or selection['pool_sha256'] != snapshot['splits']['pool']['sha256']:
        raise ValueError(f'Selection provenance differs: {path}')
    indices = selection['indices']
    if (not indices or len(set(indices)) != len(indices)
            or not all(type(i) is int and 0 <= i < pool_n for i in indices)
            or selection.get('n', len(indices)) != len(indices)):
        raise ValueError(f'Invalid selection indices: {path}')
    return selection, sha


def load_runs(repo, output, plan, snapshot, pool_n, shared):
    runs = []
    frozen_validation = None
    planned = {row['seed']: row for row in plan.get('runs', [])}
    if 'runs' in plan and (len(plan['runs']) != len(plan['seeds']) or set(planned) != set(plan['seeds'])):
        raise ValueError('Frozen per-seed records do not match the plan.')
    expected_config = plan.get('training_config_sha256')
    if expected_config and shared.previous.file_hash(repo / 'experiments/01_cpu_selection/config.json') != expected_config:
        raise ValueError('Training configuration differs from the frozen plan.')
    for seed in plan['seeds']:
        validation, validation_sha = load_selection(
            output / 'selections' / f'validation__s{seed}.json', shared.old.digest, snapshot, pool_n,
        )
        if validation.get('selection_seed') != seed or validation.get('prior_val_sha256') != snapshot['splits']['val']['sha256']:
            raise ValueError(f'Validation provenance differs for seed {seed}.')
        if frozen_validation is None:
            frozen_validation = validation['indices']
        if validation['indices'] != frozen_validation:
            raise ValueError(f'Validation rows are not common across seeds: {seed}')
        if planned and planned[seed]['validation_sha256'] != validation_sha:
            raise ValueError(f'Validation is not the frozen planned selection: {seed}')
        for method in plan['methods']:
            runid = f'{method}__ss{seed}__ts{seed}'
            selection, selection_sha = load_selection(
                output / 'selections' / f'{method}__s{seed}.json', shared.old.digest, snapshot, pool_n,
            )
            if (selection['name'] != method or selection['selection_seed'] != seed
                    or len(selection['indices']) != plan.get('budget', 6534)
                    or set(selection['indices']) & set(validation['indices'])
                    or selection_sha not in validation['training_selection_sha256'].values()):
                raise ValueError(f'Selection or validation mismatch: {runid}')
            if planned and planned[seed]['selection_hashes'][method] != selection_sha:
                raise ValueError(f'Training selection differs from the frozen plan: {runid}')
            run_dir = output / 'runs' / runid
            metrics = run_dir / 'metrics.json'
            info = load_json(metrics)
            expected = {
                'training_seed': seed, 'selection_seed': seed, 'name': method,
                'selection_sha256': selection_sha, 'validation_selection_sha256': validation_sha,
                'split': 'test', 'pilot': False,
            }
            if any(info.get(key) != value for key, value in expected.items()):
                raise ValueError(f'Incomplete or mismatched training run: {runid}')
            checkpoint_name = Path(info['best_checkpoint']).name
            if not re.fullmatch(r'checkpoint-[0-9]+', checkpoint_name):
                raise ValueError(f'Invalid best checkpoint name: {runid}')
            run_ckpt = repo / 'outputs/root_selection/checkpoints' / runid
            checkpoint = run_ckpt / checkpoint_name
            if (run_ckpt / 'validation_selection.sha256').read_text(encoding='utf-8').strip() != validation_sha:
                raise ValueError(f'Checkpoint validation marker differs: {runid}')
            if not (checkpoint / 'model.safetensors').is_file():
                raise ValueError(f'Missing checkpoint weights: {checkpoint}')
            runs.append({
                'runid': runid, 'method': method, 'seed': seed,
                'train_indices': selection['indices'], 'validation_indices': validation['indices'],
                'checkpoint': checkpoint, 'info': info, 'run_dir': run_dir,
                'train_tokens_per_epoch': planned.get(seed, {}).get('token_totals', {}).get(method),
            })
    return runs


def common_mask(texts, training_texts, shared):
    prep = shared.study_prepare
    old_words = set()
    old_grams = set()
    for text in training_texts:
        old_words.add(tuple(prep.words(text)))
        old_grams.update(prep.grams(text))
    exact = np.asarray([tuple(prep.words(text)) in old_words for text in texts])
    ngram = np.asarray([bool(prep.grams(text) & old_grams) for text in texts])
    return ~(exact | ngram), {
        'exact_ids': np.flatnonzero(exact).tolist(),
        'shared_8gram_ids': np.flatnonzero(ngram).tolist(),
        'removed_ids': np.flatnonzero(exact | ngram).tolist(),
    }


def read_glue(run, glue, shared):
    with (run['run_dir'] / 'predictions.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    ids = [int(row['orig_idx']) for row in rows]
    labels = np.asarray([int(row['label']) for row in rows])
    prediction = np.asarray([int(row['prediction']) for row in rows])
    prob = np.asarray([float(row['p_positive']) for row in rows])
    if (ids != list(glue['orig_idx']) or not np.array_equal(labels, glue['label'])
            or not np.all(np.isin(prediction, [0, 1])) or not np.all(np.isfinite(prob) & (prob >= 0) & (prob <= 1))):
        raise ValueError(f'GLUE predictions do not match frozen rows: {run["runid"]}')
    scores = shared.binary_score(labels, prediction, np.ones(len(labels), dtype=bool))
    for key in ('accuracy', 'macro_f1'):
        if not np.isclose(scores[key], run['info']['metrics'][key], rtol=0, atol=1e-10):
            raise ValueError(f'GLUE metric does not match predictions: {run["runid"]}/{key}')
    return scores


def sst_scores(shared, arrays, prediction):
    labels = arrays['labels']
    return {
        'sst': shared.binary_score(labels, prediction, np.ones(len(labels), dtype=bool)),
        'sst_clean': shared.binary_score(labels, prediction, arrays['clean']),
    }


def run_evaluation(run, shared, arrays, sst_manifest, sst_input_hash, output, pad_token_id, plan_hash, args):
    target = output / 'external' / run['runid']
    metadata_path = target / 'metadata.json'
    prediction_path = target / 'predictions.npz'
    info = run['info']
    sha = shared.previous.file_hash
    expected = {
        'runid': run['runid'],
        'seed': run['seed'],
        'method': run['method'],
        'plan_sha256': plan_hash,
        'selection_sha256': info['selection_sha256'],
        'validation_selection_sha256': info['validation_selection_sha256'],
        'checkpoint_sha256': sha(run['checkpoint'] / 'model.safetensors'),
        'checkpoint_config_sha256': sha(run['checkpoint'] / 'config.json'),
        'metrics_sha256': sha(run['run_dir'] / 'metrics.json'),
        'glue_predictions_sha256': sha(run['run_dir'] / 'predictions.csv'),
        'sst_source_sha256': sst_manifest['test_sha256'],
        'sst_data_sha256': sst_manifest['data_sha256'],
        'sst_input_sha256': sst_input_hash,
        'max_length': 64, 'batch_size': 64, 'threshold': 0.5,
    }
    fields = ('row_ids', 'labels', 'clean', 'truncated')
    if not metadata_path.exists():
        if args.verify_only:
            raise ValueError(f'Missing external predictions: {run["runid"]}')
        device = args.device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None)
        if device is None:
            raise ValueError('CUDA or MPS is required by default. Choose --device cpu for CPU.')
        model = AutoModelForSequenceClassification.from_pretrained(
            str(run['checkpoint']), attn_implementation='sdpa', local_files_only=True,
        ).to(device).eval()
        started = time.monotonic()
        probability = shared.infer(model, arrays, pad_token_id, device, 64, False)
        duration = time.monotonic() - started
        prediction = (probability >= 0.5).astype(np.uint8)
        if not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1)):
            raise ValueError(f'Non-finite or out-of-range model prediction: {run["runid"]}')
        target.mkdir(parents=True, exist_ok=True)
        temporary = prediction_path.with_suffix('.npz.tmp')
        payload = {field: arrays[field] for field in fields}
        with temporary.open('wb') as file:
            np.savez_compressed(file, **payload, prediction=prediction, p_positive=probability)
        temporary.replace(prediction_path)
        write_json(metadata_path, {
            **expected, 'prediction_sha256': sha(prediction_path), 'device': device,
            'torch': torch.__version__, 'seconds': duration,
            'scores': sst_scores(shared, arrays, prediction),
        })
        del model
        if device == 'mps':
            torch.mps.empty_cache()
        elif device == 'cuda':
            torch.cuda.empty_cache()
        print(f'Evaluated {run["runid"]} in {duration:.1f} s', flush=True)
    metadata = load_json(metadata_path)
    if (any(metadata.get(key) != value for key, value in expected.items())
            or metadata['prediction_sha256'] != sha(prediction_path)):
        raise ValueError(f'External prediction provenance mismatch: {run["runid"]}')
    with np.load(prediction_path, allow_pickle=False) as data:
        if any(not np.array_equal(data[field], arrays[field]) for field in fields):
            raise ValueError(f'Prediction rows differ: {run["runid"]}')
        probability, prediction = data['p_positive'], data['prediction']
        if (probability.shape != arrays['labels'].shape
                or not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1))
                or not np.array_equal(prediction, (probability >= 0.5).astype(np.uint8))):
            raise ValueError(f'Invalid saved predictions: {run["runid"]}')
    scores = sst_scores(shared, arrays, prediction)
    if scores != metadata['scores']:
        raise ValueError(f'Recomputed SST metrics differ: {run["runid"]}')
    return scores, metadata['device']


def outcome(scores):
    return {
        'mean_accuracy': float(np.mean([row['accuracy'] for row in scores])),
        'sd_accuracy': float(np.std([row['accuracy'] for row in scores], ddof=1)),
        'mean_macro_f1': float(np.mean([row['macro_f1'] for row in scores])),
        'n_eval': scores[0]['n'],
    }


def paired(first, second, seeds):
    diffs = np.asarray([a['accuracy'] - b['accuracy'] for a, b in zip(first, second)])
    mean = float(diffs.mean())
    half_width = float(student_t.ppf(0.975, len(diffs) - 1) * diffs.std(ddof=1) / np.sqrt(len(diffs)))
    wins = sum(a['correct'] > b['correct'] for a, b in zip(first, second))
    losses = sum(a['correct'] < b['correct'] for a, b in zip(first, second))
    return {
        'mean_delta_accuracy': mean,
        'seed_t_interval_95': [mean - half_width, mean + half_width],
        'wins': wins, 'ties': len(diffs) - wins - losses, 'losses': losses,
        'delta_by_seed': dict(zip(seeds, diffs.tolist())),
    }


def report(output, plan, comparisons, runs, overlap, plan_hash):
    names = plan.get('labels', {})
    name = lambda method: names.get(method, method)
    sections = [
        ('sst', 'Открытый SST binary test'),
        ('sst_clean', 'SST test без совпадений по тексту и 8-граммам'),
        ('glue', 'GLUE validation'),
    ]
    environments = sorted({
        tuple(run['info'].get(key, '') for key in ('device', 'torch', 'transformers', 'model_revision'))
        for run in runs
    })
    eval_devices = sorted({run['eval_device'] for run in runs})
    summary = {
        'baseline': plan['baseline'], 'seeds': plan['seeds'], 'primary': plan['primary'], 'plan_sha256': plan_hash,
        'train_environments': [dict(zip(('device', 'torch', 'transformers', 'model_revision'), e)) for e in environments],
        'evaluation_devices': eval_devices, 'overlap': overlap, 'datasets': {},
    }
    rows = []
    for run in runs:
        for dataset, _ in sections:
            rows.append({
                'method': run['method'], 'seed': run['seed'], 'dataset': dataset,
                'num_updates': run['info']['global_step'], 'seconds': run['info']['seconds'],
                'train_tokens_per_epoch': run['train_tokens_per_epoch'],
                **run['scores'][dataset],
            })
    temporary = output / 'per_seed.csv.tmp'
    with temporary.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / 'per_seed.csv')

    budget = f'{len(runs[0]["train_indices"]):,}'.replace(',', '\u202f')
    lines = [
        '# Целые предложения и отбор фрагментов SST-2', '',
        f'Количество проверенных запусков — {len(runs)}. Общих seed — {len(plan["seeds"])}. '
        f'Размер обучающей выборки каждого запуска — {budget}. '
        'Основная метрика — accuracy на открытом SST binary test. '
        'Каждая метрика пересчитана по сохранённым предсказаниям. '
        'Состав и правила сравнения приведены в [протоколе](../../experiments/16_root_selection/PROTOCOL.md).', '',
    ]
    if 'swaps_per_class' in plan:
        swaps = plan['swaps_per_class']
        lines += [f'В двух вариантах с подфразами заменено по {2 * swaps} предложений, '
                  f'по {swaps} на класс. Внутренний набор общий. '
                  'Число токенов на эпоху без padding записано в per_seed.csv.', '']
    per_method = {
        method: sorted([run for run in runs if run['method'] == method], key=lambda run: plan['seeds'].index(run['seed']))
        for method in plan['methods']
    }
    for dataset, title in sections:
        results = {method: [run['scores'][dataset] for run in subset] for method, subset in per_method.items()}
        means = {method: outcome(scores) for method, scores in results.items()}
        pair_rows = [
            {'method': method, 'control': control, **paired(results[method], results[control], plan['seeds'])}
            for method, control in comparisons
        ]
        ranked = sorted(means, key=lambda method: -means[method]['mean_accuracy'])
        top_accuracy = means[ranked[0]]['mean_accuracy']
        top = [method for method in ranked if np.isclose(means[method]['mean_accuracy'], top_accuracy, atol=1e-12, rtol=0)]
        summary['datasets'][dataset] = {'methods': means, 'comparisons': pair_rows, 'top_mean_methods': top}
        if dataset == plan['primary']:
            top_names = ', '.join(name(method) for method in top)
            lines += [f'Наибольшая средняя accuracy на основном тесте — **{100 * top_accuracy:.2f}%**, '
                      f'условие: **{top_names}**. Разброс и парные разницы приведены ниже.', '']
        evaluated = f'{means[ranked[0]]["n_eval"]:,}'.replace(',', '\u202f')
        lines += [
            f'## {title} (n = {evaluated})', '',
            '| Метод | Accuracy ± SD, % | Macro-F1, % |', '|---|---:|---:|',
        ]
        for method in ranked:
            score = means[method]
            lines.append(f'| {name(method)} | {100 * score["mean_accuracy"]:.2f} ± '
                         f'{100 * score["sd_accuracy"]:.2f} | {100 * score["mean_macro_f1"]:.2f} |')
        lines += ['', '| Сравнение | Δ, п.п. | 95% интервал, п.п. | Победы / ничьи / проигрыши |', '|---|---:|---:|---:|']
        for row in pair_rows:
            lo, hi = row['seed_t_interval_95']
            lines.append(f'| {name(row["method"])} − {name(row["control"])} | {100 * row["mean_delta_accuracy"]:+.2f} | '
                         f'[{100 * lo:+.2f}; {100 * hi:+.2f}] | {row["wins"]} / {row["ties"]} / {row["losses"]} |')
        lines.append('')
    lines += [
        '## Что ограничивает выводы', '',
        f'- Для SST проверили объединение всех обучающих и внутренних валидационных строк. '
        f'Обнаружено {len(overlap["exact_ids"])} совпадений по нормализованному тексту и '
        f'{len(overlap["shared_8gram_ids"])} строк с общей последовательностью из восьми слов. '
        f'Единый дополнительный срез исключает {len(overlap["removed_ids"])} строк. '
        'В основном результате сохранён весь тест.',
        '- Интервал вычислен по парным разницам между seed на фиксированных текстах. '
        'При малом числе seed он приблизителен и не учитывает выбор тестовых примеров, общее происхождение данных и множественные сравнения.',
        '- Открытый SST и GLUE validation уже использовались в проекте.',
        f'- Найдено {len(environments)} сочетаний устройства, версий обучения и ревизии модели. '
        f'Для внешней оценки использованы: {", ".join(eval_devices)}.', '',
        'Результаты по всем запускам: [per_seed.csv](per_seed.csv).', '',
        '![Парные разницы accuracy относительно контроля](comparison.png)', '',
    ]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, max(2.4, len(plan['methods']) * .6)))
    candidates = [row for row in summary['datasets']['sst']['comparisons'] if row['control'] == plan['baseline']]
    for i, row in enumerate(candidates):
        vertical = np.linspace(i - .10, i + .10, len(plan['seeds']))
        axis.scatter([100 * v for v in row['delta_by_seed'].values()], vertical,
                     color='#527295', alpha=.72, label='Отдельные seed' if i == 0 else None)
        axis.scatter(100 * row['mean_delta_accuracy'], i, color='#ad3737', marker='D',
                     label='Средняя разница' if i == 0 else None)
    axis.set_yticks(range(len(candidates)), [name(row['method']) for row in candidates])
    axis.set_title('Открытый SST test')
    axis.set_xlabel('Разница accuracy с контролем, п.п.')
    axis.axvline(0, color='#777777', lw=1)
    axis.grid(axis='x', alpha=.23)
    axis.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=160)
    plt.close(fig)
    write_json(output / 'summary.json', summary)
    temporary = output / 'REPORT.md.tmp'
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(output / 'REPORT.md')
    print(f'Verified {len(runs)} complete paired runs and wrote {output / "REPORT.md"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--sst-test', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true', help='Require saved predictions and recompute the report.')
    parser.add_argument('--device', choices=('cuda', 'mps', 'cpu'))
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = repo / 'results/root_selection'
    plan_path = output / 'plan.json'
    plan, comparisons = load_plan(plan_path)
    shared = load_shared_evaluation(repo)
    plan_hash = shared.previous.file_hash(plan_path)
    data, snapshot = shared.old.read_data()
    ids, texts, labels, sst_manifest = load_sst(repo, args.sst_test, shared)
    runs = load_runs(repo, output, plan, snapshot, len(data['pool']), shared)
    used = set()
    for run in runs:
        used.update(run['train_indices'])
        used.update(run['validation_indices'])
    pool_texts = data['pool']['sentence']
    clean, overlap = common_mask(texts, (pool_texts[i] for i in sorted(used)), shared)
    if not np.any(clean):
        raise ValueError('Overlap check excluded every SST row.')
    tokenizer = AutoTokenizer.from_pretrained(str(repo / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
    arrays = shared.study_prepare.pack(tokenizer, texts, labels, ids, clean, [False] * len(labels), 64)
    sst_input_hash = shared.study_prepare.digest_arrays(arrays)
    for run in runs:
        glue_scores = read_glue(run, data['test'], shared)
        scores, device = run_evaluation(
            run, shared, arrays, sst_manifest, sst_input_hash, output, tokenizer.pad_token_id, plan_hash, args,
        )
        run['scores'] = {'glue': glue_scores, **scores}
        run['eval_device'] = device
    report(output, plan, comparisons, runs, overlap, plan_hash)


if __name__ == '__main__':
    main()
