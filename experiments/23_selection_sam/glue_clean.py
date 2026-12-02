"""Independent audit and shared-clean GLUE analysis for the selection × SAM study.

Reads frozen selections, training receipts and prediction files. Does not run models.
Writes only the explicitly specified JSON output.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

import numpy as np
from scipy.stats import t

SEEDS = (1709, 1811, 1901, 2003, 2111)
METHODS = ('adamw', 'late_sam')
SELECTIONS = ('root', 'random')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def scores(y, pred):
    f1 = []
    for c in (0, 1):
        a, b = y == c, pred == c
        total = int(a.sum() + b.sum())
        f1.append(2 * int((a & b).sum()) / total if total else 0)
    return {'n': len(y), 'correct': int((pred == y).sum()),
            'accuracy': float(np.mean(y == pred)), 'macro_f1': mean(f1)}


def paired(values):
    value = mean(values)
    radius = float(t.ppf(.975, 4) * stdev(values) / sqrt(5))
    return {'by_seed': list(values), 'mean': value, 'ci95_low': value - radius,
            'ci95_high': value + radius}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--sst-test', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = repo / 'results/selection_sam'
    manifest_path = out / 'evaluation/manifest.json'
    manifest = read(manifest_path)
    legacy = load('legacy_eval', repo / 'experiments/16_root_selection/evaluate.py')
    shared = legacy.load_shared_evaluation(repo)
    data, snapshot = shared.old.read_data()
    pool = data['pool']
    union = set()
    selection_hashes = {}
    selections = {}
    for selection in SELECTIONS:
        directory = repo / ('results/late_sam' if selection == 'root' else 'results/selection_sam')
        provenance = read(directory / 'selection_provenance.json')
        for seed in SEEDS:
            record = read(directory / 'selections' / f'lexical__s{seed}.json')
            digest = record.pop('sha256')
            indices = record['indices']
            assert digest == shared.old.digest(record) == provenance['selections'][str(seed)]
            assert digest == manifest['selection_sha256'][f'{selection}__s{seed}']
            assert record['pool_sha256'] == snapshot['splits']['pool']['sha256']
            assert len(indices) == len(set(indices)) == 6534
            union.update(indices)
            selection_hashes[f'{selection}__s{seed}'] = digest
            selections[selection, seed] = indices
    assert len(union) == manifest['training_reference_rows']
    glue = data['test']
    mask, overlap = legacy.common_mask(glue['sentence'], (pool[int(i)]['sentence'] for i in sorted(union)), shared)
    ids, texts, labels, sstmanifest = legacy.load_sst(repo, args.sst_test, shared)
    sst_mask, sst_overlap = legacy.common_mask(texts, (pool[int(i)]['sentence'] for i in sorted(union)), shared)
    assert sst_overlap == manifest['sst_overlap']
    assert sha(args.sst_test) == manifest['sst_source_sha256'] == sstmanifest['test_sha256']
    assert snapshot['splits']['test']['sha256'] == manifest['glue_data_sha256']
    clean_rows = np.flatnonzero(mask).tolist()
    saved_rows = []
    full_accuracy = {}
    checksums = {}
    receipt_checks = {}
    for selection in SELECTIONS:
        directory = repo / ('results/late_sam' if selection == 'root' else 'results/selection_sam')
        checkpoints = repo / ('outputs/late_sam/checkpoints' if selection == 'root' else 'outputs/selection_sam/checkpoints')
        for seed in SEEDS:
            history = []
            prefix = []
            for method in METHODS:
                base = f'{method}__s{seed}'
                identifier = f'{selection}_{base}'
                receipt_path = directory / 'runs' / f'{base}.json'
                record = read(receipt_path)
                identity = record['identity']
                order_path = directory / 'orders' / f's{seed}.json'
                order = read(order_path)
                experiment = repo / ('experiments/19_late_sam' if selection == 'root' else 'experiments/23_selection_sam')
                assert identity['method'] == method and identity['seed'] == seed
                assert identity['plan_sha256'] == sha(experiment / 'plan.json')
                assert identity['trainer_sha256'] == sha(experiment / 'train.py')
                assert identity['base_config_sha256'] == sha(repo / 'experiments/01_cpu_selection/config.json')
                assert identity['selection_sha256'] == selection_hashes[f'{selection}__s{seed}']
                assert identity['order_sha256'] == sha(order_path)
                assert order['seed'] == seed and sorted(order['indices']) == sorted(selections[selection, seed])
                assert [h['epoch'] for h in record['log_history']] == [1, 2, 3]
                assert all(h['steps'] == 205 for h in record['log_history'])
                assert record['log_history'][-1]['rho'] == (.05 if method == 'late_sam' else 0)
                history.append(record['log_history'][:2]); prefix.append(identity['prefix_sha256'])
                weights_path = checkpoints / base / 'checkpoint-615/model.safetensors'
                actual_weights = sha(weights_path)
                assert actual_weights == record['weight_sha256']['615']
                meta_path = out / 'evaluation' / f'{identifier}.json'
                npz_path = out / 'evaluation' / f'{identifier}.npz'
                meta = read(meta_path)
                assert meta['training_record_sha256'] == sha(receipt_path)
                assert meta['weight_sha256'] == actual_weights
                assert meta['selection_sha256'] == identity['selection_sha256']
                assert meta['data_manifest_sha256'] == sha(manifest_path)
                assert meta['predictions_sha256'] == sha(npz_path)
                with np.load(npz_path, allow_pickle=False) as p:
                    assert np.array_equal(p['glue_row_ids'], np.asarray(glue['orig_idx']))
                    assert np.array_equal(p['glue_labels'], np.asarray(glue['label']))
                    assert np.array_equal(p['sst_row_ids'], np.asarray(ids))
                    assert np.array_equal(p['sst_labels'], np.asarray(labels))
                    assert np.array_equal(p['sst_clean'], sst_mask)
                    for split in ('glue', 'sst'):
                        logits = p[f'{split}_logits']
                        assert logits.shape == (len(p[f'{split}_labels']), 2) and np.isfinite(logits).all()
                        assert np.array_equal(logits.argmax(axis=1), p[f'{split}_prediction'])
                        logits64 = logits.astype(np.float64)
                        exps = np.exp(logits64 - logits64.max(axis=1, keepdims=True))
                        prob = exps[:, 1] / exps.sum(axis=1)
                        assert np.allclose(prob, p[f'{split}_p_positive'], atol=1e-7, rtol=0)
                        raw = scores(p[f'{split}_labels'], p[f'{split}_prediction'])
                        for k, v in raw.items():
                            assert np.isclose(v, meta['scores'][split][k], atol=1e-12, rtol=0)
                    raw_clean = scores(p['sst_labels'][sst_mask], p['sst_prediction'][sst_mask])
                    for k, v in raw_clean.items():
                        assert np.isclose(v, meta['scores']['sst_clean'][k], atol=1e-12, rtol=0)
                    y, pred = p['glue_labels'], p['glue_prediction']
                    scored = scores(y[mask], pred[mask])
                    saved_rows.append({'selection': selection, 'optimizer': method, 'seed': seed, **scored})
                    full_accuracy[selection, method, seed] = scores(y, pred)['accuracy']
                    if selection == 'root':
                        old_path = repo / 'results/late_sam/evaluation' / f'{base}.npz'
                        assert sha(old_path) == meta['source_predictions_sha256']
                        with np.load(old_path, allow_pickle=False) as old:
                            for split in ('glue', 'sst'):
                                assert np.array_equal(old[f'{split}_logits'], p[f'{split}_logits'])
                checksums[identifier] = {'prediction_sha256': sha(npz_path), 'weights_sha256': actual_weights,
                                         'receipt_sha256': sha(receipt_path)}
            assert history[0] == history[1] and prefix[0] == prefix[1]
            receipt_checks[f'{selection}__s{seed}'] = {'shared_prefix_sha256': prefix[0],
                                                       'identical_first_two_epoch_histories': True,
                                                       'identical_epoch3_order_sha256': sha(order_path)}
    full_interaction = [(full_accuracy['random', 'late_sam', seed] - full_accuracy['random', 'adamw', seed])
                        - (full_accuracy['root', 'late_sam', seed] - full_accuracy['root', 'adamw', seed]) for seed in SEEDS]
    saved_summary = read(out / 'summary.json')
    reported = next(x for x in saved_summary['effects'] if x['split'] == 'glue' and x['metric'] == 'accuracy'
                    and x['effect'] == 'interaction_random_minus_root')
    assert np.allclose(full_interaction, reported['per_seed'], atol=1e-12, rtol=0)
    by_key = {(r['selection'], r['optimizer'], r['seed']): r for r in saved_rows}
    effects = {}
    for metric in ('accuracy', 'macro_f1'):
        root = [by_key['root', 'late_sam', s][metric] - by_key['root', 'adamw', s][metric] for s in SEEDS]
        random = [by_key['random', 'late_sam', s][metric] - by_key['random', 'adamw', s][metric] for s in SEEDS]
        effects[metric] = {'root_sam_minus_adamw': paired(root), 'random_sam_minus_adamw': paired(random),
                           'interaction_random_minus_root': paired([r - b for r, b in zip(random, root)])}
    result = {'description': 'Shared clean GLUE mask excludes normalized exact matches and shared 8-grams across all ten training selections.',
              'seeds': SEEDS, 'glue_data_sha256': manifest['glue_data_sha256'],
              'evaluation_manifest_sha256': sha(manifest_path), 'selection_sha256': selection_hashes,
              'training_union_size': len(union), 'clean_n': len(clean_rows), 'overlap_positions': overlap,
              'excluded_glue_row_ids': [int(glue[int(i)]['orig_idx']) for i in overlap['removed_ids']],
              'clean_glue_row_ids': [int(glue[int(i)]['orig_idx']) for i in clean_rows],
              'full_glue_accuracy_interaction_audit': paired(full_interaction),
              'per_seed': saved_rows, 'effects': effects,
              'training_receipt_checks': receipt_checks, 'prediction_and_weight_checksums': checksums,
              'sst_mask_verified_removed_ids': sst_overlap['removed_ids']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"Audited 20 NPZ, 20 weights and 10 training pairs. GLUE clean: {len(clean_rows)}/{len(mask)}; removed {overlap['removed_ids']}")
    print('GLUE full interaction:', result['full_glue_accuracy_interaction_audit'])
    print('GLUE clean interaction:', effects['accuracy']['interaction_random_minus_root'])


if __name__ == '__main__':
    main()
