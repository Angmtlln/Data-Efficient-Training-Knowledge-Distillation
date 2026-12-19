"""Verify all frozen training jobs, then evaluate the 15 planned model variants."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MAX_LENGTH = 64
BATCH_SIZE = 32
VARIANTS = (
    ('roots', 'roots', False),
    ('mixed_independent', 'mixed_independent', False),
    ('roots_average', 'roots', True),
    ('mixed_average', 'mixed_independent', True),
    ('mixed_modernbert', 'mixed_modernbert', False),
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def verify_training(repo, plan, plan_path, output, snapshot, shared):
    """Check every completed job and every retained weight before reading test labels."""
    sha = shared.previous.file_hash
    base = repo / 'experiments/01_cpu_selection'
    config_path = base / 'config.json'
    config = read_json(config_path)
    aggregate = read_json(output / 'provenance.json')
    if aggregate['snapshot'] != snapshot or aggregate['training_config'] != config:
        raise ValueError('Dataset snapshot or base recipe differs from the archived runs.')
    archived = {(x['method'], x['seed']): x for x in aggregate['runs']}
    expected_selections = {(recipe['selection'], seed)
                           for recipe in plan['runs'].values() for seed in plan['seeds']}
    if len(archived) != len(aggregate['runs']) or set(archived) != expected_selections:
        raise ValueError('Frozen archival provenance is missing or duplicated.')
    if (len(plan['seeds']) != 3 or len(set(plan['seeds'])) != 3 or plan['budget'] != 6534
            or set(plan['runs']) != {source for _, source, _ in VARIANTS}):
        raise ValueError('Unexpected frozen comparison.')
    pending = [f'{method}__s{seed}' for seed in plan['seeds'] for method in plan['runs']
               if not (output / 'runs' / f'{method}__s{seed}.json').is_file()]
    if pending:
        raise SystemExit('Training completion records are pending: ' + ', '.join(pending))
    planned_steps = {'roots': [410, 615], 'mixed_independent': [410, 615], 'mixed_modernbert': [206]}
    frozen_identity = {
        'plan_sha256': sha(plan_path),
        'base_config_sha256': sha(config_path),
        'trainer_sha256': sha(plan_path.with_name('train.py')),
        'model_revision': config['model_revision'],
    }
    runs = {}
    training_indices = set()
    environments = set()
    for seed in plan['seeds']:
        for method, recipe in plan['runs'].items():
            if recipe['steps'] != planned_steps[method]:
                raise ValueError(f'Checkpoint steps differ from the frozen comparison: {method}')
            runid = f'{method}__s{seed}'
            selection_path = output / 'selections' / f"{recipe['selection']}__s{seed}.json"
            source = archived[(recipe['selection'], seed)]
            selection = read_json(selection_path)
            selection_hash = selection.pop('sha256')
            index = selection['indices']
            pool_size = snapshot['splits']['pool']['n']
            if (sha(selection_path) != source['selection_file_sha256']
                    or selection_hash != source['selection_sha256']
                    or shared.old.digest(selection) != selection_hash
                    or selection['pool_sha256'] != snapshot['splits']['pool']['sha256']
                    or selection['name'] != recipe['selection'] or selection['selection_seed'] != seed
                    or len(index) != plan['budget'] or len(set(index)) != len(index)
                    or any(type(i) is not int or not 0 <= i < pool_size for i in index)):
                raise ValueError(f'Training selection mismatch: {runid}')
            training_indices.update(index)
            record_path = output / 'runs' / f'{runid}.json'
            record = read_json(record_path)
            checkpoints = repo / 'outputs/checkpoint_average/checkpoints' / runid
            identity = record['identity']
            expected = {
                **frozen_identity, 'method': method, 'seed': seed,
                'selection_sha256': selection_hash, 'recipe': recipe,
            }
            if (identity != read_json(checkpoints / 'identity.json')
                    or any(identity.get(key) != value for key, value in expected.items())):
                raise ValueError(f'Run provenance mismatch: {runid}')
            environments.add(tuple(identity[key] for key in ('torch', 'transformers', 'platform')))
            weight_hashes = record['weight_sha256']
            if set(weight_hashes) != {str(step) for step in recipe['steps']}:
                raise ValueError(f'Checkpoint list disagrees with plan: {runid}')
            for step in recipe['steps']:
                checkpoint = checkpoints / f'checkpoint-{step}'
                state = read_json(checkpoint / 'trainer_state.json')
                if (state['global_step'] != step or state['max_steps'] != recipe['steps'][-1]
                        or sha(checkpoint / 'model.safetensors') != weight_hashes[str(step)]):
                    raise ValueError(f'Checkpoint weights or training state mismatch: {runid}/{step}')
            runs[(method, seed)] = {
                'identity': expected, 'record_sha256': sha(record_path),
                'checkpoints': checkpoints, 'weight_hashes': weight_hashes,
            }
    if len(runs) != 9 or len(environments) != 1:
        raise ValueError('Expected nine completed runs in one training environment.')
    return runs, sorted(training_indices), frozen_identity['plan_sha256']


def prepare_inputs(repo, data, snapshot, training_indices, source_path, legacy, shared):
    prep = shared.study_prepare
    tokenizer = AutoTokenizer.from_pretrained(
        str(repo / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True,
    )
    if tokenizer.padding_side != 'right' or tokenizer.pad_token_id is None:
        raise ValueError('Expected right padding with the frozen ModernBERT tokenizer.')
    ids, texts, labels, sst_manifest = legacy.load_sst(repo, source_path, shared)
    pool_texts = data['pool']['sentence']
    clean, overlap = legacy.common_mask(texts, (pool_texts[i] for i in training_indices), shared)
    if not np.any(clean):
        raise ValueError('SST overlap check removed every row.')
    glue = data['test']
    inputs = {
        'glue': prep.pack(tokenizer, glue['sentence'], glue['label'], glue['orig_idx'],
                          [True] * len(glue), [False] * len(glue), MAX_LENGTH),
        'sst': prep.pack(tokenizer, texts, labels, ids, clean, [False] * len(ids), MAX_LENGTH),
    }
    manifest = {
        'glue_data_sha256': snapshot['splits']['test']['sha256'],
        'sst_data_sha256': sst_manifest['data_sha256'],
        'sst_source_sha256': sst_manifest['test_sha256'],
        'input_sha256': {name: prep.digest_arrays(rows) for name, rows in inputs.items()},
        'n_eval': {name: len(rows['labels']) for name, rows in inputs.items()},
        'truncated': {name: int(rows['truncated'].sum()) for name, rows in inputs.items()},
        'sst_overlap': overlap, 'training_reference_rows': len(training_indices),
        'max_length': MAX_LENGTH, 'batch_size': BATCH_SIZE, 'decision': 'binary_logit_argmax',
        'pad_token_id': tokenizer.pad_token_id,
    }
    return inputs, manifest


@torch.inference_mode()
def infer_logits(model, inputs, pad, device):
    """Use original test order, right padding, and argmax of logits for the class."""
    offsets = inputs['offsets']
    flat = inputs['input_ids']
    logits = []
    for start in range(0, len(offsets) - 1, BATCH_SIZE):
        ends = offsets[start + 1:start + BATCH_SIZE + 1]
        begins = offsets[start:start + len(ends)]
        widths = ends - begins
        token_ids = torch.full((len(ends), int(widths.max())), pad, dtype=torch.long)
        attention_mask = torch.zeros_like(token_ids)
        for row, (begin, end, width) in enumerate(zip(begins, ends, widths)):
            token_ids[row, :width] = torch.from_numpy(flat[begin:end])
            attention_mask[row, :width] = 1
        batch = model(input_ids=token_ids.to(device), attention_mask=attention_mask.to(device))
        logits.append(batch.logits.detach().cpu().float().numpy())
    return np.concatenate(logits)


def select_model(method, seed, use_average, run, repo, averaging, verify_only):
    steps = run['identity']['recipe']['steps']
    if not use_average:
        chosen = steps[-1]
        model_path = run['checkpoints'] / f'checkpoint-{chosen}'
        return model_path, run['weight_hashes'][str(chosen)], {
            'checkpoint_steps': [chosen], 'checkpoint_coefficients': [1.0],
        }
    model_path = repo / 'outputs/checkpoint_average/averages' / f'{method}__s{seed}'
    if verify_only and not model_path.is_dir():
        raise ValueError(f'Missing averaged model: {method}/{seed}')
    metadata = averaging.average_checkpoints(run['checkpoints'], model_path, steps)
    if {str(item['step']): item['weights_sha256'] for item in metadata['sources']} != run['weight_hashes']:
        raise ValueError(f'Averaging used weights different from the completed run: {method}/{seed}')
    return model_path, metadata['output_weights_sha256'], {
        'checkpoint_steps': steps, 'checkpoint_coefficients': metadata['coefficients'],
        'averaging_manifest_sha256': averaging.file_hash(model_path / 'averaging.json'),
    }


def predictions(inputs, logits):
    n = len(inputs['labels'])
    if logits.shape != (n, 2) or not np.isfinite(logits).all():
        raise ValueError('Invalid binary classification logits.')
    return {
        **{key: inputs[key] for key in ('row_ids', 'labels', 'clean', 'truncated')},
        'logits': logits,
        'prediction': logits.argmax(axis=1).astype(np.uint8),
        'p_positive': torch.from_numpy(logits).softmax(dim=1)[:, 1].numpy(),
    }


def score(pred, shared):
    result = {}
    for name in ('glue', 'sst'):
        rows = pred[name]
        result[name] = shared.binary_score(rows['labels'], rows['prediction'], np.ones(len(rows['labels']), bool))
    rows = pred['sst']
    result['sst_clean'] = shared.binary_score(rows['labels'], rows['prediction'], rows['clean'])
    return result


def evaluate_model(method, seed, source, use_average, run, inputs, manifest, repo, output, args, shared, averaging):
    out = output / 'evaluation'
    runid = f'{method}__s{seed}'
    meta_path, pred_path = out / f'{runid}.json', out / f'{runid}.npz'
    model, model_sha, origin = select_model(method, seed, use_average, run, repo, averaging, args.verify_only)
    sha = shared.previous.file_hash
    expected = {
        'method': method, 'seed': seed, 'training_method': source,
        'plan_sha256': run['identity']['plan_sha256'], 'selection_sha256': run['identity']['selection_sha256'],
        'training_record_sha256': run['record_sha256'], 'training_weight_sha256': run['weight_hashes'],
        'weight_sha256': model_sha, 'model_config_sha256': sha(model / 'config.json'),
        'data_manifest_sha256': sha(out / 'manifest.json'), **origin,
    }
    if not meta_path.is_file():
        if args.verify_only:
            raise ValueError(f'Missing evaluation predictions: {runid}')
        device = args.device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else None)
        if device is None:
            raise ValueError('Choose an available evaluation device; --device cpu is supported.')
        network, loading = AutoModelForSequenceClassification.from_pretrained(
            str(model), attn_implementation='sdpa', local_files_only=True, output_loading_info=True,
        )
        if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError(f'Checkpoint did not load exactly: {runid}: {loading}')
        network = network.to(device).eval()
        rows = {name: predictions(arrays, infer_logits(network, arrays, manifest['pad_token_id'], device))
                for name, arrays in inputs.items()}
        temp = pred_path.with_suffix('.npz.tmp')
        with temp.open('wb') as file:
            np.savez_compressed(file, **{f'{name}_{key}': value for name, data in rows.items() for key, value in data.items()})
        temp.replace(pred_path)
        write_json(meta_path, {
            **expected, 'predictions_sha256': sha(pred_path), 'device': device,
            'scores': score(rows, shared),
        })
        del network
        if device == 'mps':
            torch.mps.empty_cache()
        elif device == 'cuda':
            torch.cuda.empty_cache()
    found = read_json(meta_path)
    if (any(found.get(key) != value for key, value in expected.items())
            or found['predictions_sha256'] != sha(pred_path)):
        raise ValueError(f'Saved evaluation provenance mismatch: {runid}')
    with np.load(pred_path, allow_pickle=False) as saved:
        rows = {name: predictions(arrays, saved[f'{name}_logits']) for name, arrays in inputs.items()}
        for name, data in rows.items():
            for key, value in data.items():
                actual = saved[f'{name}_{key}']
                matches = (actual.shape == value.shape and np.allclose(actual, value, rtol=0, atol=1e-7)
                           if key == 'p_positive' else np.array_equal(actual, value))
                if not matches:
                    raise ValueError(f'Saved prediction field differs: {runid}/{name}/{key}')
    if found['scores'] != score(rows, shared):
        raise ValueError(f'Saved metrics do not match predictions: {runid}')
    print(f'Verified {runid}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--sst-test', type=Path, help='Pinned plaintext open SST test source.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true', help='Verify every training run before loading evaluation rows.')
    mode.add_argument('--verify-only', action='store_true', help='Verify existing predictions without running inference.')
    parser.add_argument('--device', choices=('mps', 'cuda', 'cpu'))
    args = parser.parse_args()
    if args.sst_test is None and not args.check_only:
        parser.error('--sst-test is required outside --check-only')
    torch.set_num_threads(1)
    repo = args.repo.resolve()
    experiment = repo / 'experiments/17_checkpoint_average'
    output = repo / 'results/checkpoint_average'
    legacy = load_module('root_selection_evaluate', repo / 'experiments/16_root_selection/evaluate.py')
    shared = legacy.load_shared_evaluation(repo)
    plan_path = experiment / 'plan.json'
    plan = read_json(plan_path)
    base_snapshot = read_json(repo / 'experiments/01_cpu_selection/data/snapshot.json')
    runs, training_indices, plan_hash = verify_training(repo, plan, plan_path, output, base_snapshot, shared)
    print('Verified all nine training runs and retained checkpoint weights.', flush=True)
    if args.check_only:
        return
    data, snapshot = shared.old.read_data()
    if snapshot != base_snapshot:
        raise ValueError('Dataset snapshot changed during verification.')
    inputs, manifest = prepare_inputs(repo, data, snapshot, training_indices, args.sst_test, legacy, shared)
    manifest['plan_sha256'] = plan_hash
    target = output / 'evaluation'
    path = target / 'manifest.json'
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError('Evaluation inputs differ from the saved manifest.')
    elif args.verify_only:
        raise ValueError('Missing evaluation manifest.')
    else:
        target.mkdir(parents=True, exist_ok=True)
        write_json(path, manifest)
    averaging = load_module('checkpoint_average', experiment / 'average.py')
    for seed in plan['seeds']:
        for method, source, use_average in VARIANTS:
            evaluate_model(method, seed, source, use_average, runs[(source, seed)], inputs,
                           manifest, repo, output, args, shared, averaging)


if __name__ == '__main__':
    main()
