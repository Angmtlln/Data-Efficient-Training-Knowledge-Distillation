"""Evaluate the 15 matched models on frozen public SST test and IMDb samples."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

import prepare

PREVIOUS = prepare.REPO / 'results/literature_strict'


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        while block := file.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_sources(imdb_path, sst_path):
    manifest = json.loads((PREVIOUS / 'original_sst_manifest.json').read_text())
    if file_hash(sst_path) != manifest['test_sha256']:
        raise ValueError('SST test file hash mismatch')
    texts, labels = [], []
    for line in sst_path.read_text().splitlines():
        label, text = line.split(' ', 1)
        if label not in ('0', '1'):
            raise ValueError('Non-binary SST label')
        text = text.replace('-lrb-', '(').replace('-rrb-', ')')
        texts.append(re.sub(r'\\+/', '/', text))
        labels.append(int(label))
    ids = list(range(len(texts)))
    if prepare.digest(list(zip(ids, texts, labels))) != manifest['data_sha256']:
        raise ValueError('SST test normalized data differs')
    original = {'ids': ids, 'texts': texts, 'labels': labels, 'data_sha256': manifest['data_sha256']}

    manifest = json.loads((PREVIOUS / 'imdb_holdout_manifest.json').read_text())
    imdb = load_from_disk(str(imdb_path))
    ids = manifest['indices']
    labels = [int(imdb[i]['label']) for i in ids]
    texts = [re.sub(r'<br\s*/?>', ' ', imdb[i]['text'], flags=re.I).strip() for i in ids]
    if prepare.digest(list(zip(ids, labels, texts))) != manifest['data_sha256']:
        raise ValueError('IMDb sample differs')
    return {'original_sst': original, 'imdb': {'ids': ids, 'texts': texts, 'labels': labels,
                                                 'data_sha256': manifest['data_sha256']}}


def jobs():
    result = []
    for seed in prepare.SEEDS:
        for method in prepare.METHODS:
            runid = f'cp_{method}__ss{seed}__ts{seed}'
            run = prepare.ROOT / 'runs' / runid
            info = json.loads((run / 'metrics.json').read_text())
            selection = json.loads((prepare.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
            expected = selection.pop('sha256')
            if (prepare.digest(selection) != expected or info['selection_sha256'] != expected or
                    info['name'] != f'cp_{method}' or info['training_seed'] != seed or info['pilot'] or info['split'] != 'test'):
                raise ValueError(f'Invalid run: {runid}')
            checkpoint = prepare.REPO / 'outputs/contrast_polarity/checkpoints' / runid / Path(info['best_checkpoint']).name
            if not (checkpoint / 'model.safetensors').is_file():
                raise ValueError(f'Missing checkpoint: {runid}')
            result.append((runid, info, checkpoint))
    return result


def infer(model, tokenizer, source, device):
    encoded = tokenizer(source['texts'], truncation=True, max_length=64)
    features = [{name: values[i] for name, values in encoded.items()} for i in range(len(source['ids']))]
    loader = DataLoader(features, batch_size=32, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer))
    outputs = []
    with torch.inference_mode():
        for batch in loader:
            logits = model(**{name: value.to(device) for name, value in batch.items()}).logits
            outputs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--imdb-source', type=Path, required=True)
    parser.add_argument('--sst-test', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    datasets = load_sources(args.imdb_source, args.sst_test)
    runs = jobs()
    audit = json.loads((prepare.ROOT / 'external_overlap.json').read_text())
    audited = {(row['dataset'], row['method'], row['seed']): row['selection_sha256'] for row in audit['rows']}
    for name, source in datasets.items():
        mask = audit['masks'][name]
        if mask['data_sha256'] != source['data_sha256']:
            raise ValueError(f'External overlap audit uses different data: {name}')
        clean = np.asarray(mask['clean_indices'], dtype=int)
        if len(np.unique(clean)) != len(clean) or np.any(clean < 0) or np.any(clean >= len(source['ids'])):
            raise ValueError(f'Invalid clean indices: {name}')
        source['clean_indices'] = clean
        for seed in prepare.SEEDS:
            for method in prepare.METHODS:
                selection = json.loads((prepare.ROOT / 'selections' / f'{method}__s{seed}.json').read_text())
                if audited.get((name, method, seed)) != selection['sha256']:
                    raise ValueError(f'Overlap audit uses a different selection: {name}/{method}/{seed}')
    print(f'Validated sources and {len(runs)} completed checkpoints', flush=True)
    if args.check_only:
        return
    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else None)
    if device is None:
        raise RuntimeError('CUDA or MPS is required')
    tokenizer = AutoTokenizer.from_pretrained(str(prepare.REPO / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
    for runid, info, checkpoint in runs:
        checkpoint_hash = file_hash(checkpoint / 'model.safetensors')
        model = None
        for name, source in datasets.items():
            directory = prepare.ROOT / f'{name}_runs' / runid
            directory.mkdir(parents=True, exist_ok=True)
            metric_file = directory / 'metrics.json'
            if metric_file.exists():
                saved = json.loads(metric_file.read_text())
                if (saved['checkpoint_sha256'] != checkpoint_hash or saved['data_sha256'] != source['data_sha256'] or
                        saved['selection_sha256'] != info['selection_sha256']):
                    raise ValueError(f'Saved evaluation mismatch: {name}/{runid}')
                continue
            start = time.time()
            if model is None:
                model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint), attn_implementation='sdpa').to(device).eval()
            probabilities = infer(model, tokenizer, source, device)
            prediction = probabilities.argmax(axis=1)
            with (directory / 'predictions.csv').open('w', newline='') as file:
                writer = csv.writer(file, lineterminator='\n')
                writer.writerow(['source_idx', 'label', 'prediction', 'p_positive'])
                writer.writerows(zip(source['ids'], source['labels'], prediction.tolist(), probabilities[:, 1].tolist()))
            result = {'name': info['name'], 'selection_seed': info['selection_seed'], 'training_seed': info['training_seed'],
                      'selection_sha256': info['selection_sha256'], 'checkpoint_sha256': checkpoint_hash,
                      'data_sha256': source['data_sha256'], 'n': len(prediction), 'max_length': 64, 'device': device,
                      'accuracy': float(accuracy_score(source['labels'], prediction)),
                      'macro_f1': float(f1_score(source['labels'], prediction, average='macro')), 'seconds': time.time() - start}
            clean = source['clean_indices']
            result['clean_n'] = len(clean)
            result['clean_accuracy'] = float(accuracy_score(np.asarray(source['labels'])[clean], prediction[clean]))
            result['clean_macro_f1'] = float(f1_score(np.asarray(source['labels'])[clean], prediction[clean], average='macro'))
            metric_file.write_text(json.dumps(result, indent=2) + '\n')
            print(name, runid, 'completed', flush=True)
        if model is not None:
            del model
            if device == 'mps':
                torch.mps.empty_cache()
            elif device == 'cuda':
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
