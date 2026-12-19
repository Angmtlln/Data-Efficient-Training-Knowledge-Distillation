"""Freeze overlap masks and evaluate completed dose models on prior public samples."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/contrast_dose'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old
import evaluate as previous
from audit_external import words, grams


def sources(args):
    return previous.load_sources(args.imdb_source, args.sst_test)


def audit(args):
    datasets = sources(args)
    data, _ = old.read_data()
    ids, selections = set(), []
    for seed in old.SEEDS:
        for dose in (0, 62, 111):
            item = json.loads((OUT / 'selections' / f'{dose}__s{seed}.json').read_text())
            sha = item.pop('sha256')
            if old.digest(item) != sha:
                raise ValueError('Selection hash mismatch')
            selections.append(sha)
            ids.update(item['indices'])
    train_texts = [data['pool'][i]['sentence'] for i in ids]
    train_norm = {' '.join(words(t)) for t in train_texts}
    train_grams = set()
    for text in train_texts:
        train_grams.update(grams(text))
    masks = {}
    for name, source in datasets.items():
        excluded = [i for i, text in enumerate(source['texts'])
                    if ' '.join(words(text)) in train_norm or bool(grams(text) & train_grams)]
        masks[name] = {'data_sha256': source['data_sha256'], 'excluded_indices': excluded,
                       'clean_indices': [i for i in range(len(source['ids'])) if i not in excluded]}
    output = {'selection_sha256': selections, 'union_train_rows': len(ids), 'masks': masks,
              'note': 'Exact and shared 8-gram filter, not a guarantee against all overlap or pretraining exposure.'}
    (OUT / 'external_overlap.json').write_text(json.dumps(output, indent=2) + '\n')
    print({name: {'total': len(datasets[name]['ids']), 'excluded': len(v['excluded_indices'])} for name, v in masks.items()})


def evaluate(args):
    datasets = sources(args)
    masks = json.loads((OUT / 'external_overlap.json').read_text())
    current_hashes = [json.loads((OUT / 'selections' / f'{n}__s{s}.json').read_text())['sha256'] for s in old.SEEDS for n in (0, 62, 111)]
    if current_hashes != masks['selection_sha256']:
        raise ValueError('Masks do not match selections')
    for name, data in datasets.items():
        if data['data_sha256'] != masks['masks'][name]['data_sha256']:
            raise ValueError('Source hash mismatch')
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if device is None:
        raise ValueError('GPU required')
    tokenizer = AutoTokenizer.from_pretrained(str(REPO / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
    for seed in old.SEEDS:
        for dose in (0, 62, 111):
            runid = f'dose_{dose}__ss{seed}__ts{seed}'
            metric_file = OUT / 'runs' / runid / 'metrics.json'
            if args.available and not metric_file.exists():
                continue
            result = json.loads(metric_file.read_text())
            expected = json.loads((OUT / 'selections' / f'{dose}__s{seed}.json').read_text())['sha256']
            if result['selection_sha256'] != expected or result['pilot'] or result['split'] != 'test':
                raise ValueError('Invalid completed training run')
            checkpoint = REPO / 'outputs/contrast_dose/checkpoints' / runid / Path(result['best_checkpoint']).name
            model_hash = previous.file_hash(checkpoint / 'model.safetensors')
            model = None
            for name, data in datasets.items():
                directory = OUT / f'{name}_runs' / runid
                directory.mkdir(parents=True, exist_ok=True)
                output = directory / 'metrics.json'
                if output.exists():
                    saved = json.loads(output.read_text())
                    if saved['checkpoint_sha256'] != model_hash or saved['data_sha256'] != data['data_sha256']:
                        raise ValueError('Existing result mismatch')
                    continue
                start = time.time()
                if model is None:
                    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint), attn_implementation='sdpa').to(device).eval()
                probs = previous.infer(model, tokenizer, data, device)
                pred = probs.argmax(axis=1)
                labels = np.asarray(data['labels'])
                clean = np.asarray(masks['masks'][name]['clean_indices'], dtype=int)
                with (directory / 'predictions.csv').open('w', newline='') as f:
                    writer = csv.writer(f, lineterminator='\n')
                    writer.writerow(['source_idx', 'label', 'prediction', 'p_positive'])
                    writer.writerows(zip(data['ids'], labels.tolist(), pred.tolist(), probs[:, 1].tolist()))
                metrics = {'runid': runid, 'selection_sha256': expected, 'checkpoint_sha256': model_hash,
                           'data_sha256': data['data_sha256'], 'n': len(pred), 'clean_n': len(clean),
                           'accuracy': float(accuracy_score(labels, pred)), 'macro_f1': float(f1_score(labels, pred, average='macro')),
                           'clean_accuracy': float(accuracy_score(labels[clean], pred[clean])),
                           'clean_macro_f1': float(f1_score(labels[clean], pred[clean], average='macro')),
                           'seconds': time.time() - start}
                output.write_text(json.dumps(metrics, indent=2) + '\n')
                print('Evaluated', name, runid, flush=True)
            if model is not None:
                del model
                gc.collect()
                if device == 'mps':
                    torch.mps.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['audit', 'evaluate'])
    p.add_argument('--sst-test', type=Path, required=True)
    p.add_argument('--imdb-source', type=Path, required=True)
    p.add_argument('--available', action='store_true', help='Evaluate completed runs only; useful while training continues')
    args = p.parse_args()
    (audit if args.action == 'audit' else evaluate)(args)

if __name__ == '__main__':
    main()
