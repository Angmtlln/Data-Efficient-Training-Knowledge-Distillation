"""Evaluate the pre-existing 15 models on the frozen parent/child groups."""
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/pair_diagnostic'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old
import evaluate as previous


def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    sources = {}
    for split in ('dev', 'test'):
        path = OUT / f'{split}.json'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['splits'][split]['data_sha256']:
            raise ValueError('Frozen dataset changed')
        rows = json.loads(path.read_text())
        texts = [row[kind] for row in rows for kind in ('root', 'opposite', 'same')]
        labels = np.array([[row[f'{kind}_label'] for kind in ('root', 'opposite', 'same')] for row in rows])
        if not np.all(labels[:, 0] != labels[:, 1]) or not np.all(labels[:, 0] == labels[:, 2]):
            raise ValueError('Pair polarity mismatch')
        sources[split] = (rows, texts, labels)
    jobs = previous.jobs()
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if device is None:
        raise ValueError('GPU required')
    tokenizer = AutoTokenizer.from_pretrained(str(REPO / 'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
    for runid, info, checkpoint in jobs:
        checkpoint_hash = previous.file_hash(checkpoint / 'model.safetensors')
        old_metrics = json.loads((old.ROOT / 'original_sst_runs' / runid / 'metrics.json').read_text())
        if checkpoint_hash != old_metrics['checkpoint_sha256']:
            raise ValueError('Model differs from previous evaluation')
        paths = [OUT / 'runs' / split / runid / 'metrics.json' for split in sources]
        if all(p.exists() for p in paths):
            for p in paths:
                saved = json.loads(p.read_text())
                if saved['checkpoint_sha256'] != checkpoint_hash:
                    raise ValueError('Existing evaluation used a different model')
            continue
        model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint), attn_implementation='sdpa').to(device).eval()
        for split, (rows, texts, labels) in sources.items():
            start = time.time()
            probs = previous.infer(model, tokenizer, {'ids': list(range(len(texts))), 'texts': texts}, device)[:, 1].reshape(-1, 3)
            preds = (probs >= .5).astype(int)
            correct = preds == labels
            outdir = OUT / 'runs' / split / runid
            outdir.mkdir(parents=True, exist_ok=True)
            with (outdir / 'predictions.csv').open('w', newline='') as f:
                writer = csv.writer(f, lineterminator='\n')
                writer.writerow(['tree_id', 'root_label', 'root_pred', 'root_p', 'opposite_label', 'opposite_pred', 'opposite_p', 'same_label', 'same_pred', 'same_p'])
                for row, y, p, prob in zip(rows, labels, preds, probs):
                    writer.writerow([row['tree_id'], y[0], p[0], prob[0], y[1], p[1], prob[1], y[2], p[2], prob[2]])
            metrics = {'runid': runid, 'selection_sha256': info['selection_sha256'], 'checkpoint_sha256': checkpoint_hash,
                       'data_sha256': manifest['splits'][split]['data_sha256'], 'n': len(rows),
                       'root_accuracy': float(correct[:, 0].mean()), 'opposite_accuracy': float(correct[:, 1].mean()),
                       'same_accuracy': float(correct[:, 2].mean()),
                       'opposite_pair_both_correct': float((correct[:, 0] & correct[:, 1]).mean()),
                       'same_pair_both_correct': float((correct[:, 0] & correct[:, 2]).mean()),
                       'seconds': time.time() - start}
            (outdir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
            print('Evaluated', split, runid, flush=True)
        del model
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()

if __name__ == '__main__':
    main()
