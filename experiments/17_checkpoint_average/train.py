"""Train a frozen arm without loading labels from either evaluation split."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

from datasets import load_from_disk
import numpy as np
import torch
import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO / 'experiments/01_cpu_selection'
RESULTS = REPO / 'results/checkpoint_average'
OUTPUT = REPO / 'outputs/checkpoint_average'

sys.path.insert(0, str(BASE / 'code'))
from common import digest, dump


class PackedDataset(torch.utils.data.Dataset):
    """Shuffle rows once, then let Trainer shuffle whole batches each epoch."""

    def __init__(self, dataset, indices, seed, batch_size):
        shuffled = [[i] for i in indices]
        np.random.default_rng(seed).shuffle(shuffled)
        self.dataset = dataset
        self.indices = [row[0] for row in shuffled]
        self.batch_size = batch_size

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, index):
        start = index * self.batch_size
        return [self.dataset[i] for i in self.indices[start:start + self.batch_size]]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_hash(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def train(method, seed):
    plan_path = HERE / 'plan.json'
    plan = read_json(plan_path)
    recipe = plan['runs'][method]
    if seed not in plan['seeds']:
        raise ValueError(f'Seed outside the frozen plan: {seed}')
    selection_path = RESULTS / 'selections' / f"{recipe['selection']}__s{seed}.json"
    selection = read_json(selection_path)
    selection_hash = selection.pop('sha256')
    snapshot = read_json(BASE / 'data/snapshot.json')
    pool = snapshot['splits']['pool']
    indices = selection['indices']
    if (digest(selection) != selection_hash or selection['pool_sha256'] != pool['sha256']
            or selection['name'] != recipe['selection'] or selection['selection_seed'] != seed
            or len(indices) != plan['budget'] or len(set(indices)) != len(indices)
            or not all(type(i) is int and 0 <= i < pool['n'] for i in indices)):
        raise ValueError(f'Invalid training selection: {selection_path}')

    config_path = BASE / 'config.json'
    config = read_json(config_path)
    tokenization = read_json(BASE / 'data/tokenization.json')
    if tokenization['snapshot'] != snapshot or tokenization['model_revision'] != config['model_revision']:
        raise ValueError('Tokenized data/model version mismatch')
    run_id = f'{method}__s{seed}'
    checkpoints = OUTPUT / 'checkpoints' / run_id
    target = RESULTS / 'runs' / f'{run_id}.json'
    checkpoints.mkdir(parents=True, exist_ok=True)
    identity = {
        'method': method, 'seed': seed, 'selection_sha256': selection_hash,
        'plan_sha256': file_hash(plan_path), 'base_config_sha256': file_hash(config_path),
        'trainer_sha256': file_hash(HERE / 'train.py'), 'recipe': recipe,
        'model_revision': config['model_revision'], 'torch': torch.__version__,
        'transformers': transformers.__version__, 'platform': platform.platform(),
    }
    marker = checkpoints / 'identity.json'
    if marker.exists():
        if read_json(marker) != identity:
            raise ValueError(f'Checkpoint provenance mismatch: {run_id}')
    else:
        if get_last_checkpoint(str(checkpoints)) is not None:
            raise ValueError(f'Checkpoint has no provenance: {run_id}')
        dump(marker, identity)

    if target.exists():
        if read_json(target)['identity'] != identity:
            raise ValueError(f'Training result provenance mismatch: {run_id}')
    else:
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS is unavailable')
        set_seed(seed)
        tokenizer = AutoTokenizer.from_pretrained(BASE / 'data/tokenizer', local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            config['model'], revision=config['model_revision'], num_labels=2,
            attn_implementation='sdpa', local_files_only=True,
        )
        pool_tokens = load_from_disk(str(BASE / 'data/tokenized'))['pool']
        batches = PackedDataset(pool_tokens, indices, seed, recipe['batch_size'])
        padding = DataCollatorWithPadding(tokenizer)
        features = ('input_ids', 'attention_mask', 'token_type_ids', 'label', 'labels')

        def collate(examples):
            pack, = examples
            return padding([{k: row[k] for k in features if k in row} for row in pack])

        trainer = Trainer(
            model=model, train_dataset=batches, processing_class=tokenizer, data_collator=collate,
            args=TrainingArguments(
                output_dir=str(checkpoints), num_train_epochs=recipe['epochs'],
                per_device_train_batch_size=1, learning_rate=recipe['learning_rate'],
                weight_decay=recipe['weight_decay'], warmup_ratio=config['training']['warmup_ratio'],
                seed=seed, data_seed=seed, save_strategy='epoch', save_total_limit=len(recipe['steps']),
                remove_unused_columns=False, dataloader_pin_memory=False, optim='adamw_torch',
                logging_steps=20, report_to=[],
            ),
        )
        trainer.model_accepts_loss_kwargs = False
        if trainer.args.device.type != 'mps':
            raise RuntimeError(f'Unexpected device: {trainer.args.device}')
        start = time.monotonic()
        resume = get_last_checkpoint(str(checkpoints))
        print(f'{run_id}: {len(batches)} updates per epoch, resuming from {resume}', flush=True)
        trainer.train(resume_from_checkpoint=resume)
        if trainer.state.global_step != recipe['steps'][-1]:
            raise RuntimeError(f'Unexpected update count: {trainer.state.global_step}')
        weights = {
            str(step): file_hash(checkpoints / f'checkpoint-{step}/model.safetensors')
            for step in recipe['steps']
        }
        dump(target, {'identity': identity, 'weight_sha256': weights,
                      'seconds': time.monotonic() - start, 'log_history': trainer.state.log_history})
    for step in recipe['steps']:
        (checkpoints / f'checkpoint-{step}/optimizer.pt').unlink(missing_ok=True)
    print(f'Completed {run_id}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=read_json(HERE / 'plan.json')['runs'])
    parser.add_argument('seed', type=int)
    args = parser.parse_args()
    lock = OUTPUT / 'train.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        train(args.method, args.seed)


if __name__ == '__main__':
    main()
