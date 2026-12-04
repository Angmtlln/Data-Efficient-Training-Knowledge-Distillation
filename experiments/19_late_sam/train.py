"""Train paired AdamW and late-SAM models from the same epoch-two state."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

from datasets import load_from_disk
import torch
from torch.utils.data import DataLoader
import transformers
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup, set_seed)


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO / 'experiments/01_cpu_selection'
RESULTS = REPO / 'results/late_sam'
OUTPUT = REPO / 'outputs/late_sam'
METHODS = ('adamw', 'late_sam')
sys.path.insert(0, str(BASE / 'code'))
from common import digest, dump


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sam_second_pass(model, optimizer, batch, rho):
    parameters = [p for p in model.parameters() if p.grad is not None]
    with torch.no_grad():
        originals = [p.detach().clone() for p in parameters]
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in parameters]))
        scale = rho / norm.clamp_min(1e-12)
        for parameter in parameters:
            parameter.add_(parameter.grad * scale)
    optimizer.zero_grad(set_to_none=True)
    try:
        model(**batch).loss.backward()
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)


def train_epoch(model, optimizer, scheduler, loader, rank, rho=0.0):
    model.train()
    total = torch.zeros((), device='mps')
    order = []
    for step, (indices, features) in enumerate(loader, 1):
        order.extend(indices)
        batch = {key: value.to('mps') for key, value in features.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        if rho:
            sam_second_pass(model, optimizer, batch, rho)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        total += loss.detach()
        if step % 50 == 0:
            print(f'{rank}: {step}/{len(loader)}, loss {total.item() / step:.4f}', flush=True)
    return {'loss': total.item() / len(loader), 'steps': len(loader)}, order


def make_loader(tokenized, tokenizer, indices, seed, batch_size):
    examples = tokenized.select(indices).add_column('row', indices)
    pad = DataCollatorWithPadding(tokenizer)

    def collate(rows):
        return [r['row'] for r in rows], pad([
            {key: value for key, value in row.items() if key != 'row'} for row in rows
        ])

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(examples, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collate)
    return loader, generator


def make_optimizer(model, config, n_steps):
    # Match the archived lexical-root trainer's exclusion rules and warmup rounding.
    no_decay = ('bias', 'LayerNorm.weight', 'norm.weight')
    decayed, excluded = [], []
    for name, parameter in model.named_parameters():
        group = excluded if any(term in name for term in no_decay) else decayed
        group.append(parameter)
    optimizer = torch.optim.AdamW([
        {'params': decayed, 'weight_decay': config['weight_decay']},
        {'params': excluded, 'weight_decay': 0.0},
    ], lr=config['learning_rate'])
    scheduler = get_linear_schedule_with_warmup(optimizer, config['warmup_steps'], n_steps)
    return optimizer, scheduler


def save_prefix(path, identity, model, optimizer, scheduler, generator, history):
    temp = path.with_suffix('.tmp')
    torch.save({
        'identity': identity, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(), 'loader_rng': generator.get_state(),
        'torch_rng': torch.get_rng_state(), 'mps_rng': torch.mps.get_rng_state(),
        'history': history,
    }, temp)
    temp.replace(path)


def load_prefix(path, identity, model, optimizer, scheduler, generator):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['identity'] != identity:
        raise ValueError(f'Prefix provenance mismatch: {path}')
    model.load_state_dict(checkpoint['model'], strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    generator.set_state(checkpoint['loader_rng'])
    torch.set_rng_state(checkpoint['torch_rng'])
    torch.mps.set_rng_state(checkpoint['mps_rng'])
    return checkpoint['history']


def verify_finished(target, checkpoint, identity, method, order_path):
    saved = read_json(target)
    found = saved['identity']
    expected = {**identity, 'method': method, 'recipe': {'steps': [615]}}
    if (any(found.get(key) != value for key, value in expected.items())
            or found['order_sha256'] != file_hash(order_path)
            or saved['weight_sha256']['615'] != file_hash(checkpoint / 'model.safetensors')):
        raise ValueError(f'Result provenance mismatch: {target}')
    return found['prefix_sha256']


def train(seed):
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable')
    plan_path = HERE / 'plan.json'
    plan = read_json(plan_path)
    config_path = BASE / 'config.json'
    base = read_json(config_path)
    training = plan['training']
    snapshot = read_json(BASE / 'data/snapshot.json')
    pool = snapshot['splits']['pool']
    tokenization = read_json(BASE / 'data/tokenization.json')
    if (tokenization['snapshot'] != snapshot or tokenization['model_revision'] != base['model_revision']
            or base['training']['max_length'] != training['max_length']):
        raise ValueError('Tokenized data/model version mismatch')
    selection_file = RESULTS / 'selections' / f'lexical__s{seed}.json'
    selection = read_json(selection_file)
    selection_hash = selection.pop('sha256')
    indices = selection['indices']
    provenance = read_json(RESULTS / 'selection_provenance.json')
    if (digest(selection) != selection_hash or provenance['selections'][str(seed)] != selection_hash
            or selection['pool_sha256'] != pool['sha256'] or selection['selection_seed'] != seed
            or len(indices) != plan['budget'] or len(set(indices)) != len(indices)
            or not all(type(i) is int and 0 <= i < pool['n'] for i in indices)):
        raise ValueError(f'Invalid training selection: {selection_file}')
    identity = {
        'seed': seed, 'selection_sha256': selection_hash, 'plan_sha256': file_hash(plan_path),
        'base_config_sha256': file_hash(config_path), 'trainer_sha256': file_hash(HERE / 'train.py'),
        'model_revision': base['model_revision'], 'torch': str(torch.__version__),
        'transformers': transformers.__version__, 'platform': platform.platform(), 'device': 'mps',
    }
    prefix_dir = OUTPUT / 'prefixes'
    prefix_dir.mkdir(parents=True, exist_ok=True)
    prefix_path = prefix_dir / f's{seed}.pt'
    order_path = RESULTS / 'orders' / f's{seed}.json'
    target = {}
    checkpoint = {}
    completed = {}
    for method in METHODS:
        run_id = f'{method}__s{seed}'
        target[method] = RESULTS / 'runs' / f'{run_id}.json'
        checkpoint[method] = OUTPUT / 'checkpoints' / run_id / 'checkpoint-615'
        if target[method].exists():
            completed[method] = verify_finished(target[method], checkpoint[method], identity, method, order_path)
    if len(completed) == len(METHODS):
        if len(set(completed.values())) != 1:
            raise ValueError(f'These finished models do not share the prefix: {seed}')
        prefix_path.unlink(missing_ok=True)
        print(f'{seed}: both models already verified', flush=True)
        return
    if shutil.disk_usage(prefix_dir).free < 8 * 1024**3:
        raise RuntimeError(f'Less than 8 GiB available for checkpoints at seed {seed}')

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE / 'data/tokenizer', local_files_only=True)
    tokenized = load_from_disk(str(BASE / 'data/tokenized'))['pool']
    loader, generator = make_loader(tokenized, tokenizer, indices, seed, training['batch_size'])
    n_steps = training['epochs'] * len(loader)
    if n_steps != 615 or plan['sam']['start_epoch'] != training['shared_epochs'] + 1:
        raise ValueError('Training step count disagrees with the frozen plan')
    model = AutoModelForSequenceClassification.from_pretrained(
        base['model'], revision=base['model_revision'], num_labels=2, dtype=torch.float32,
        attn_implementation='sdpa', local_files_only=True,
    ).to('mps')
    optimizer, scheduler = make_optimizer(model, training, n_steps)
    if not prefix_path.exists():
        if completed:
            raise ValueError(f'Missing original training prefix: {seed}')
        history = []
        for epoch in range(1, training['shared_epochs'] + 1):
            log, _ = train_epoch(model, optimizer, scheduler, loader, f'{seed} shared epoch {epoch}')
            history.append({'epoch': epoch, **log})
        save_prefix(prefix_path, identity, model, optimizer, scheduler, generator, history)
    prefix_sha = file_hash(prefix_path)
    if any(value != prefix_sha for value in completed.values()):
        raise ValueError(f'The existing branch belongs to a different prefix: {seed}')
    for method in METHODS:
        if method in completed:
            continue
        start = time.monotonic()
        history = load_prefix(prefix_path, identity, model, optimizer, scheduler, generator)
        rho = plan['sam']['rho'] if method == 'late_sam' else 0.0
        log, order = train_epoch(model, optimizer, scheduler, loader, f'{seed} {method}', rho)
        if sorted(order) != sorted(indices) or scheduler.last_epoch != n_steps:
            raise ValueError(f'Invalid final-epoch batch order or step count: {seed}/{method}')
        registered_order = {'seed': seed, 'indices': order}
        if order_path.exists():
            if read_json(order_path) != registered_order:
                raise ValueError(f'The two arms saw different final-epoch order: {seed}')
        else:
            dump(order_path, registered_order)
        model.save_pretrained(checkpoint[method], safe_serialization=True)
        dump(checkpoint[method] / 'trainer_state.json', {'global_step': n_steps, 'max_steps': n_steps, 'epoch': 3})
        dump(target[method], {
            'identity': {**identity, 'method': method, 'recipe': {'steps': [n_steps]},
                         'prefix_sha256': prefix_sha, 'order_sha256': file_hash(order_path)},
            'weight_sha256': {'615': file_hash(checkpoint[method] / 'model.safetensors')},
            'seconds_final_epoch': time.monotonic() - start,
            'log_history': history + [{'epoch': 3, 'rho': rho, **log}],
        })
        print(f'{seed}: completed {method}', flush=True)
    prefix_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=read_json(HERE / 'plan.json')['seeds'], required=True)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'train.lock').open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        train(args.seed)


if __name__ == '__main__':
    main()
