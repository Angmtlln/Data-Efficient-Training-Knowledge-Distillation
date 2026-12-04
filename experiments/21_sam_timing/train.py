"""Train the frozen SAM epochs 2–3 candidate on an exact replication subset."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import time

from datasets import load_from_disk
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed
import transformers


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO / 'experiments/01_cpu_selection'
RESULTS = REPO / 'results/sam_timing'
OUTPUT = REPO / 'outputs/sam_timing'
METHOD = 'sam_epochs_2_3'


def load_trainer(plan):
    source = REPO / 'experiments/19_late_sam/train.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan['trainer_source_sha256']:
        raise ValueError(f'Original SAM trainer differs from the frozen source: {source}')
    spec = importlib.util.spec_from_file_location('late_sam_trainer', source)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return trainer


def baseline_run(seed, plan, pool, identity, trainer):
    pinned = plan['baseline']
    prior_plan_path = REPO / 'experiments/20_sam_replication/plan.json'
    prior = REPO / 'results/sam_replication'
    provenance_path = prior / 'selection_provenance.json'
    pins = {
        'plan_sha256': prior_plan_path,
        'selection_provenance_sha256': provenance_path,
        'evaluation_manifest_sha256': prior / 'evaluation/manifest.json',
    }
    selection_path = prior / 'selections' / f'lexical__s{seed}.json'
    order_path = prior / 'orders' / f's{seed}.json'
    receipt_path = prior / 'runs' / f'late_sam__s{seed}.json'
    seal_path = prior / 'evaluation/seals' / f's{seed}.json'
    for path in (selection_path, order_path, receipt_path, seal_path):
        reference = f'{pinned["commit"]}:{path.relative_to(REPO).as_posix()}'
        if subprocess.check_output(['git', 'show', reference], cwd=REPO) != path.read_bytes():
            raise ValueError(f'Baseline artifact differs from its fixed commit: {path}')
    if any(trainer.file_hash(path) != pinned[key] for key, path in pins.items()):
        raise ValueError('Baseline plan, selection provenance or evaluation manifest changed.')

    prior_plan = trainer.read_json(prior_plan_path)
    training = {key: value for key, value in prior_plan['training'].items() if key != 'shared_epochs'}
    if (any(plan[key] != prior_plan[key] for key in ('seeds', 'budget', 'reference', 'trainer_source_sha256'))
            or plan['training'] != training or plan['sam'] != {'rho': prior_plan['sam']['rho'], 'start_epoch': 2}):
        raise ValueError('Candidate plan differs from the baseline outside the SAM start epoch.')

    selection = trainer.read_json(selection_path)
    selection_hash = selection.pop('sha256')
    indices = selection['indices']
    registered = trainer.read_json(provenance_path)['selections'][str(seed)]
    if (len(indices) != len(set(indices)) or len(indices) != plan['budget']
            or not all(type(i) is int and 0 <= i < pool['n'] for i in indices)
            or selection['selection_seed'] != seed or selection['pool_sha256'] != pool['sha256']
            or not selection_hash == registered == trainer.digest(selection)):
        raise ValueError(f'Invalid baseline selection: {seed}')
    order = trainer.read_json(order_path)
    order_hash = trainer.file_hash(order_path)
    if order['seed'] != seed or sorted(order['indices']) != sorted(indices):
        raise ValueError(f'Invalid baseline order: {seed}')

    receipt = trainer.read_json(receipt_path)
    receipt_hash = trainer.file_hash(receipt_path)
    seal = trainer.read_json(seal_path)
    expected = {
        **identity, 'plan_sha256': pinned['plan_sha256'], 'method': 'late_sam',
        'trainer_sha256': trainer.file_hash(prior_plan_path.with_name('train.py')),
        'selection_sha256': selection_hash, 'order_sha256': order_hash,
    }
    baseline_epoch1 = receipt['log_history'][0]
    if (any(receipt['identity'].get(key) != value for key, value in expected.items())
            or seal['arms']['late_sam']['receipt_sha256'] != receipt_hash
            or seal['manifest_sha256'] != pinned['evaluation_manifest_sha256']
            or baseline_epoch1['epoch'] != 1 or baseline_epoch1['steps'] != math.ceil(plan['budget'] / training['batch_size'])
            or not math.isfinite(baseline_epoch1['loss'])):
        raise ValueError(f'Baseline receipt or training environment differs: {seed}')
    return indices, order['indices'], baseline_epoch1['loss'], {
        'selection_sha256': selection_hash, 'order_sha256': order_hash,
        'baseline_receipt_sha256': receipt_hash,
    }


def train(seed, plan, trainer):
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable')
    config_path = BASE / 'config.json'
    config = trainer.read_json(config_path)
    training = plan['training']
    snapshot = trainer.read_json(BASE / 'data/snapshot.json')
    tokenization = trainer.read_json(BASE / 'data/tokenization.json')
    if (tokenization['snapshot'] != snapshot or tokenization['model_revision'] != config['model_revision']
            or config['training']['max_length'] != training['max_length']):
        raise ValueError('Tokenized data/model version mismatch')
    environment = {
        'seed': seed, 'base_config_sha256': trainer.file_hash(config_path), 'recipe': {'steps': [615]},
        'model_revision': config['model_revision'], 'torch': str(torch.__version__),
        'transformers': transformers.__version__, 'platform': platform.platform(), 'device': 'mps',
    }
    indices, previous_order, baseline_epoch1_loss, reference = baseline_run(
        seed, plan, snapshot['splits']['pool'], environment, trainer)
    identity = {
        **environment, **reference, 'method': METHOD, 'plan_sha256': trainer.file_hash(HERE / 'plan.json'),
        'trainer_sha256': trainer.file_hash(HERE / 'train.py'),
    }
    run = f'{METHOD}__s{seed}'
    receipt = RESULTS / 'runs' / f'{run}.json'
    checkpoint = OUTPUT / 'checkpoints' / run / 'checkpoint-615'
    weight = checkpoint / 'model.safetensors'
    state = {'global_step': 615, 'max_steps': 615, 'epoch': 3}
    if receipt.is_file():
        record = trainer.read_json(receipt)
        if (record['identity'] != identity or not weight.is_file()
                or record['weight_sha256'] != {'615': trainer.file_hash(weight)}
                or trainer.read_json(checkpoint / 'trainer_state.json') != state):
            raise ValueError(f'Existing candidate checkpoint does not match its receipt: {run}')
        print(f'{run}: restored existing finished run', flush=True)
        return
    if shutil.disk_usage(OUTPUT).free < 8 * 1024**3:
        raise RuntimeError(f'Less than 8 GiB available for the candidate at seed {seed}')

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE / 'data/tokenizer', local_files_only=True)
    tokenized = load_from_disk(str(BASE / 'data/tokenized'))['pool']
    loader, _ = trainer.make_loader(tokenized, tokenizer, indices, seed, training['batch_size'])
    n_steps = training['epochs'] * len(loader)
    if n_steps != state['global_step']:
        raise ValueError('Training step count disagrees with the frozen plan')
    model = AutoModelForSequenceClassification.from_pretrained(
        config['model'], revision=config['model_revision'], num_labels=2, dtype=torch.float32,
        attn_implementation='sdpa', local_files_only=True,
    ).to('mps')
    optimizer, scheduler = trainer.make_optimizer(model, training, n_steps)
    history = []
    for epoch in range(1, training['epochs'] + 1):
        start = time.monotonic()
        rho = plan['sam']['rho'] if epoch >= plan['sam']['start_epoch'] else 0.0
        log, order = trainer.train_epoch(model, optimizer, scheduler, loader, f'{run} epoch {epoch}', rho)
        history.append({'epoch': epoch, 'rho': rho, **log})
        if epoch == 1:
            delta = log['loss'] - baseline_epoch1_loss
            print(f'{run}: AdamW epoch 1 loss delta vs late SAM = {delta:+.9g}', flush=True)

    if order != previous_order or scheduler.last_epoch != n_steps:
        raise ValueError(f'Final training order or step count differs from the baseline: {run}')
    seconds_final_epoch = time.monotonic() - start
    model.save_pretrained(checkpoint, safe_serialization=True)
    trainer.dump(checkpoint / 'trainer_state.json', state)
    trainer.dump(receipt, {
        'identity': identity, 'weight_sha256': {'615': trainer.file_hash(weight)},
        'seconds_final_epoch': seconds_final_epoch, 'log_history': history,
        'baseline_epoch1_loss': baseline_epoch1_loss, 'epoch1_loss_delta_vs_late_sam': delta,
    })
    print(f'{run}: completed candidate', flush=True)


def main():
    plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=plan['seeds'])
    args = parser.parse_args()
    trainer = load_trainer(plan)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'train.lock').open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        train(args.seed, plan, trainer)


if __name__ == '__main__':
    main()
