"""Average two saved checkpoints of one training run into a single model."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file


DEFAULT_STEPS = (410, 615)
WEIGHTS = 'model.safetensors'
CONFIG = 'config.json'
TRAINER_STATE = 'trainer_state.json'
MANIFEST = 'averaging.json'


def file_hash(path):
    checksum = hashlib.sha256()
    with path.open('rb') as file:
        while block := file.read(8 * 1024 * 1024):
            checksum.update(block)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_sources(run_root, steps):
    if len(steps) != 2 or not (0 < steps[0] < steps[1]):
        raise ValueError('Specify two positive, increasing checkpoint steps.')
    run_root = run_root.resolve(strict=True)
    checkpoints, states, records = [], [], []
    for step in steps:
        path = run_root / f'checkpoint-{step}'
        if path.is_symlink() or not path.is_dir() or path.resolve().parent != run_root:
            raise ValueError(f'Checkpoint must be a directory in the same run: {path}')
        for name in (WEIGHTS, CONFIG, TRAINER_STATE):
            file = path / name
            if file.is_symlink() or not file.is_file():
                raise ValueError(f'Missing regular checkpoint file: {file}')
        state = read_json(path / TRAINER_STATE)
        if state['global_step'] != step:
            raise ValueError(f'Trainer step does not match checkpoint name: {path}')
        checkpoints.append(path)
        states.append(state)
        records.append({
            'step': step,
            'checkpoint': path.name,
            'weights_sha256': file_hash(path / WEIGHTS),
            'config_sha256': file_hash(path / CONFIG),
            'trainer_state_sha256': file_hash(path / TRAINER_STATE),
        })
    earlier, later = states
    first, last = earlier['log_history'], later['log_history']
    if (not first or len(last) <= len(first) or first != last[:len(first)]
            or not (0 < first[-1].get('step', 0) <= steps[0] < last[-1].get('step', 0) <= steps[1])
            or any(earlier[key] != later[key] for key in ('max_steps', 'train_batch_size', 'num_train_epochs'))):
        raise ValueError('Trainer state histories do not identify one training trajectory.')
    if records[0]['config_sha256'] != records[1]['config_sha256']:
        raise ValueError('Checkpoint model configs differ.')
    return checkpoints, {
        'format_version': 1,
        'algorithm': 'equal_mean_of_two_checkpoints',
        'coefficients': [0.5, 0.5],
        'arithmetic': 'cpu_float32',
        'run_name': run_root.name,
        'sources': records,
    }


def verify_cached(output, expected):
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f'Output must be a regular model directory: {output}')
    manifest_file = output / MANIFEST
    if not manifest_file.is_file():
        raise ValueError(f'Existing output has no averaging manifest: {output}')
    found = read_json(manifest_file)
    observed = {key: found.get(key) for key in expected}
    if observed != expected:
        raise ValueError(f'Existing averaged model uses different source checkpoints: {output}')
    if (found['output_weights_sha256'] != file_hash(output / WEIGHTS)
            or found['output_config_sha256'] != file_hash(output / CONFIG)
            or found['output_config_sha256'] != expected['sources'][0]['config_sha256']):
        raise ValueError(f'Existing averaged model failed checksum verification: {output}')
    return found


@torch.no_grad()
def average_tensors(first_path, second_path):
    tensors = {}
    with safe_open(first_path, framework='pt', device='cpu') as first, \
            safe_open(second_path, framework='pt', device='cpu') as second:
        if any((source.metadata() or {}).get('format') != 'pt' for source in (first, second)):
            raise ValueError('Expected PyTorch-format safetensors checkpoints.')
        keys = sorted(first.keys())
        if not keys or keys != sorted(second.keys()):
            raise ValueError('Checkpoint tensor keys differ.')
        for key in keys:
            earlier, later = first.get_slice(key), second.get_slice(key)
            if earlier.get_shape() != later.get_shape() or earlier.get_dtype() != later.get_dtype():
                raise ValueError(f'Checkpoint tensor shape or dtype differs: {key}')
            a = first.get_tensor(key)
            b = second.get_tensor(key)
            if a.is_floating_point():
                if a.dtype != torch.float32:
                    raise ValueError(f'Expected float32 weights: {key} has {a.dtype}')
                # Halve before adding to avoid overflow for two large finite values.
                value = a.mul(.5).add_(b, alpha=.5)
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f'Non-finite averaged weights: {key}')
            else:
                if a.is_complex() or not torch.equal(a, b):
                    raise ValueError(f'Unsupported or different non-floating buffer: {key}')
                value = a.clone()
            tensors[key] = value.contiguous()
    return tensors


def average_checkpoints(run_root, output, steps=DEFAULT_STEPS):
    """Return verified source and output hashes and create the model if absent."""
    checkpoints, expected = load_sources(Path(run_root), tuple(steps))
    output = Path(output)
    if output.exists() or output.is_symlink():
        return verify_cached(output, expected)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as temp:
        stage = Path(temp) / 'model'
        stage.mkdir()
        tensors = average_tensors(checkpoints[0] / WEIGHTS, checkpoints[1] / WEIGHTS)
        tensor_count = len(tensors)
        save_file(tensors, stage / WEIGHTS, metadata={'format': 'pt'})
        del tensors
        shutil.copyfile(checkpoints[0] / CONFIG, stage / CONFIG)
        manifest = {
            **expected,
            'tensor_count': tensor_count,
            'output_weights_sha256': file_hash(stage / WEIGHTS),
            'output_config_sha256': file_hash(stage / CONFIG),
        }
        if manifest['output_config_sha256'] != expected['sources'][0]['config_sha256']:
            raise ValueError('Source config changed while copying the checkpoint.')
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        try:
            stage.rename(output)
        except OSError:
            # A concurrent worker may have finished the identical model first.
            if output.exists() or output.is_symlink():
                return verify_cached(output, expected)
            raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path, help='Directory holding two checkpoints of one training run.')
    parser.add_argument('output', type=Path, help='Directory for the single averaged model.')
    parser.add_argument('--steps', nargs=2, type=int, default=DEFAULT_STEPS, metavar=('EARLIER', 'LATER'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = average_checkpoints(args.run_root, args.output, args.steps)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
