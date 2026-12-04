"""Keep each completed run's best model; remove its temporary optimizer files."""
import json
from pathlib import Path
import shutil
import sys

repo = Path(__file__).resolve().parents[2]
runid = sys.argv[1]
if Path(runid).name != runid or not runid.startswith('dose_'):
    raise ValueError('Invalid run ID')
result = repo / 'results/tree_validation/runs' / runid
info = json.loads((result / 'metrics.json').read_text())
if not (result / 'predictions.csv').is_file() or info['pilot'] or info['split'] != 'test':
    raise ValueError('Incomplete run')
if runid != f"{info['name']}__ss{info['selection_seed']}__ts{info['training_seed']}":
    raise ValueError('Mismatched run')
parent = (repo / 'outputs/tree_validation/checkpoints').resolve()
root = parent / runid
if root.is_symlink() or root.resolve().parent != parent:
    raise ValueError('Unsafe checkpoint directory')
best = root / Path(info['best_checkpoint']).name
if best.is_symlink() or not (best / 'config.json').is_file() or not (best / 'model.safetensors').is_file():
    raise ValueError('Missing best model')
for folder in root.glob('checkpoint-*'):
    if folder.is_symlink():
        raise ValueError('Refusing symlink checkpoint')
    if folder != best:
        shutil.rmtree(folder)
optimizer = best / 'optimizer.pt'
if optimizer.is_symlink():
    raise ValueError('Refusing symlink optimizer')
optimizer.unlink(missing_ok=True)
print('Preserved best checkpoint for', runid, flush=True)
