"""Retain the best model for a completed run."""
import json
from pathlib import Path
import shutil
import sys

root=Path(__file__).resolve().parents[2]
runid=sys.argv[1]
if Path(runid).name!=runid or not runid.startswith(('long_random__','cluster_random__','cluster_center__')):
    raise ValueError('Invalid run ID')
result=root/'results/kmeans_comparison/runs'/runid
info=json.loads((result/'metrics.json').read_text())
if not (result/'predictions.csv').is_file() or info['pilot'] or info['split']!='test':
    raise ValueError('Incomplete run')
checkpoint_root=(root/'outputs/kmeans_comparison/checkpoints').resolve()
directory=checkpoint_root/runid
if directory.is_symlink() or directory.resolve().parent!=checkpoint_root:
    raise ValueError('Unsafe directory')
best=directory/Path(info['best_checkpoint']).name
if best.is_symlink() or not (best/'model.safetensors').is_file():
    raise ValueError('Missing best model')
for checkpoint in directory.glob('checkpoint-*'):
    if checkpoint.is_symlink():raise ValueError('Unexpected symlink')
    if checkpoint!=best:shutil.rmtree(checkpoint)
(best/'optimizer.pt').unlink(missing_ok=True)
