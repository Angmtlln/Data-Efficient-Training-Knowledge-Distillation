"""Compare actual tensor values when both runs chose the same epoch."""
import json
from pathlib import Path
import torch
from safetensors import safe_open

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'results/tree_validation'
OLD=REPO/'results/contrast_dose'
rows=[]
for seed in (1103,1201,1301):
    for dose in (0,111):
        runid=f'dose_{dose}__ss{seed}__ts{seed}'
        a=json.loads((OLD/'runs'/runid/'metrics.json').read_text())
        b=json.loads((OUT/'runs'/runid/'metrics.json').read_text())
        a_step=Path(a['best_checkpoint']).name
        b_step=Path(b['best_checkpoint']).name
        if a_step!=b_step:
            rows.append({'seed':seed,'dose':dose,'same_epoch':False})
            continue
        a_path=REPO/'outputs/contrast_dose/checkpoints'/runid/a_step/'model.safetensors'
        b_path=REPO/'outputs/tree_validation/checkpoints'/runid/b_step/'model.safetensors'
        different=[]; total_abs=0.0; elements=0; max_abs=0.0
        with safe_open(a_path,framework='pt',device='cpu') as fa, safe_open(b_path,framework='pt',device='cpu') as fb:
            keys=list(fa.keys())
            if keys!=list(fb.keys()):raise ValueError('Model tensor names differ')
            for key in keys:
                x,y=fa.get_tensor(key),fb.get_tensor(key)
                if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError('Model tensor layout differs')
                if not torch.equal(x,y):different.append(key)
                if x.is_floating_point():
                    delta=(x.float()-y.float()).abs()
                    total_abs+=float(delta.sum(dtype=torch.float64)); elements+=delta.numel()
                    max_abs=max(max_abs,float(delta.max()))
        rows.append({'seed':seed,'dose':dose,'same_epoch':True,'tensor_count':len(keys),
                     'different_tensors':len(different),'identical_tensors':len(keys)-len(different),
                     'different_tensor_names':different,'mean_absolute_parameter_difference':total_abs/elements,
                     'max_absolute_parameter_difference':max_abs,'floating_parameter_count':elements})
        print(seed,dose,'differing tensors',len(different),'of',len(keys),
              'mean abs difference',total_abs/elements,'max abs difference',max_abs,flush=True)
(OUT/'weight_comparison.json').write_text(json.dumps({'runs':rows},indent=2)+'\n')
