"""Evaluate the six group-validation checkpoints on fixed prior public datasets."""
import argparse
import csv
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score
from transformers import AutoModelForSequenceClassification,AutoTokenizer

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/tree_validation'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
import evaluate as previous
from masks import clean_indices


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sst-test',type=Path,required=True)
    p.add_argument('--imdb-source',type=Path,required=True)
    args=p.parse_args()
    sources=previous.load_sources(args.imdb_source,args.sst_test)
    _,meta=old.read_data()
    masks=json.loads((OUT/'external_overlap.json').read_text())
    if masks['original_validation_sha256']!=meta['splits']['val']['sha256']:
        raise ValueError('Original validation changed')
    for name,source in sources.items():
        if source['data_sha256']!=masks['masks'][name]['data_sha256']:
            raise ValueError('External source changed')
    device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if device is None: raise ValueError('GPU required')
    tokenizer=AutoTokenizer.from_pretrained(str(REPO/'experiments/01_cpu_selection/data/tokenizer'),local_files_only=True)
    for pos,seed in enumerate((1103,1201,1301)):
        group=json.loads((OUT/'selections'/f'group_val__s{seed}.json').read_text())
        group_hash=group.pop('sha256')
        if old.digest(group)!=group_hash or group_hash!=masks['group_validation_sha256'][pos]:
            raise ValueError('Group validation changed')
        for j,dose in enumerate((0,111)):
            runid=f'dose_{dose}__ss{seed}__ts{seed}'
            info=json.loads((OUT/'runs'/runid/'metrics.json').read_text())
            selection_hash=group['training_selection_sha256'][str(dose)]
            if (info['selection_sha256']!=selection_hash or info.get('validation_selection_sha256')!=group_hash
                or info.get('validation_source')!='pool_source_tree_disjoint'
                or selection_hash!=masks['training_selection_sha256'][2*pos+j] or info['pilot'] or info['split']!='test'):
                raise ValueError('Training provenance mismatch')
            checkpoint=REPO/'outputs/tree_validation/checkpoints'/runid/Path(info['best_checkpoint']).name
            marker=checkpoint.parent/'validation_selection.sha256'
            if not marker.is_file() or marker.read_text().strip()!=group_hash:
                raise ValueError('Checkpoint validation provenance mismatch')
            weight_hash=previous.file_hash(checkpoint/'model.safetensors')
            model=None
            for name,source in sources.items():
                dest=OUT/f'{name}_runs'/runid
                dest.mkdir(parents=True,exist_ok=True)
                output=dest/'metrics.json'
                if output.exists():
                    saved=json.loads(output.read_text())
                    if saved['checkpoint_sha256']!=weight_hash or saved['data_sha256']!=source['data_sha256']:
                        raise ValueError('Saved evaluation mismatch')
                    continue
                if model is None:
                    model=AutoModelForSequenceClassification.from_pretrained(str(checkpoint),attn_implementation='sdpa').to(device).eval()
                probs=previous.infer(model,tokenizer,source,device)
                pred=probs.argmax(axis=1); labels=np.asarray(source['labels']); clean=np.asarray(clean_indices(masks['masks'][name]))
                with (dest/'predictions.csv').open('w',newline='') as f:
                    w=csv.writer(f,lineterminator='\n');w.writerow(['source_idx','label','prediction','p_positive'])
                    w.writerows(zip(source['ids'],labels.tolist(),pred.tolist(),probs[:,1].tolist()))
                result={'runid':runid,'selection_sha256':selection_hash,'validation_selection_sha256':group_hash,
                        'checkpoint_sha256':weight_hash,'data_sha256':source['data_sha256'],'n':len(labels),'clean_n':len(clean),
                        'accuracy':float(accuracy_score(labels,pred)),'macro_f1':float(f1_score(labels,pred,average='macro')),
                        'clean_accuracy':float(accuracy_score(labels[clean],pred[clean])),
                        'clean_macro_f1':float(f1_score(labels[clean],pred[clean],average='macro'))}
                output.write_text(json.dumps(result,indent=2)+'\n')
                print('Evaluated',name,runid,flush=True)
            if model is not None:
                del model; gc.collect()
                if device=='mps':torch.mps.empty_cache()

if __name__=='__main__': main()
