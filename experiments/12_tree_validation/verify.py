"""Recompute metrics and verify source, checkpoint and validation provenance."""
import argparse
import csv
import json
from pathlib import Path
import sys

from sklearn.metrics import accuracy_score,f1_score

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/tree_validation'
from masks import clean_indices
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
import evaluate as previous


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sst-test',type=Path,required=True)
    p.add_argument('--imdb-source',type=Path,required=True)
    args=p.parse_args()
    sources=previous.load_sources(args.imdb_source,args.sst_test)
    data,meta=old.read_data()
    sources['glue']={'ids':data['test']['orig_idx'],'labels':data['test']['label'],'data_sha256':meta['splits']['test']['sha256']}
    masks=json.loads((OUT/'external_overlap.json').read_text())
    for name,source in sources.items():
        if source['data_sha256']!=masks['masks'][name]['data_sha256']:raise ValueError('Source mask mismatch')
    for seed in (1103,1201,1301):
        group=json.loads((OUT/'selections'/f'group_val__s{seed}.json').read_text())
        group_hash=group.pop('sha256')
        if old.digest(group)!=group_hash:raise ValueError('Validation selection mismatch')
        for dose in (0,111):
            runid=f'dose_{dose}__ss{seed}__ts{seed}'
            info=json.loads((OUT/'runs'/runid/'metrics.json').read_text())
            if (info['selection_sha256']!=group['training_selection_sha256'][str(dose)] or
                info['validation_selection_sha256']!=group_hash or info['global_step']!=615 or info['pilot']):
                raise ValueError('Training provenance mismatch')
            root=REPO/'outputs/tree_validation/checkpoints'/runid
            if (root/'validation_selection.sha256').read_text().strip()!=group_hash:raise ValueError('Checkpoint marker mismatch')
            checkpoint_hash=previous.file_hash(root/Path(info['best_checkpoint']).name/'model.safetensors')
            for name,source in sources.items():
                directory=OUT/('runs' if name=='glue' else f'{name}_runs')/runid
                with (directory/'predictions.csv').open() as f:rows=list(csv.DictReader(f))
                ids=[int(r.get('orig_idx',r.get('source_idx'))) for r in rows]
                labels=[int(r['label']) for r in rows];pred=[int(r['prediction']) for r in rows]
                if ids!=list(source['ids']) or labels!=list(source['labels']):raise ValueError('Prediction source order mismatch')
                metrics=info['metrics'] if name=='glue' else json.loads((directory/'metrics.json').read_text())
                if name!='glue' and (metrics['checkpoint_sha256']!=checkpoint_hash or metrics['data_sha256']!=source['data_sha256']):
                    raise ValueError('Evaluation provenance mismatch')
                for key,value in [('accuracy',accuracy_score(labels,pred)),('macro_f1',f1_score(labels,pred,average='macro'))]:
                    if abs(metrics[key]-value)>1e-10:raise ValueError('Metric mismatch')
                if name!='glue':
                    clean=clean_indices(masks['masks'][name])
                    y=[labels[i] for i in clean]; z=[pred[i] for i in clean]
                    if (abs(metrics['clean_accuracy']-accuracy_score(y,z))>1e-10 or
                        abs(metrics['clean_macro_f1']-f1_score(y,z,average='macro'))>1e-10):
                        raise ValueError('Clean metric mismatch')
            print('Verified',runid,flush=True)

if __name__=='__main__':main()
