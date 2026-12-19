"""Recompute evaluation metrics and verify predictions against stored weights."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
spec=importlib.util.spec_from_file_location("kmeans_evaluate", Path(__file__).resolve().parent / "evaluate.py")
evaluate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/kmeans_comparison'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sst-test',type=Path,default=evaluate.WORK/'sst_original_test.txt')
    parser.add_argument('--imdb-source',type=Path,default=evaluate.WORK/'imdb_test')
    args=parser.parse_args()
    _,frozen=evaluate.base.load_frozen();ids=frozen['yelp_512']['row_ids']
    sources={'yelp64':evaluate.subset(frozen['yelp_64'],ids),'yelp512':evaluate.subset(frozen['yelp_512'],ids)}
    sst=evaluate.base.previous.load_sources(args.imdb_source,args.sst_test)['original_sst']
    labels={'sst':np.asarray(sst['labels']),'yelp64':sources['yelp64']['labels'],'yelp512':sources['yelp512']['labels']}
    data,_=evaluate.base.old.read_data();glue=np.asarray(data['test']['label'])
    for seed in (1103,1201,1301,1401,1501):
        for method in ('long_random','cluster_random','cluster_center'):
            runid=f'{method}__ss{seed}__ts{seed}';directory=OUT/'runs'/runid
            info=json.loads((directory/'metrics.json').read_text())
            rows=list(csv.DictReader((directory/'predictions.csv').open()))
            target=np.array([int(row['label']) for row in rows]);guess=np.array([int(row['prediction']) for row in rows])
            if not np.array_equal(target,glue) or abs(accuracy_score(target,guess)-info['metrics']['accuracy'])>1e-10 or abs(f1_score(target,guess,average='macro')-info['metrics']['macro_f1'])>1e-10:raise ValueError('GLUE mismatch')
            ext=OUT/'external'/runid;meta=json.loads((ext/'metadata.json').read_text()); path=ext/'predictions.npz'
            ckpt=ROOT/'outputs/kmeans_comparison/checkpoints'/runid/Path(info['best_checkpoint']).name/'model.safetensors'
            if evaluate.base.previous.file_hash(ckpt)!=meta['weight_sha256'] or evaluate.base.previous.file_hash(path)!=meta['prediction_sha256']:raise ValueError('File hash mismatch')
            with np.load(path,allow_pickle=False) as f:
                for name in labels:
                    prob=f[name];y=labels[name];pred=(prob>=.5).astype('uint8');score=meta['scores'][name]
                    if len(prob)!=len(y) or not np.all(np.isfinite(prob)) or abs(accuracy_score(y,pred)-score['accuracy'])>1e-10 or abs(f1_score(y,pred,average='macro')-score['macro_f1'])>1e-10:raise ValueError('External metric mismatch')
    print('Verified 15 checkpoints and all metrics')
if __name__=='__main__':main()
