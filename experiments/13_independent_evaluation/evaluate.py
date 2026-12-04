"""Evaluate all frozen models on unseen review datasets without retraining."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score
from transformers import AutoModelForSequenceClassification

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/independent_evaluation'
CACHE=REPO/'outputs/independent_evaluation/frozen'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
import evaluate as previous
spec=importlib.util.spec_from_file_location('independent_prepare',HERE/'prepare.py')
study_prepare=importlib.util.module_from_spec(spec)
spec.loader.exec_module(study_prepare)

SEEDS=(1103,1201,1301,1401,1501)
DATASETS=('cad_64','cad_512','expert_64','expert_512','yelp_64','yelp_512')


def jobs():
    runs=[]
    for regime,seeds,doses in [('dose',SEEDS,(0,62,111)),('tree',SEEDS[:3],(0,111))]:
        root=REPO/('results/contrast_dose' if regime=='dose' else 'results/tree_validation')
        checkpoint_root=REPO/('outputs/contrast_dose/checkpoints' if regime=='dose' else 'outputs/tree_validation/checkpoints')
        for seed in seeds:
            for dose in doses:
                runid=f'dose_{dose}__ss{seed}__ts{seed}'
                info=json.loads((root/'runs'/runid/'metrics.json').read_text())
                selection=json.loads((REPO/'results/contrast_dose/selections'/f'{dose}__s{seed}.json').read_text())
                selection_hash=selection.pop('sha256')
                if (old.digest(selection)!=selection_hash or info['selection_sha256']!=selection_hash or
                    info['name']!=f'dose_{dose}' or info['training_seed']!=seed or info['pilot'] or info['split']!='test'):
                    raise ValueError(f'Run provenance mismatch: {regime}/{runid}')
                if regime=='tree':
                    val=json.loads((REPO/'results/tree_validation/selections'/f'group_val__s{seed}.json').read_text())
                    checksum=val.pop('sha256')
                    marker=checkpoint_root/runid/'validation_selection.sha256'
                    if (old.digest(val)!=checksum or info.get('validation_selection_sha256')!=checksum or
                        not marker.is_file() or marker.read_text().strip()!=checksum):
                        raise ValueError('Group validation provenance mismatch')
                source=json.loads((root/'original_sst_runs'/runid/'metrics.json').read_text())
                checkpoint=checkpoint_root/runid/Path(info['best_checkpoint']).name
                if not (checkpoint/'model.safetensors').is_file():raise ValueError('Missing checkpoint')
                runs.append({'regime':regime,'seed':seed,'dose':dose,'runid':runid,'info':info,
                             'selection_sha256':selection_hash,'checkpoint':checkpoint,
                             'expected_weight_sha256':source['checkpoint_sha256']})
    return runs


def load_frozen():
    manifest=json.loads((OUT/'manifest.json').read_text())
    datasets={}
    for name in DATASETS:
        path=CACHE/f'{name}.npz'
        if previous.file_hash(path)!=manifest['datasets'][name]['file_sha256']:
            raise ValueError('Frozen file checksum mismatch: '+name)
        with np.load(path,allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
        if study_prepare.digest_arrays(arrays)!=manifest['datasets'][name]['array_sha256']:
            raise ValueError('Frozen array checksum mismatch: '+name)
        n=len(arrays['labels']);off=arrays['offsets']
        if (len(off)!=n+1 or off[0]!=0 or off[-1]!=len(arrays['input_ids']) or np.any(np.diff(off)<=0) or
            any(len(arrays[k])!=n for k in ('row_ids','clean','truncated','prior_imdb_overlap'))):
            raise ValueError('Malformed frozen input: '+name)
        if name.startswith(('cad_','expert_')):
            if n%2 or len(arrays['pair_visible'])!=n//2 or not np.all(arrays['row_ids'][::2]==arrays['row_ids'][1::2]):
                raise ValueError('Malformed pairs: '+name)
        datasets[name]=arrays
    sample=json.loads((OUT/'yelp_sample_indices.json').read_text())
    if (sample['seed']!=271828 or old.digest(sample['indices'])!=sample['sha256'] or
        sample['sha256']!=manifest['yelp_sample_indices_sha256'] or
        sample['indices']!=datasets['yelp_512']['row_ids'].tolist()):
        raise ValueError('Frozen Yelp sample mismatch')
    return manifest,datasets


def infer(model,arrays,pad,device,batch_size,progress):
    offsets=arrays['offsets'];flat=arrays['input_ids'];lengths=np.diff(offsets);order=np.argsort(lengths,kind='stable')
    probs=np.empty(len(lengths),dtype=np.float32);started=time.time()
    with torch.inference_mode():
        for start in range(0,len(order),batch_size):
            ids=order[start:start+batch_size];width=int(lengths[ids].max())
            token=np.full((len(ids),width),pad,dtype=np.int64);mask=np.zeros((len(ids),width),dtype=np.int64)
            for row,i in enumerate(ids):
                length=int(lengths[i]);token[row,:length]=flat[offsets[i]:offsets[i+1]];mask[row,:length]=1
            logits=model(input_ids=torch.from_numpy(token).to(device),attention_mask=torch.from_numpy(mask).to(device)).logits
            probs[ids]=torch.softmax(logits.float(),dim=-1)[:,1].cpu().numpy()
            if progress and (start//batch_size)%100==0:
                print('  processed',min(start+len(ids),len(order)),'/',len(order),'seconds',round(time.time()-started),flush=True)
    return probs


def binary_score(y,p,mask):
    y=y[mask];p=p[mask]
    if not len(y):return {'n':0}
    return {'n':len(y),'correct':int((y==p).sum()),'accuracy':float(accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,average='macro'))}


def pair_score(y,p,mask):
    y=y.reshape(-1,2)[mask];p=p.reshape(-1,2)[mask]
    if not len(y):return {'n':0}
    correct=y==p
    return {'n':len(y),'original_accuracy':float(correct[:,0].mean()),'revised_accuracy':float(correct[:,1].mean()),
            'original_macro_f1':float(f1_score(y[:,0],p[:,0],average='macro')),
            'revised_macro_f1':float(f1_score(y[:,1],p[:,1],average='macro')),
            'both_correct':float((correct[:,0]&correct[:,1]).mean()),'flip_rate':float((p[:,0]!=p[:,1]).mean())}


def scores(name,arrays,pred):
    y=arrays['labels'];clean=arrays['clean'];prior=arrays['prior_imdb_overlap']
    if name.startswith(('cad_','expert_')):
        clean_pair=clean[::2]&clean[1::2];prior_pair=prior[::2]|prior[1::2];visible=arrays['pair_visible']
        slices={'all':np.ones(len(visible),dtype=bool),'clean':clean_pair,'visible':visible,
                'clean_visible':clean_pair&visible,'no_prior_imdb_overlap':~prior_pair,
                'clean_no_prior_imdb_overlap':clean_pair&~prior_pair}
        return {key:pair_score(y,pred,mask) for key,mask in slices.items()}
    slices={'all':np.ones(len(y),dtype=bool),'clean':clean,'no_prior_imdb_overlap':~prior,
            'clean_no_prior_imdb_overlap':clean&~prior}
    return {key:binary_score(y,pred,mask) for key,mask in slices.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--max-models',type=int,default=None,help='Optional development-only limit')
    args=parser.parse_args()
    manifest,datasets=load_frozen();runs=jobs()
    if [r['selection_sha256'] for r in runs if r['regime']=='dose']!=manifest['training_hashes']:
        raise ValueError('Frozen inputs were audited against different training selections')
    group_hashes=[json.loads((REPO/'results/tree_validation/selections'/f'group_val__s{s}.json').read_text())['sha256'] for s in SEEDS[:3]]
    if group_hashes!=manifest['group_validation_hashes']:
        raise ValueError('Frozen inputs were audited against different validation selections')
    print('Validated frozen sources and',len(runs),'model records',flush=True)
    if args.check_only:return
    device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if device is None:raise ValueError('CUDA or MPS is required')
    if args.max_models is not None:runs=runs[:args.max_models]
    for run in runs:
        weight_hash=previous.file_hash(run['checkpoint']/'model.safetensors')
        if weight_hash!=run['expected_weight_sha256']:raise ValueError('Checkpoint checksum mismatch')
        runkey=f"{run['regime']}_{run['dose']}__s{run['seed']}"
        model=None
        for name in DATASETS:
            directory=OUT/'runs'/runkey/name
            directory.mkdir(parents=True,exist_ok=True)
            result_path=directory/'metrics.json';prediction_path=directory/'predictions.npz'
            if result_path.exists():
                result=json.loads(result_path.read_text())
                if (not prediction_path.is_file() or result['checkpoint_sha256']!=weight_hash or
                    result['dataset_sha256']!=manifest['datasets'][name]['array_sha256'] or
                    result['selection_sha256']!=run['selection_sha256']):
                    raise ValueError('Existing evaluation mismatch')
                continue
            if model is None:
                model=AutoModelForSequenceClassification.from_pretrained(str(run['checkpoint']),attn_implementation='sdpa').to(device).eval()
            started=time.time();arrays=datasets[name]
            limit=int(name.rsplit('_',1)[1]);batch_size=64 if limit==64 else 16
            print('Starting',runkey,name,'batch',batch_size,flush=True)
            prob=infer(model,arrays,manifest['pad_token_id'],device,batch_size,name=='yelp_64')
            pred=(prob>=.5).astype(np.uint8)
            payload={k:arrays[k] for k in ('labels','row_ids','clean','truncated','prior_imdb_overlap')}
            if 'pair_visible' in arrays:payload['pair_visible']=arrays['pair_visible']
            payload.update({'prediction':pred,'p_positive':prob})
            tmp=prediction_path.with_suffix('.npz.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,**payload)
            tmp.replace(prediction_path)
            result={'regime':run['regime'],'dose':run['dose'],'seed':run['seed'],'selection_sha256':run['selection_sha256'],
                    'checkpoint_sha256':weight_hash,'dataset_sha256':manifest['datasets'][name]['array_sha256'],
                    'prediction_sha256':previous.file_hash(prediction_path),'device':device,'max_length':limit,
                    'batch_size':batch_size,'seconds':time.time()-started,'scores':scores(name,arrays,pred)}
            tmp=result_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(result_path)
            print('Completed',runkey,name,'seconds',round(result['seconds']),flush=True)
        if model is not None:
            del model;gc.collect()
            if device=='mps':torch.mps.empty_cache()
            elif device=='cuda':torch.cuda.empty_cache()

if __name__=='__main__':main()
