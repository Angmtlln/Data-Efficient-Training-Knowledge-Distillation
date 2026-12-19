"""Evaluate saved models on SST binary test and the fixed Yelp sample."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/kmeans_comparison'
spec=importlib.util.spec_from_file_location('independent_eval',ROOT/'experiments/13_independent_evaluation/evaluate.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
prep=base.study_prepare
WORK=Path('/Users/abikineev/Documents/Codex/2026-11-19/crj/work')

def subset(a,ids):
    indexes={int(row):i for i,row in enumerate(a['row_ids'])}; chosen=[indexes[int(x)] for x in ids]
    offsets=[0];parts=[]
    for i in chosen:
        parts.extend(a['input_ids'][a['offsets'][i]:a['offsets'][i+1]]);offsets.append(len(parts))
    return {'input_ids':np.asarray(parts,dtype=np.int32),'offsets':np.asarray(offsets,dtype=np.int64),
            'labels':a['labels'][chosen],'row_ids':a['row_ids'][chosen],'truncated':a['truncated'][chosen]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sst-test',type=Path,default=WORK/'sst_original_test.txt')
    parser.add_argument('--imdb-source',type=Path,default=WORK/'imdb_test')
    args=parser.parse_args()
    manifest,frozen=base.load_frozen();sample=frozen['yelp_512']['row_ids']
    y64=subset(frozen['yelp_64'],sample);y512=subset(frozen['yelp_512'],sample)
    if not np.array_equal(y64['labels'],y512['labels']):raise ValueError('Yelp labels differ')
    src=base.previous.load_sources(args.imdb_source,args.sst_test)['original_sst']
    tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'experiments/01_cpu_selection/data/tokenizer'),local_files_only=True)
    sst=prep.pack(tokenizer,src['texts'],src['labels'],src['ids'],[True]*len(src['ids']),[False]*len(src['ids']),64)
    datasets={'sst':sst,'yelp64':y64,'yelp512':y512}
    device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if not device:raise ValueError('GPU required')
    for seed in (1103,1201,1301,1401,1501):
        for name in ('long_random','cluster_random','cluster_center'):
            runid=f'{name}__ss{seed}__ts{seed}';run=OUT/'runs'/runid;info=json.loads((run/'metrics.json').read_text())
            ckpt=ROOT/'outputs/kmeans_comparison/checkpoints'/runid/Path(info['best_checkpoint']).name
            weight_hash=base.previous.file_hash(ckpt/'model.safetensors')
            target=OUT/'external'/runid;target.mkdir(parents=True,exist_ok=True)
            meta=target/'metadata.json';pred=target/'predictions.npz'
            if meta.exists():
                prior=json.loads(meta.read_text())
                if prior['weight_sha256']!=weight_hash or prior['prediction_sha256']!=base.previous.file_hash(pred):raise ValueError('Existing result mismatch')
                continue
            model=AutoModelForSequenceClassification.from_pretrained(str(ckpt),attn_implementation='sdpa').to(device).eval()
            probs={}
            for key,arrays in datasets.items():probs[key]=base.infer(model,arrays,manifest['pad_token_id'],device,16 if key=='yelp512' else 64,False)
            with pred.open('wb') as f:np.savez_compressed(f,**probs)
            summary={key:base.binary_score(arrays['labels'],(probs[key]>=.5).astype(np.uint8),np.ones(len(arrays['labels']),bool)) for key,arrays in datasets.items()}
            saved={'runid':runid,'selection_sha256':info['selection_sha256'],'weight_sha256':weight_hash,'prediction_sha256':base.previous.file_hash(pred),'datasets':{key:prep.digest_arrays(arrays) for key,arrays in datasets.items()},'truncated':{key:int(arrays['truncated'].sum()) for key,arrays in datasets.items()},'scores':summary}
            meta.write_text(json.dumps(saved,indent=2)+'\n');del model
            if device=='mps':torch.mps.empty_cache()
            print('Evaluated',runid,flush=True)
if __name__=='__main__':main()
