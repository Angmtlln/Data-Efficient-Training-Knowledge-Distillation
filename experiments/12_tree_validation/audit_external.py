"""Freeze external masks against training and both checkpoint-validation datasets."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/tree_validation'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
import evaluate as previous
from audit_external import words, grams


def load_sources(args):
    external=previous.load_sources(args.imdb_source,args.sst_test)
    data,meta=old.read_data()
    external['glue']={'ids':data['test']['orig_idx'],'texts':data['test']['sentence'],
                      'labels':data['test']['label'],'data_sha256':meta['splits']['test']['sha256']}
    return external,data,meta


def clean_indices(mask):
    excluded=set(mask['excluded_indices'])
    if len(excluded)!=len(mask['excluded_indices']) or any(i<0 or i>=mask['n'] for i in excluded):
        raise ValueError('Invalid external exclusion mask')
    return [i for i in range(mask['n']) if i not in excluded]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sst-test',type=Path,required=True)
    p.add_argument('--imdb-source',type=Path,required=True)
    args=p.parse_args()
    sources,data,meta=load_sources(args)
    union=set(); train_sha=[]; val_sha=[]
    for seed in (1103,1201,1301):
        group=json.loads((OUT/'selections'/f'group_val__s{seed}.json').read_text())
        sha=group.pop('sha256')
        if old.digest(group)!=sha or group['pool_sha256']!=meta['splits']['pool']['sha256']:
            raise ValueError('Group validation checksum mismatch')
        val_sha.append(sha)
        union.update(group['indices'])
        for dose in (0,111):
            sel=json.loads((REPO/'results/contrast_dose/selections'/f'{dose}__s{seed}.json').read_text())
            checksum=sel.pop('sha256')
            if old.digest(sel)!=checksum or group['training_selection_sha256'][str(dose)]!=checksum:
                raise ValueError('Training selection checksum mismatch')
            train_sha.append(checksum)
            union.update(sel['indices'])
    texts=[data['pool'][i]['sentence'] for i in union]+data['val']['sentence']
    exact={' '.join(words(t)) for t in texts}
    ngrams=set()
    for text in texts: ngrams.update(grams(text))
    masks={}
    for name,source in sources.items():
        excluded=[i for i,t in enumerate(source['texts']) if ' '.join(words(t)) in exact or bool(grams(t)&ngrams)]
        masks[name]={'data_sha256':source['data_sha256'],'n':len(source['ids']),'excluded_indices':excluded}
    result={'training_selection_sha256':train_sha,'group_validation_sha256':val_sha,
            'original_validation_sha256':meta['splits']['val']['sha256'],'union_pool_rows':len(union),'masks':masks,
            'note':'Both old and new validation samples included; exact word sequence and shared 8-grams are incomplete proxies for overlap.'}
    (OUT/'external_overlap.json').write_text(json.dumps(result,indent=2)+'\n')
    print({name:{'n':r['n'],'excluded':len(r['excluded_indices'])} for name,r in masks.items()})

if __name__=='__main__': main()
