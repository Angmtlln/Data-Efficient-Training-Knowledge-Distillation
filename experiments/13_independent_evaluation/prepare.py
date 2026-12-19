"""Freeze source identities, tokenized inputs and overlap masks before inference."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/independent_evaluation'
CACHE=REPO/'outputs/independent_evaluation/frozen'
sys.path.insert(0,str(REPO/'experiments/09_contrast_polarity'))
import prepare as old
import evaluate as previous
from audit_external import words,grams

SOURCE_SHA={
 'cad_orig_test.tsv':'35e8fab251220685ae47f95ef86bad1fd7fa0017a6ce4afe803ab18a71ff61ff',
 'cad_revised_test.tsv':'28d32ca405131d87ef095109cc1764d6e917a3df63584b2f16e9465020b7f29d',
 'cad_test_paired.tsv':'9534b20850205c59015b313983cae7afb31c54c04ffcbd19cea7f1bce5011275',
 'contrast_orig_test.tsv':'9dc78ddeb5cb6ff6060d24df33a83b6d29f9828994f4b1a5e0086f7e774713bd',
 'contrast_edit_test.tsv':'3bcb3bd41218b6a5d7bef7fe020a243919f3df0f12f55291b25ef8bbdbe04173',
}
YELP_SHA='43f89639c05b9a91634c8c972979e074942f59df15f6369ccb81a7f402af1a25'
SEEDS=(1103,1201,1301,1401,1501)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while True:
            b=f.read(8*1024*1024)
            if not b:break
            h.update(b)
    return h.hexdigest()


def digest_arrays(arrays):
    h=hashlib.sha256()
    for name in sorted(arrays):
        a=np.ascontiguousarray(arrays[name])
        h.update(name.encode()+b'\0'+a.dtype.str.encode()+b'\0')
        h.update(np.asarray(a.shape,dtype='<i8').tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def clean_text(t):
    return ' '.join(re.sub(r'<br\s*/?>',' ',html.unescape(str(t)),flags=re.I).split())


def alignment_key(label,text):
    return str(label),re.sub('["“”]','',clean_text(text))


def load_pairs(source):
    frames={name:pd.read_csv(source/name,sep='\t',keep_default_na=False) for name in SOURCE_SHA}
    q=frames['cad_test_paired.tsv'];co=frames['contrast_orig_test.tsv'];ce=frames['contrast_edit_test.tsv']
    if len(q)!=976 or len(co)!=488 or len(ce)!=488:raise ValueError('Unexpected pair count')
    if set(q.columns)!={'Sentiment','Text','batch_id'}:raise ValueError('Unexpected CAD schema')
    qa=q.iloc[::2].reset_index(drop=True);qb=q.iloc[1::2].reset_index(drop=True)
    if not np.array_equal(qa.batch_id.to_numpy(),qb.batch_id.to_numpy()) or qa.batch_id.nunique()!=488:
        raise ValueError('Invalid CAD batch pairing')
    for first,file in [(qa,'cad_orig_test.tsv'),(qb,'cad_revised_test.tsv')]:
        actual=Counter(alignment_key(r.Sentiment,r.Text) for r in first.itertuples())
        target=Counter(alignment_key(r.Sentiment,r.Text) for r in frames[file].itertuples())
        if actual!=target:raise ValueError('CAD paired files do not align')
    mapping={'Negative':0,'Positive':1}
    result={}
    for name,a,b,ids in [('cad',qa,qb,qa.batch_id.to_numpy()),('expert',co,ce,np.arange(488))]:
        if not set(a.Sentiment).issubset(mapping) or not set(b.Sentiment).issubset(mapping):
            raise ValueError('Unknown sentiment label')
        originals=[clean_text(t) for t in a.Text];edited=[clean_text(t) for t in b.Text]
        labels=np.column_stack(([mapping[x] for x in a.Sentiment],[mapping[x] for x in b.Sentiment])).astype(np.uint8)
        if np.any(labels[:,0]==labels[:,1]):raise ValueError('Pair did not change label')
        # Pairing is specified by the source; this is a format sanity check, not a semantic label check.
        import difflib
        ratios=[difflib.SequenceMatcher(None,x,y,autojunk=False).ratio() for x,y in zip(originals,edited)]
        if name=='expert' and min(ratios)<.65:raise ValueError('Unexpectedly dissimilar row-aligned expert pair')
        result[name]={'original':originals,'edited':edited,'labels':labels,'pair_ids':np.asarray(ids,dtype=np.int64),
                      'min_character_similarity':min(ratios),'identical_text_pairs':sum(x==y for x,y in zip(originals,edited))}
    anchors_cad={alignment_key('x',t)[1] for t in result['cad']['original']}
    anchors_expert={alignment_key('x',t)[1] for t in result['expert']['original']}
    return result,len(anchors_cad & anchors_expert)


def reference_sets():
    data,meta=old.read_data()
    pool=data['pool']['sentence']; indices=set(); checksums=[]
    for seed in SEEDS:
        for dose in (0,62,111):
            item=json.loads((REPO/'results/contrast_dose/selections'/f'{dose}__s{seed}.json').read_text())
            checksum=item.pop('sha256')
            if old.digest(item)!=checksum or item['pool_sha256']!=meta['splits']['pool']['sha256']:
                raise ValueError('Training selection checksum mismatch')
            checksums.append(checksum);indices.update(item['indices'])
    group_hashes=[]
    for seed in SEEDS[:3]:
        group=json.loads((REPO/'results/tree_validation/selections'/f'group_val__s{seed}.json').read_text())
        checksum=group.pop('sha256')
        if old.digest(group)!=checksum or group['pool_sha256']!=meta['splits']['pool']['sha256']:
            raise ValueError('Tree validation checksum mismatch')
        group_hashes.append(checksum);indices.update(group['indices'])
    texts=[pool[i] for i in sorted(indices)]+data['val']['sentence']
    exact=set();allgrams=set()
    for text in texts:
        exact.add(' '.join(words(text)));allgrams.update(grams(text))
    return {'exact':exact,'grams':allgrams,'training_hashes':checksums,'group_validation_hashes':group_hashes,
            'old_val_sha256':meta['splits']['val']['sha256'],'union_pool_rows':len(indices)}


def text_overlap(text,exact,allgrams):
    return ' '.join(words(text)) in exact or bool(grams(text) & allgrams)


def pack(tokenizer,texts,labels,row_ids,clean,prior,limit,pairs=False):
    tokens=[];offsets=[0];truncated=[]
    for start in range(0,len(texts),256):
        batch=texts[start:start+256]
        full=tokenizer(batch,truncation=False,verbose=False)['input_ids']
        clipped=tokenizer(batch,truncation=True,max_length=limit)['input_ids']
        for before,after in zip(full,clipped):
            truncated.append(len(before)>limit)
            tokens.extend(after);offsets.append(len(tokens))
    arrays={'input_ids':np.asarray(tokens,dtype=np.int32),'offsets':np.asarray(offsets,dtype=np.int64),
            'labels':np.asarray(labels,dtype=np.uint8),'row_ids':np.asarray(row_ids,dtype=np.int64),
            'clean':np.asarray(clean,dtype=np.bool_),'prior_imdb_overlap':np.asarray(prior,dtype=np.bool_),
            'truncated':np.asarray(truncated,dtype=np.bool_)}
    if pairs:
        if len(texts)%2:raise ValueError('Odd number of pair rows')
        different=[]
        for i in range(0,len(texts),2):
            a=arrays['input_ids'][offsets[i]:offsets[i+1]]
            b=arrays['input_ids'][offsets[i+1]:offsets[i+2]]
            different.append(not np.array_equal(a,b))
        arrays['pair_visible']=np.asarray(different,dtype=np.bool_)
    return arrays


def save(name,arrays):
    path=CACHE/f'{name}.npz';tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)
    return {'array_sha256':digest_arrays(arrays),'file_sha256':sha(path),'rows':len(arrays['labels']),
            'clean_rows':int(arrays['clean'].sum()),'truncated_rows':int(arrays['truncated'].sum()),
            'prior_imdb_overlap_rows':int(arrays['prior_imdb_overlap'].sum()),
            'visible_pairs':int(arrays['pair_visible'].sum()) if 'pair_visible' in arrays else None}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--yelp-test',type=Path,required=True)
    p.add_argument('--imdb-source',type=Path,required=True)
    p.add_argument('--sst-test',type=Path,required=True)
    args=p.parse_args()
    for name,expected in SOURCE_SHA.items():
        if sha(args.sources/name)!=expected:raise ValueError(f'Source checksum mismatch: {name}')
    if sha(args.yelp_test)!=YELP_SHA:raise ValueError('Yelp parquet checksum mismatch')
    pairs,common_anchors=load_pairs(args.sources)
    yelp=pd.read_parquet(args.yelp_test)
    if len(yelp)!=38000 or Counter(yelp.label)!={0:19000,1:19000}:raise ValueError('Unexpected Yelp distribution')
    if yelp.text.isna().any():raise ValueError('Missing Yelp text')
    yelp_texts=[clean_text(t) for t in yelp.text]
    rng=np.random.default_rng(271828)
    sample=np.sort(np.concatenate([rng.choice(np.flatnonzero(yelp.label.to_numpy()==label),1000,replace=False) for label in (0,1)])).astype(np.int64)
    reference=reference_sets()
    prior_source=previous.load_sources(args.imdb_source,args.sst_test)['imdb']
    prior=prior_source['texts']
    prior_exact={' '.join(words(t)) for t in prior};prior_grams=set()
    for text in prior:prior_grams.update(grams(text))
    tokenizer=AutoTokenizer.from_pretrained(str(REPO/'experiments/01_cpu_selection/data/tokenizer'),local_files_only=True)
    if tokenizer.padding_side!='right' or tokenizer.model_input_names!=['input_ids','attention_mask']:
        raise ValueError('Unexpected tokenizer behavior')
    CACHE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    metadata={'sources':{**SOURCE_SHA,'yelp_test.parquet':YELP_SHA},'cad_commit':'6f232a1d2a11462a30ce08fb4825b734ab30828e',
              'expert_commit':'e2b87316ba7b30093bc9ffbc340e6550cab79f67','yelp_revision':'bbf1c97a1f0cf005e5aded43839fd814654a1557',
              'same_anchor_texts_after_quote_normalization':common_anchors,'training_hashes':reference['training_hashes'],
              'group_validation_hashes':reference['group_validation_hashes'],'old_val_sha256':reference['old_val_sha256'],
              'prior_imdb_sha256':prior_source['data_sha256'],
              'pad_token_id':tokenizer.pad_token_id,'yelp_sample_seed':271828,'datasets':{},'pair_diagnostics':{}}
    for name,group in pairs.items():
        texts=[];labels=[];ids=[];mask=[];overlap=[]
        for i,(a,b) in enumerate(zip(group['original'],group['edited'])):
            bad=any(text_overlap(t,reference['exact'],reference['grams']) for t in (a,b))
            prior_bad=any(text_overlap(t,prior_exact,prior_grams) for t in (a,b))
            texts.extend([a,b]);labels.extend(group['labels'][i].tolist());ids.extend([int(group['pair_ids'][i])]*2)
            mask.extend([not bad]*2);overlap.extend([prior_bad]*2)
        metadata['pair_diagnostics'][name]={'pairs':len(group['original']),'identical_full_text_pairs':group['identical_text_pairs'],
                                             'minimum_character_similarity':group['min_character_similarity'],
                                             'clean_pairs':sum(mask)//2,'prior_imdb_overlap_pairs':sum(overlap)//2}
        for limit in (64,512):
            dataset=f'{name}_{limit}'
            arrays=pack(tokenizer,texts,labels,ids,mask,overlap,limit,pairs=True)
            metadata['datasets'][dataset]=save(dataset,arrays)
            print('Frozen',dataset,metadata['datasets'][dataset],flush=True)
    yelp_clean=[not text_overlap(t,reference['exact'],reference['grams']) for t in yelp_texts]
    yelp_prior=[text_overlap(t,prior_exact,prior_grams) for t in yelp_texts]
    for limit,ids in [(64,np.arange(len(yelp_texts))),(512,sample)]:
        name=f'yelp_{limit}'
        arrays=pack(tokenizer,[yelp_texts[i] for i in ids],yelp.label.to_numpy()[ids],ids,
                    [yelp_clean[i] for i in ids],[yelp_prior[i] for i in ids],limit)
        metadata['datasets'][name]=save(name,arrays)
        print('Frozen',name,metadata['datasets'][name],flush=True)
    sample_values=sample.tolist()
    sample_hash=old.digest(sample_values)
    chunks=[', '.join(map(str,sample_values[i:i+40])) for i in range(0,len(sample_values),40)]
    sample_file='{\n  "seed": 271828,\n  "sha256": '+json.dumps(sample_hash)+',\n  "indices": [\n    '+',\n    '.join(chunks)+'\n  ]\n}\n'
    (OUT/'yelp_sample_indices.json').write_text(sample_file)
    metadata['yelp_sample_indices_sha256']=sample_hash
    (OUT/'manifest.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    print('Same normalized CAD/expert anchors:',common_anchors,flush=True)

if __name__=='__main__':main()
