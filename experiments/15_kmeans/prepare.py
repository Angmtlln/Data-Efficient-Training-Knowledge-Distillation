"""Prepare disjoint validation, embeddings, matched selection strata and clusters."""
from collections import defaultdict, Counter
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.random_projection import GaussianRandomProjection
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer, AutoModel

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/09_contrast_polarity'))
import prepare as old
from audit_external import grams
OUT=ROOT/'results/kmeans_comparison'
CACHE=ROOT/'outputs/kmeans_comparison'
SEEDS=(1103,1201,1301,1401,1501)
MODEL='sentence-transformers/paraphrase-MiniLM-L3-v2'
REV='4ca70771034acceecb2e72475f72050fcdde4ddc'

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def main():
    started=time.time();CACHE.mkdir(parents=True,exist_ok=True);data,meta=old.read_data();pool=data['pool'];texts=pool['sentence'];labels=np.asarray(pool['label'])
    keys=[(old.norm(t),int(y)) for t,y in zip(texts,labels)]; lookup=defaultdict(list)
    for i,k in enumerate(keys):lookup[k].append(i)
    source=old.HERE/'inputs/sst_train.parquet'
    if old.sha(source)!=old.TREE_SHA256:raise ValueError('Tree source mismatch')
    mapping=defaultdict(set); roots=set()
    for tree_id,tree in enumerate(pd.read_parquet(source)['ptb_tree']):
        root,nodes=old.parse_tree(tree)
        for score,words in nodes:
            if score!=2:
                key=(old.norm(' '.join(words)),int(score>2))
                if key in lookup:mapping[key].add(tree_id)
        score,words=root
        if score!=2:
            ids=lookup.get((old.norm(' '.join(words)),int(score>2)),[])
            if ids:roots.add(min(ids))
    # Reserve trees by fixed random ordering, before any target selection or prediction.
    unique_ids=sorted({next(iter(v)) for v in mapping.values() if len(v)==1})
    rng=np.random.default_rng(20261128); rng.shuffle(unique_ids)
    held=set(); counts=Counter(); valid=[]
    by_tree=defaultdict(list)
    for i,k in enumerate(keys):
        ids=mapping.get(k,set())
        if len(ids)==1:by_tree[next(iter(ids))].append(i)
    quota=Counter(map(int,data['val']['label']))
    for tree in unique_ids:
        held.add(tree)
        for i in by_tree[tree]:valid.append(i);counts[int(labels[i])]+=1
        if all(counts[k]>=quota[k]+300 for k in quota):break
    selected=[]
    for label,q in quota.items():
        group=[i for i in valid if labels[i]==label]
        selected.extend(map(int,rng.choice(group,q,replace=False)))
    selected.sort(); valgrams=set();valexact=set()
    for i in selected:valgrams.update(grams(texts[i]));valexact.add(old.norm(texts[i]))
    lengths=np.array([len(t.split()) for t in texts]); candidates=[]
    for i,k in enumerate(keys):
        trees=mapping.get(k,set())
        if lengths[i]>=8 and trees and not trees.intersection(held) and old.norm(texts[i]) not in valexact and not (grams(texts[i])&valgrams):candidates.append(i)
    candidates=np.array(candidates,dtype=np.int64)
    if len(candidates)<6534:raise ValueError(f'Only {len(candidates)} eligible')
    print('held trees',len(held),'validation',len(selected),'candidates',len(candidates),'roots',sum(i in roots for i in candidates),flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    model=AutoModel.from_pretrained(MODEL,revision=REV,local_files_only=True).eval()
    device='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    model=model.to(device); batches=[]
    with torch.inference_mode():
        for begin in range(0,len(candidates),96):
            ids=candidates[begin:begin+96];x=tok([texts[i] for i in ids],padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
            h=model(**x).last_hidden_state;mask=x['attention_mask'].unsqueeze(-1);vec=((h*mask).sum(1)/mask.sum(1)).cpu().numpy();batches.append(vec)
            if begin%4800==0:print('Embedding',begin,'/',len(candidates),flush=True)
    matrix=GaussianRandomProjection(n_components=32,random_state=42).fit_transform(normalize(np.concatenate(batches))).astype(np.float32)
    np.savez_compressed(CACHE/'vectors.npz',indices=candidates,vectors=matrix)
    groups=defaultdict(list)
    for j,i in enumerate(candidates):
        length=int(lengths[i]);bin_id=0 if length<12 else 1 if length<18 else 2
        groups[(int(labels[i]),int(i in roots),bin_id)].append(j)
    raw={k:6534*len(v)/len(candidates) for k,v in groups.items()}; quotas={k:int(v) for k,v in raw.items()}
    for k in sorted(groups,key=lambda k:-(raw[k]-quotas[k]))[:6534-sum(quotas.values())]:quotas[k]+=1
    clusters=[];distances=np.zeros(len(candidates),dtype=np.float64)
    with threadpool_limits(limits=2):
        for key,positions in sorted(groups.items()):
            count=quotas[key]
            if not count:continue
            x=matrix[positions]; km=MiniBatchKMeans(n_clusters=count,init='random',n_init=1,max_iter=35,batch_size=max(4096,count),random_state=42)
            assigned=km.fit_predict(x);counts=np.bincount(assigned,minlength=count);empty=list(np.flatnonzero(counts==0))
            d=((x-km.cluster_centers_[assigned])**2).sum(axis=1)
            for i in np.argsort(-d,kind='stable'):
                if not empty:break
                if counts[assigned[i]]>1:counts[assigned[i]]-=1;assigned[i]=empty.pop();counts[assigned[i]]+=1
            means=np.zeros((count,x.shape[1]));np.add.at(means,assigned,x);means/=np.bincount(assigned,minlength=count)[:,None]
            d=((x-means[assigned])**2).sum(axis=1)
            for j,position in enumerate(positions):distances[position]=d[j]
            order=np.argsort(assigned,kind='stable');pieces=np.split(order,np.flatnonzero(np.diff(assigned[order]))+1)
            clusters.extend([[positions[j] for j in part] for part in pieces])
            print('clustered',key,'rows',len(positions),'clusters',count,flush=True)
    if len(clusters)!=6534:raise ValueError('wrong cluster count')
    candidate_trees={t for i in candidates for t in mapping[keys[i]]}
    if candidate_trees & held:raise ValueError('tree overlap')
    selection_hashes={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed); random=[]
        for key,positions in sorted(groups.items()):random.extend(rng.choice(positions,quotas[key],replace=False).tolist())
        random_cluster=[int(rng.choice(c)) for c in clusters];center=[min(c,key=lambda p:(distances[p],p)) for c in clusters]
        hashes={}
        for name,positions in [('long_random',random),('cluster_random',random_cluster),('cluster_center',center)]:
            ids=sorted(map(int,candidates[positions]));obj={'name':name,'selection_seed':seed,'indices':ids,'n':len(ids),'ratio':.1,'pool_sha256':meta['splits']['pool']['sha256'],'provenance':'experiments/15_kmeans/PROTOCOL.md'}
            if len(set(ids))!=6534:raise ValueError('Duplicate indices')
            obj['sha256']=old.digest(obj);hashes[name]=obj['sha256'];save(OUT/'selections'/f'{name}__s{seed}.json',obj)
        val={'selection_seed':seed,'indices':selected,'tree_ids':[next(iter(mapping[keys[i]])) for i in selected],'n':2000,'class_counts':dict(quota),'pool_sha256':meta['splits']['pool']['sha256'],'prior_val_sha256':meta['splits']['val']['sha256'],'source_tree_sha256':old.TREE_SHA256,'training_selection_sha256':hashes,'occupied_tree_sha256':old.digest(sorted(candidate_trees)),'protocol':'experiments/15_kmeans/PROTOCOL.md'}
        val['sha256']=old.digest(val);save(OUT/'selections'/f'validation__s{seed}.json',val);selection_hashes[str(seed)]=hashes
    save(OUT/'selection_audit.json',{'n_candidates':len(candidates),'n_roots':sum(i in roots for i in candidates),'held_trees':len(held),'validation':len(selected),'strata':{str(k):{'candidates':len(v),'quota':quotas[k]} for k,v in groups.items()},'model':MODEL,'revision':REV,'device':device,'selection_hashes':selection_hashes,'seconds':time.time()-started})
    print('Preparation complete',flush=True)

if __name__=='__main__':main()
