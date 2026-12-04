"""Record approximate overlap of evaluation sets with the union of selections."""
import importlib.util
import json
from pathlib import Path
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/kmeans_comparison'
sys.path.insert(0,str(ROOT/'experiments/09_contrast_polarity'))
import prepare
from audit_external import words, grams
spec=importlib.util.spec_from_file_location('independent_prepare',ROOT/'experiments/13_independent_evaluation/prepare.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
import evaluate as previous

def main():
    data,meta=prepare.read_data();ids=set()
    for seed in (1103,1201,1301,1401,1501):
        for name in ('long_random','cluster_random','cluster_center'):
            selection=json.loads((OUT/'selections'/f'{name}__s{seed}.json').read_text());expected=selection.pop('sha256')
            if prepare.digest(selection)!=expected or selection['pool_sha256']!=meta['splits']['pool']['sha256']:raise ValueError('Bad selection')
            ids.update(selection['indices'])
    validation=json.loads((OUT/'selections/validation__s1103.json').read_text())['indices'];ids.update(validation)
    exact=set();ngrams=set()
    for i in sorted(ids):
        text=data['pool'][i]['sentence'];exact.add(' '.join(words(text)));ngrams.update(grams(text))
    work=Path('/Users/abikineev/Documents/Codex/2026-11-19/crj/work')
    sst=previous.load_sources(work/'imdb_test',work/'sst_original_test.txt')['original_sst']
    sample=json.loads((ROOT/'results/independent_evaluation/yelp_sample_indices.json').read_text())['indices']
    yelp=next((work/'hf/hub/datasets--fancyzhx--yelp_polarity/snapshots').glob('*/plain_text/test-00000-of-00001.parquet'))
    if base.sha(yelp)!=base.YELP_SHA:raise ValueError('Yelp hash mismatch')
    frame=pd.read_parquet(yelp); ytexts=[base.clean_text(frame.iloc[i].text) for i in sample]
    result={}
    for name,texts in [('sst',sst['texts']),('yelp',ytexts),('glue',data['test']['sentence'])]:
        exact_hits=[];ngram_hits=[]
        for i,text in enumerate(texts):
            if ' '.join(words(text)) in exact:exact_hits.append(i)
            if grams(text)&ngrams:ngram_hits.append(i)
        result[name]={'rows':len(texts),'exact_indices':exact_hits,'ngram_indices':ngram_hits,'clean_indices':sorted(set(range(len(texts)))-set(exact_hits)-set(ngram_hits))}
    (OUT/'overlap_audit.json').write_text(json.dumps({'reference_rows':len(ids),'datasets':result},indent=2)+'\n')
    print({k:{'exact':len(v['exact_indices']),'ngram':len(v['ngram_indices'])} for k,v in result.items()})
if __name__=='__main__':main()
