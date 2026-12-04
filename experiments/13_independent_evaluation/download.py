"""Fetch pinned public inputs; do not execute remote dataset code."""
import argparse
import importlib.util
from pathlib import Path
import urllib.request

from huggingface_hub import hf_hub_download
spec=importlib.util.spec_from_file_location('independent_prepare',Path(__file__).resolve().parent/'prepare.py')
prepare=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)

CAD='https://raw.githubusercontent.com/acmi-lab/counterfactually-augmented-data/6f232a1d2a11462a30ce08fb4825b734ab30828e/sentiment/'
EXPERT='https://raw.githubusercontent.com/allenai/contrast-sets/e2b87316ba7b30093bc9ffbc340e6550cab79f67/IMDb/data/'
FILES={'cad_orig_test.tsv':CAD+'orig/test.tsv','cad_revised_test.tsv':CAD+'new/test.tsv',
       'cad_test_paired.tsv':CAD+'combined/paired/test_paired.tsv',
       'contrast_orig_test.tsv':EXPERT+'test_original.tsv','contrast_edit_test.tsv':EXPERT+'test_contrast.tsv'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sources',type=Path,required=True)
    args=p.parse_args()
    args.sources.mkdir(parents=True,exist_ok=True)
    for name,url in FILES.items():
        path=args.sources/name
        if path.exists():
            if prepare.sha(path)!=prepare.SOURCE_SHA[name]:raise ValueError(f'Existing source checksum mismatch: {name}')
        else:
            tmp=path.with_suffix(path.suffix+'.part')
            urllib.request.urlretrieve(url,tmp)
            if prepare.sha(tmp)!=prepare.SOURCE_SHA[name]:raise ValueError(f'Download checksum mismatch: {name}')
            tmp.replace(path)
        print('Source verified:',path)
    yelp=Path(hf_hub_download('fancyzhx/yelp_polarity','plain_text/test-00000-of-00001.parquet',
                              repo_type='dataset',revision='bbf1c97a1f0cf005e5aded43839fd814654a1557'))
    if prepare.sha(yelp)!=prepare.YELP_SHA:raise ValueError('Yelp checksum mismatch')
    print('Yelp parquet:',yelp)

if __name__=='__main__':main()
