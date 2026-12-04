"""Reconstruct independent document/sentence pairs and evaluate saved models."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import unicodedata
import zipfile

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/multiemo_pairs'
CACHE = REPO / 'outputs/multiemo_pairs'
SOURCE_SHA = '35aa483b5d5a60b833c6f32c443eb14d5fb4cdc5bd861a7126760cd1aba1b045'
spec = importlib.util.spec_from_file_location('independent_evaluation', REPO/'experiments/13_independent_evaluation/evaluate.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
prep = base.study_prepare


def normalized(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).lower().strip()


def read_lines(archive, level, split, lang):
    name = f'multiemo2/all.{level}.{split}.{lang}.txt'
    lines = archive.read(name).decode('utf8').splitlines()
    rows = []
    for line in lines:
        text, label = line.rsplit(' __label__', 1)
        rows.append((text.strip(), label))
    return rows


def choose(parent, candidates):
    return min(candidates, key=lambda x: hashlib.sha256(f'{parent}:{x[0]}:{x[1]}'.encode()).hexdigest())


def prepare(path):
    if prep.sha(path) != SOURCE_SHA:
        raise ValueError('Unexpected archive checksum')
    z = zipfile.ZipFile(path)
    dp, de = (read_lines(z, 'text', 'test', lang) for lang in ('pl', 'en'))
    if len(dp) != 820 or [x[1] for x in dp] != [x[1] for x in de]:
        raise ValueError('Document translations do not match')
    full = [normalized(x[0]) for x in dp]
    eng = [normalized(x[0]) for x in de]
    candidates = {}
    for split in ('train', 'dev', 'test'):
        sp, se = (read_lines(z, 'sentence', split, lang) for lang in ('pl', 'en'))
        if len(sp) != len(se) or [x[1] for x in sp] != [x[1] for x in se]:
            raise ValueError('Sentence translations do not match')
        for j, ((polish, label), (english, _)) in enumerate(zip(sp, se)):
            needle = normalized(polish)
            if label not in ('z_minus_m', 'z_plus_m') or len(needle) < 12:
                continue
            hits = [i for i, doc in enumerate(full) if needle in doc]
            if len(hits) != 1:
                continue
            i = hits[0]
            if dp[i][1] not in ('meta_minus_m', 'meta_plus_m') or normalized(english) not in eng[i]:
                continue
            kind = 'same' if label[2:] == dp[i][1][5:] else 'opposite'
            candidates.setdefault(i, {}).setdefault(kind, []).append((split, j, english, label))
    # If source duplicates a review, a sentence may not identify a unique parent: hits above excludes it.
    pairs = []
    for parent in sorted(candidates):
        options = candidates[parent]
        if 'opposite' not in options:
            continue
        row = {'parent': parent, 'parent_label': int(dp[parent][1] == 'meta_plus_m')}
        for kind in ('opposite', 'same'):
            if kind in options:
                split, idx, _, label = choose(parent, options[kind])
                row[kind] = {'split': split, 'row': idx, 'label': int(label == 'z_plus_m')}
        pairs.append(row)
    if not pairs:
        raise ValueError('No matching pairs')
    ids = [p['parent'] for p in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicated parents')
    # Exact reconstructed input identity, selections and overlap with prior training/validation are frozen.
    reference = prep.reference_sets()
    sentences = {(split, lang): read_lines(z, 'sentence', split, lang) for split in ('train','dev','test') for lang in ('en',)}
    tokenizer = AutoTokenizer.from_pretrained(str(REPO/'experiments/01_cpu_selection/data/tokenizer'), local_files_only=True)
    if tokenizer.padding_side != 'right' or tokenizer.model_input_names != ['input_ids', 'attention_mask']:
        raise ValueError('Unexpected tokenizer')
    CACHE.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'archive_sha256': SOURCE_SHA, 'parents': pairs, 'pad_token_id': tokenizer.pad_token_id,
                'training_hashes': reference['training_hashes'], 'group_validation_hashes': reference['group_validation_hashes'],
                'datasets': {}, 'classes': dict(Counter(str(p['parent_label']) for p in pairs))}
    for kind in ('opposite', 'same'):
        texts, labels, rowids, clean = [], [], [], []
        for row in pairs:
            if kind not in row:
                continue
            s = row[kind]; parent = row['parent']
            review = de[parent][0]; sentence = sentences[(s['split'], 'en')][s['row']][0]
            if normalized(sentence) not in normalized(review):
                raise ValueError('Broken English substring linkage')
            flag = not any(prep.text_overlap(t, reference['exact'], reference['grams']) for t in (review,sentence))
            texts.extend([review,sentence]); labels.extend([row['parent_label'],s['label']]); rowids.extend([parent,parent]); clean.extend([flag,flag])
        if kind == 'opposite' and not all(labels[i] != labels[i+1] for i in range(0,len(labels),2)):
            raise ValueError('Opposite labels did not flip')
        if kind == 'same' and not all(labels[i] == labels[i+1] for i in range(0,len(labels),2)):
            raise ValueError('Matching labels differ')
        for limit in (64,512):
            name = f'{kind}_{limit}'
            arrays = prep.pack(tokenizer, texts, labels, rowids, clean, [False]*len(texts), limit, pairs=True)
            target = CACHE/(name+'.npz')
            with target.open('wb') as f: np.savez_compressed(f, **arrays)
            manifest['datasets'][name] = {'array_sha256': prep.digest_arrays(arrays), 'rows': len(labels),
                'truncated_rows': int(arrays['truncated'].sum()), 'clean_pairs': int(arrays['clean'][::2].sum()),
                'visible_pairs': int(arrays['pair_visible'].sum())}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Parents:',len(pairs),'matched both:',sum('same' in p for p in pairs),'classes:',manifest['classes'],flush=True)
    print(json.dumps(manifest['datasets'],indent=2),flush=True)


def load():
    manifest=json.loads((OUT/'manifest.json').read_text()); datasets={}
    for name, info in manifest['datasets'].items():
        with np.load(CACHE/(name+'.npz'),allow_pickle=False) as f: arr={k:f[k] for k in f.files}
        if prep.digest_arrays(arr)!=info['array_sha256']:
            raise ValueError('Frozen input mismatch: '+name)
        datasets[name]=arr
    runs=base.jobs()
    if [r['selection_sha256'] for r in runs if r['regime']=='dose'] != manifest['training_hashes']:
        raise ValueError('Training selections changed')
    group_hashes=[json.loads((REPO/'results/tree_validation/selections'/f'group_val__s{seed}.json').read_text())['sha256'] for seed in base.SEEDS[:3]]
    if group_hashes != manifest['group_validation_hashes']:
        raise ValueError('Validation selections changed')
    return manifest,datasets,runs


def run():
    manifest,data,jobs=load()
    device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if not device:raise ValueError('CUDA or MPS required')
    for job in jobs:
        weights=base.previous.file_hash(job['checkpoint']/'model.safetensors')
        if weights != job['expected_weight_sha256']:raise ValueError('Checkpoint mismatch')
        key=f"{job['regime']}_{job['dose']}__s{job['seed']}"; directory=OUT/'runs'/key
        directory.mkdir(parents=True,exist_ok=True); dst=directory/'predictions.npz'; meta=directory/'metadata.json'
        if meta.exists():
            info=json.loads(meta.read_text())
            if not dst.exists() or info['checkpoint_sha256']!=weights or info['prediction_sha256']!=base.previous.file_hash(dst):
                raise ValueError('Saved run mismatch')
            continue
        model=AutoModelForSequenceClassification.from_pretrained(str(job['checkpoint']),attn_implementation='sdpa').to(device).eval()
        predictions={}
        for name,arrays in data.items():
            prob=base.infer(model,arrays,manifest['pad_token_id'],device,16 if name.endswith('512') else 64,False)
            predictions[name]=prob
        tmp=dst.with_suffix('.npz.tmp')
        with tmp.open('wb') as f: np.savez_compressed(f,**predictions)
        tmp.replace(dst)
        info={'regime':job['regime'],'dose':job['dose'],'seed':job['seed'],'checkpoint_sha256':weights,
              'selection_sha256':job['selection_sha256'],'prediction_sha256':base.previous.file_hash(dst),
              'datasets':{n:m['array_sha256'] for n,m in manifest['datasets'].items()},'device':device}
        meta.write_text(json.dumps(info,indent=2)+'\n')
        del model
        if device=='mps':torch.mps.empty_cache()
        print('Completed',key,flush=True)


def analyze():
    manifest,data,jobs=load(); values={}; matched={p['parent'] for p in manifest['parents'] if 'same' in p}
    for job in jobs:
        key=(job['regime'],job['dose'],job['seed']); name=f'{key[0]}_{key[1]}__s{key[2]}'
        directory=OUT/'runs'/name; info=json.loads((directory/'metadata.json').read_text()); dst=directory/'predictions.npz'
        if (base.previous.file_hash(dst)!=info['prediction_sha256'] or info['checkpoint_sha256']!=job['expected_weight_sha256'] or
            info['selection_sha256']!=job['selection_sha256'] or info['datasets']!={n:m['array_sha256'] for n,m in manifest['datasets'].items()}):
            raise ValueError('Run provenance mismatch')
        with np.load(dst,allow_pickle=False) as f: probs={k:f[k] for k in f.files}
        values[key]={}
        for dataset, arr in data.items():
            prob=probs[dataset]
            if len(prob)!=len(arr['labels']) or np.any(~np.isfinite(prob)) or np.any((prob<0)|(prob>1)):
                raise ValueError('Bad probabilities')
            pred=(prob>=.5).astype(np.uint8)
            groups={'all':np.ones(len(pred)//2,dtype=bool),'clean':arr['clean'][::2],
                    'matched':np.array([int(v) in matched for v in arr['row_ids'][::2]])}
            values[key][dataset]={g:base.pair_score(arr['labels'],pred,m) for g,m in groups.items()}
    lines=['# MultiEmo: независимо размеченные отзыв и предложение','',
           'Поисковая проверка после серии 13, без переобучения. Английские тексты автоматически переведены с польского; метки английского перевода отдельно людьми не проверялись. Подробности — `experiments/14_multiemo_pairs/PROTOCOL.md`.','',
           f"Контрастных родителей: {len(manifest['parents'])}; из них с неконтрастным предложением: {len(matched)}. Метки родителей: {manifest['classes']} (0 — отрицательная, 1 — положительная). Отобран один пример каждого типа на родителя.", '']
    summary={}
    for kind,group,title in [('opposite','all','Все контрастные родители'),('opposite','matched','Контрастные на общих родителях'),('same','all','Неконтрастные на общих родителях')]:
        for limit in (512,64):
            dataset=f'{kind}_{limit}'; lines += [f'## {title}, до {limit} токенов','', '| Проверка эпохи | Пар в обучении | Родитель accuracy / F1, % | Предложение accuracy / F1, % | Оба верны ± SD, % |', '|---|---:|---:|---:|---:|']
            summary[dataset+'_'+group]={}
            for regime,seeds,doses in [('dose',base.SEEDS,(0,62,111)),('tree',base.SEEDS[:3],(0,111))]:
                s=summary[dataset+'_'+group].setdefault(regime,{})
                for dose in doses:
                    scores=[values[(regime,dose,seed)][dataset][group] for seed in seeds]
                    both=[100*x['both_correct'] for x in scores]
                    s[str(dose)]={'n':scores[0]['n'],'both':both,'scores':scores}
                    lines.append(f"| {'Стандартная val' if regime=='dose' else 'Val по деревьям'} | {dose} | {100*statistics.mean(x['original_accuracy'] for x in scores):.2f} / {100*statistics.mean(x['original_macro_f1'] for x in scores):.2f} | {100*statistics.mean(x['revised_accuracy'] for x in scores):.2f} / {100*statistics.mean(x['revised_macro_f1'] for x in scores):.2f} | {statistics.mean(both):.2f} ± {statistics.stdev(both):.2f} |")
                diff=[a-b for a,b in zip(s['111']['both'],s['0']['both'])]
                s['delta_111_minus_0']=diff
            lines.append('')
            for regime in ('dose','tree'):
                diff=summary[dataset+'_'+group][regime]['delta_111_minus_0']
                lines.append(f"- {'Стандартная val' if regime=='dose' else 'Val по деревьям'}: 111−0 по seed "+' / '.join(f'{x:+.2f}' for x in diff)+f'; среднее {statistics.mean(diff):+.2f} п.п.')
            dose_summary=summary[dataset+'_'+group]['dose']
            diff62=[a-b for a,b in zip(dose_summary['62']['both'],dose_summary['0']['both'])]
            dose_summary['delta_62_minus_0']=diff62
            lines.append('- Стандартная val: 62−0 по seed '+ ' / '.join(f'{x:+.2f}' for x in diff62)+f'; среднее {statistics.mean(diff62):+.2f} п.п.')
            arr=data[dataset]
            selected=np.array([int(x) in matched for x in arr['row_ids'][::2]]) if group=='matched' else np.ones(len(arr['row_ids'])//2,dtype=bool)
            truncated=int(arr['truncated'].reshape(-1,2)[selected].sum())
            clean=int(arr['clean'][::2][selected].sum())
            lines += [f'- Пар: {int(selected.sum())}; обрезанных входов: {truncated}; чистых по пересечениям с обучением и внутренней val: {clean}.','']
    lines += ['## Ограничения','', 'Пары взяты из переводов польских отзывов; метки англоязычных строк отдельно не проверялись. Документы с противоположной меткой предложения могут быть неоднозначными, поскольку метки исходника описывают полностью однополярные тексты. Классы несбалансированы, выборка невелика, модели обучались на одном наборе пар. Это дополнительное исследование после просмотра серии 13; обобщать результат на новые случайные выборки пар или считать его независимым подтверждением без повторения нельзя. Предобучение модели на этих публичных данных не исключено.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);p.add_argument('--archive',type=Path)
    args=p.parse_args()
    if args.action=='prepare':
        if not args.archive:p.error('--archive is required')
        prepare(args.archive)
    elif args.action=='run':run()
    else:analyze()
