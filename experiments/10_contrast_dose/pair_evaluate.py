"""Audit and evaluate dose models on the previously frozen SST pair groups."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'results/contrast_dose'
PAIRS = REPO / 'results/pair_diagnostic'
sys.path.insert(0, str(REPO / 'experiments/09_contrast_polarity'))
import prepare as old
import evaluate as previous
from audit_external import words, grams


def selections():
    ids, hashes = set(), []
    for seed in old.SEEDS:
        for dose in (0,62,111):
            obj = json.loads((OUT/'selections'/f'{dose}__s{seed}.json').read_text())
            checksum = obj.pop('sha256')
            if old.digest(obj) != checksum:
                raise ValueError('Selection checksum mismatch')
            hashes.append(checksum)
            ids.update(obj['indices'])
    return ids, hashes


def sources():
    manifest = json.loads((PAIRS/'manifest.json').read_text())
    result = {}
    for split in ('dev','test'):
        path = PAIRS/f'{split}.json'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['splits'][split]['data_sha256']:
            raise ValueError('Pair diagnostic changed')
        result[split] = json.loads(path.read_text())
    return result


def audit():
    data,_ = old.read_data()
    ids, hashes = selections()
    texts = [data['pool'][i]['sentence'] for i in ids] + data['val']['sentence']
    exact = {' '.join(words(t)) for t in texts}
    ngrams = set()
    for text in texts:
        ngrams.update(grams(text))
    result = {'selection_sha256':hashes, 'union_train_rows':len(ids), 'splits':{}}
    for split, rows in sources().items():
        excluded = [r['tree_id'] for r in rows if any(' '.join(words(r[k])) in exact or bool(grams(r[k]) & ngrams) for k in ('root','opposite','same'))]
        result['splits'][split] = {'data_sha256':hashlib.sha256((PAIRS/f'{split}.json').read_bytes()).hexdigest(),
                                   'excluded_tree_ids':excluded, 'retained':len(rows)-len(excluded)}
    (OUT/'pair_overlap.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['splits'],indent=2))


def evaluate(available=False):
    _, hashes = selections()
    mask = json.loads((OUT/'pair_overlap.json').read_text())
    if mask['selection_sha256'] != hashes:
        raise ValueError('Selection changed after overlap audit')
    data = sources()
    for split, rows in data.items():
        if mask['splits'][split]['data_sha256'] != hashlib.sha256((PAIRS/f'{split}.json').read_bytes()).hexdigest():
            raise ValueError('Data changed after overlap audit')
        excluded = set(mask['splits'][split]['excluded_tree_ids'])
        data[split] = [row for row in rows if row['tree_id'] not in excluded]
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if device is None:
        raise ValueError('GPU required')
    tokenizer = AutoTokenizer.from_pretrained(str(REPO/'experiments/01_cpu_selection/data/tokenizer'),local_files_only=True)
    for seed in old.SEEDS:
        for dose in (0,62,111):
            runid = f'dose_{dose}__ss{seed}__ts{seed}'
            metric_file = OUT/'runs'/runid/'metrics.json'
            if available and not metric_file.exists(): continue
            info = json.loads(metric_file.read_text())
            selection = json.loads((OUT/'selections'/f'{dose}__s{seed}.json').read_text())
            if info['selection_sha256'] != selection['sha256'] or info['pilot'] or info['split'] != 'test':
                raise ValueError('Invalid training metadata')
            ckpt = REPO/'outputs/contrast_dose/checkpoints'/runid/Path(info['best_checkpoint']).name
            checksum = previous.file_hash(ckpt/'model.safetensors')
            model = None
            for split, rows in data.items():
                dest = OUT/'pair_runs'/split/runid
                dest.mkdir(parents=True,exist_ok=True)
                output = dest/'metrics.json'
                if output.exists():
                    saved=json.loads(output.read_text())
                    if saved['checkpoint_sha256'] != checksum or saved['data_sha256'] != mask['splits'][split]['data_sha256']:
                        raise ValueError('Existing result mismatch')
                    continue
                if model is None:
                    model=AutoModelForSequenceClassification.from_pretrained(str(ckpt),attn_implementation='sdpa').to(device).eval()
                texts=[r[k] for r in rows for k in ('root','opposite','same')]
                labels=np.asarray([[r[f'{k}_label'] for k in ('root','opposite','same')] for r in rows])
                probs=previous.infer(model,tokenizer,{'ids':list(range(len(texts))),'texts':texts},device)[:,1].reshape(-1,3)
                pred=(probs>=.5).astype(int)
                correct=pred==labels
                with (dest/'predictions.csv').open('w',newline='') as f:
                    writer=csv.writer(f,lineterminator='\n')
                    writer.writerow(['tree_id','root_label','root_pred','root_p','opposite_label','opposite_pred','opposite_p','same_label','same_pred','same_p'])
                    for row,y,p,q in zip(rows,labels,pred,probs):
                        writer.writerow([row['tree_id'],y[0],p[0],q[0],y[1],p[1],q[1],y[2],p[2],q[2]])
                result={'runid':runid,'selection_sha256':selection['sha256'],'checkpoint_sha256':checksum,
                        'data_sha256':mask['splits'][split]['data_sha256'],'n':len(rows),
                        'root_accuracy':float(correct[:,0].mean()),'opposite_accuracy':float(correct[:,1].mean()),
                        'same_accuracy':float(correct[:,2].mean()),
                        'opposite_pair_both_correct':float((correct[:,0]&correct[:,1]).mean()),
                        'same_pair_both_correct':float((correct[:,0]&correct[:,2]).mean())}
                output.write_text(json.dumps(result,indent=2)+'\n')
                print('Evaluated',split,runid,flush=True)
            if model is not None:
                del model
                gc.collect()
                if device=='mps': torch.mps.empty_cache()


def analyze():
    mask=json.loads((OUT/'pair_overlap.json').read_text())
    _,hashes=selections()
    if mask['selection_sha256'] != hashes: raise ValueError('Pair mask selection mismatch')
    frozen=sources()
    lines=['# Контрастные подфразы: проверка числа обучающих пар','',
           'Дополнительный поисковый анализ на тех же группах `11_pair_diagnostic`, после просмотра прежних результатов, до новых предсказаний. Новой независимой проверки меток не проводилось; полный протокол — `experiments/10_contrast_dose/PROTOCOL.md`.','']
    for split in ('dev','test'):
        excluded=set(mask['splits'][split]['excluded_tree_ids'])
        expected=[r for r in frozen[split] if r['tree_id'] not in excluded]
        values={}
        for n in (0,62,111):
            values[n]=[]
            for seed in old.SEEDS:
                runid=f'dose_{n}__ss{seed}__ts{seed}'
                directory=OUT/'pair_runs'/split/runid
                result=json.loads((directory/'metrics.json').read_text())
                with (directory/'predictions.csv').open() as f:
                    predictions=list(csv.DictReader(f))
                if (len(predictions)!=len(expected) or result['n']!=len(expected) or
                        result['data_sha256']!=mask['splits'][split]['data_sha256']):
                    raise ValueError('Pair evaluation data mismatch')
                for row,truth in zip(predictions,expected):
                    if int(row['tree_id'])!=truth['tree_id'] or any(int(row[f'{k}_label'])!=truth[f'{k}_label'] for k in ('root','opposite','same')):
                        raise ValueError('Pair prediction order or labels mismatch')
                correct=np.asarray([[int(row[f'{k}_pred'])==int(row[f'{k}_label']) for k in ('root','opposite','same')] for row in predictions])
                actual={'root_accuracy':correct[:,0].mean(),'opposite_accuracy':correct[:,1].mean(),'same_accuracy':correct[:,2].mean(),
                        'opposite_pair_both_correct':(correct[:,0]&correct[:,1]).mean(),'same_pair_both_correct':(correct[:,0]&correct[:,2]).mean()}
                if any(abs(result[k]-v)>1e-12 for k,v in actual.items()):raise ValueError('Pair metric mismatch')
                values[n].append(result)
        lines += [f"## {split}, {values[0][0]['n']} родителей",'', '| Число подфраз | Контрастная accuracy, % | Пара: оба верны, % | Неконтрастная accuracy, % |','|---|---:|---:|---:|']
        for n in (0,62,111):
            cells=[]
            for k in ('opposite_accuracy','opposite_pair_both_correct','same_accuracy'):
                x=[100*r[k] for r in values[n]]
                cells.append(f'{statistics.mean(x):.2f} ± {statistics.stdev(x):.2f}')
            lines.append(f'| {n} | ' + ' | '.join(cells)+' |')
        lines += ['', 'Разницы для контрастной подфразы, п.п., по seed 1103 / 1201 / 1301 / 1401 / 1501:']
        for a,b in ((111,0),(111,62),(62,0)):
            ds=[100*(x['opposite_accuracy']-y['opposite_accuracy']) for x,y in zip(values[a],values[b])]
            lines.append(f'- {a} − {b}: ' + ' / '.join(f'{d:+.2f}' for d in ds) + f'; среднее {statistics.mean(ds):+.2f}.')
        lines.append('')
    lines += ['Одна ошибка на тестовом наборе меняет accuracy приблизительно на 1.16 п.п.; пары не являются независимым слепым тестом. Проблемы разметки и длины описаны в `results/pair_diagnostic/REPORT.md`.','']
    (OUT/'PAIR_REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['audit','evaluate','analyze'])
    p.add_argument('--available',action='store_true',help='Evaluate completed runs only')
    args=p.parse_args()
    if args.action == 'evaluate': evaluate(args.available)
    else: {'audit':audit,'analyze':analyze}[args.action]()
