"""Summarize paired model metrics and verify saved prediction hashes."""
import hashlib
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/kmeans_comparison'
SEEDS=(1103,1201,1301,1401,1501)
METHODS=('long_random','cluster_random','cluster_center')
LABELS={'long_random':'Случайные длинные','cluster_random':'Случайные из кластеров','cluster_center':'Ближайшие к центру'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()

def main():
    results={}
    for seed in SEEDS:
        for method in METHODS:
            runid=f'{method}__ss{seed}__ts{seed}';run=OUT/'runs'/runid; external=OUT/'external'/runid
            m=json.loads((run/'metrics.json').read_text());e=json.loads((external/'metadata.json').read_text());selection=json.loads((OUT/'selections'/f'{method}__s{seed}.json').read_text())
            if (e['selection_sha256']!=selection['sha256'] or m['selection_sha256']!=selection['sha256'] or e['prediction_sha256']!=sha(external/'predictions.npz')):raise ValueError('Results provenance mismatch')
            results[(seed,method)]={'glue':m['metrics'],'sst':e['scores']['sst'],'yelp64':e['scores']['yelp64'],'yelp512':e['scores']['yelp512']}
    lines=['# Отбор длинных фраз с K-means','',
           'Пять seed, по 6534 примера, три метода. Одинаковы общий пул и квоты по классу, трём диапазонам длины и признаку полного предложения. Валидация для выбора эпохи отделена по деревьям. Детали — `experiments/15_kmeans/PROTOCOL.md`. Все оценочные наборы ранее использовались в проекте.','']
    summary={}
    for key,title in [('sst','Открытый SST binary test'),('glue','GLUE validation'),('yelp64','Yelp, 2000 отзывов, 64 токена'),('yelp512','Yelp, те же 2000 отзывов, 512 токенов')]:
        lines += [f'## {title}','','| Метод | Accuracy ± SD, % | Macro-F1, % | Δ к случайному, п.п. |','|---|---:|---:|---:|']
        baseline=[100*results[(seed,'long_random')][key]['accuracy'] for seed in SEEDS];summary[key]={}
        for method in METHODS:
            vals=[100*results[(seed,method)][key]['accuracy'] for seed in SEEDS];f1=[100*results[(seed,method)][key]['macro_f1'] for seed in SEEDS]
            diff=[a-b for a,b in zip(vals,baseline)];summary[key][method]={'values':vals,'deltas':diff,'macro_f1':f1}
            lines.append(f'| {LABELS[method]} | {statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f} | {statistics.mean(f1):.2f} | {statistics.mean(diff):+.2f} |')
        lines.append('')
        for method in METHODS[1:]:
            diff=summary[key][method]['deltas'];lines.append(f"- {LABELS[method]}, разницы по seed: "+' / '.join(f'{x:+.2f}' for x in diff)+' п.п.')
        lines.append('')
    audit=json.loads((OUT/'selection_audit.json').read_text())
    overlap=json.loads((OUT/'overlap_audit.json').read_text())['datasets']
    lines += ['## Аудит пересечений', '', *[f"- {name}: точных совпадений {len(item['exact_indices'])}, общих 8-грамм {len(item['ngram_indices'])} из {item['rows']}." for name,item in overlap.items()], '']
    lines += ['## Ограничения','',f"Для отбора доступны {audit['n_candidates']} длинных фраз, из них {audit['n_roots']} определены как полные предложения. Кластеры для всех seed одинаковы; выбор ближайших к центру примеров тоже одинаков. Повторения не оценивают случайность кластеризации и не разделяют случайность отбора и обучения в случайных вариантах. На одной и той же подвыборке Yelp из 2000 отзывов при 64 токенах обрезаны 1544 отзыва, при 512 — 95. Метки относятся к полному отзыву. Лимит 512 при обучении не использовался. Все результаты на публичных тестах исследовательские. Формирование признаков и отбор используют весь пул и его метки, бюджет 10% относится к обучению ModernBERT.",'']
    titles={'sst':'SST test','glue':'GLUE validation','yelp64':'Yelp · 64 токена','yelp512':'Yelp · 512 токенов'}
    fig,axes=plt.subplots(1,4,figsize=(14,3.7))
    for ax,(key,title) in zip(axes,titles.items()):
        for j,method in enumerate(('cluster_random','cluster_center')):
            values=summary[key][method]['deltas']
            ax.scatter([j]*5,values,s=28,alpha=.6,c='#476b9f')
            ax.scatter([j],[statistics.mean(values)],marker='_',s=300,c='#b54343',linewidth=2)
        ax.axhline(0,c='grey',lw=1);ax.set_xticks([0,1],['Случайный\nиз кластера','Центр\nкластера'])
        ax.set_title(title);ax.set_ylabel('Δ к случайному отбору, п.п.');ax.grid(axis='y',alpha=.2)
    fig.suptitle('K-means и случайный отбор · пять seed',fontsize=14);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    lines += ['![Разницы по seed](comparison.png)','']
    (OUT/'REPORT.md').write_text('\n'.join(lines));(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
