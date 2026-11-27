"""Verify predictions, summarize all runs and calculate paired bootstrap intervals."""
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/independent_evaluation'
spec=importlib.util.spec_from_file_location('independent_eval',HERE/'evaluate.py')
evalmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(evalmod)


def close_scores(a,b):
    if isinstance(a,dict):
        return set(a)==set(b) and all(close_scores(a[k],b[k]) for k in a)
    if isinstance(a,(int,float)):return abs(a-b)<1e-10
    return a==b


def bootstrap(values,seed=314159,draws=2000):
    """Bootstrap source examples, conditional on the fixed fitted models."""
    values=np.asarray(values,dtype=np.float64);n=len(values)
    rng=np.random.default_rng(seed);out=np.empty(draws)
    for start in range(0,draws,32):
        count=min(32,draws-start)
        idx=rng.integers(0,n,size=(count,n),dtype=np.int32)
        out[start:start+count]=values[idx].mean(axis=1)
    return [float(x) for x in np.quantile(out,[.025,.975])]


def main():
    manifest,frozen=evalmod.load_frozen();jobs=evalmod.jobs()
    results={};rows=[];tie_count=0
    for job in jobs:
        key=(job['regime'],job['dose'],job['seed']);runkey=f"{key[0]}_{key[1]}__s{key[2]}"
        actual_weight=evalmod.previous.file_hash(job['checkpoint']/'model.safetensors')
        if actual_weight!=job['expected_weight_sha256']:raise ValueError('Model checkpoint changed')
        results[key]={}
        for name in evalmod.DATASETS:
            path=OUT/'runs'/runkey/name
            info=json.loads((path/'metrics.json').read_text())
            if (info['checkpoint_sha256']!=actual_weight or info['selection_sha256']!=job['selection_sha256'] or
                info['dataset_sha256']!=manifest['datasets'][name]['array_sha256'] or
                info['prediction_sha256']!=evalmod.previous.file_hash(path/'predictions.npz')):
                raise ValueError('Evaluation provenance mismatch')
            with np.load(path/'predictions.npz',allow_pickle=False) as f:pred={k:f[k] for k in f.files}
            source=frozen[name]
            for field in ('labels','row_ids','clean','truncated','prior_imdb_overlap'):
                if not np.array_equal(pred[field],source[field]):raise ValueError('Prediction rows mismatch')
            if 'pair_visible' in source and not np.array_equal(pred['pair_visible'],source['pair_visible']):
                raise ValueError('Pair visibility mismatch')
            if len(pred['prediction'])!=len(source['labels']) or np.any(~np.isfinite(pred['p_positive'])|(pred['p_positive']<0)|(pred['p_positive']>1)):
                raise ValueError('Invalid prediction shape or probability')
            if not np.array_equal(pred['prediction'],(pred['p_positive']>=.5).astype(np.uint8)):
                raise ValueError('Prediction threshold mismatch')
            tie_count+=int((pred['p_positive']==.5).sum())
            actual=evalmod.scores(name,source,pred['prediction'])
            if not close_scores(actual,info['scores']):raise ValueError('Recomputed metric mismatch')
            results[key][name]={'scores':actual,'pred':pred['prediction'],'seconds':info['seconds']}
            base=actual['all'];row={'regime':key[0],'dose':key[1],'seed':key[2],'dataset':name,'n':base['n'],
                                    'seconds':info['seconds']}
            row.update({k:v for k,v in base.items() if k!='n'});rows.append(row)
    with (OUT/'per_seed.csv').open('w',newline='') as f:
        fields=['regime','dose','seed','dataset','n','correct','accuracy','macro_f1','original_accuracy','revised_accuracy',
                'original_macro_f1','revised_macro_f1','both_correct','flip_rate','seconds']
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    lines=['# Независимые человеческие пары и Yelp', '',
           'Проверены все 21 сохранённые модели. Источники, критерии, дооценка длины и ограничения — '
           '`experiments/13_independent_evaluation/PROTOCOL.md`. Публичные данные новые для проекта, но не гарантированно новые для предобучения.', '',
           'Наборы CAD и expert почти полностью используют одни исходные отзывы; их нельзя складывать как независимые пары. '
           'Сырой текст отзывов не включён в результаты. Средние и SD вычислены по связанным seed.', '']
    diag=manifest['pair_diagnostics']
    for source in ('cad','expert'):
        a=manifest['datasets'][source+'_64'];b=manifest['datasets'][source+'_512'];d=diag[source]
        lines.append(f"- {source}: {d['pairs']} пар; у {d['pairs']-a['visible_pairs']} пары входы на 64 токенах одинаковы, при 512 — у {d['pairs']-b['visible_pairs']}. "+
                     f"Чистый срез содержит {d['clean_pairs']} пар; пересечение с ранее изученной выборкой IMDb по точным словам или 8-грамме найдено у {d['prior_imdb_overlap_pairs']} пар.")
    y=manifest['datasets']['yelp_64'];y512=manifest['datasets']['yelp_512']
    lines += [f"- Yelp: {y['rows']} отзывов, при 64 токенах обрезаны {y['truncated_rows']}; "+
              f"при 512 в заранее выбранной подвыборке {y512['rows']} обрезаны {y512['truncated_rows']}. "+
              f"Очищенный полный срез: {y['clean_rows']} отзывов; возможное пересечение с прежним IMDb по тому же правилу — {y['prior_imdb_overlap_rows']}.",
              f"- Ровно 0.5 для положительного класса: {tie_count} ответов; предсказание использует правило p ≥ 0.5.", '']
    summaries={};colors={'dose':'Стандартная val','tree':'Val по деревьям'}
    ordering=[('cad_512','CAD: полный отзыв до 512 токенов'),('expert_512','Экспертные пары: полный отзыв до 512 токенов'),
              ('yelp_64','Yelp: весь тест, первые 64 токена'),('cad_64','CAD: первые 64 токена'),
              ('expert_64','Экспертные пары: первые 64 токена'),('yelp_512','Yelp: 2 000 отзывов, до 512 токенов')]
    for name,title in ordering:
        pair=name.startswith(('cad_','expert_'));metric='both_correct' if pair else 'accuracy'
        lines += [f'## {title}', '']
        if pair:
            lines += ['| Проверка эпохи | Пар в обучении | Исходный accuracy, % | Изменённый accuracy, % | Оба верны ± SD, % | Оба верны: чистый срез, % |',
                      '|---|---:|---:|---:|---:|---:|']
        else:
            lines += ['| Проверка эпохи | Пар в обучении | Accuracy ± SD, % | Macro-F1, % | Accuracy: чистый срез, % |',
                      '|---|---:|---:|---:|---:|']
        summaries[name]={}
        for regime,seeds,doses in [('dose',evalmod.SEEDS,(0,62,111)),('tree',evalmod.SEEDS[:3],(0,111))]:
            summaries[name][regime]={}
            for dose in doses:
                allm=[results[(regime,dose,seed)][name]['scores']['all'] for seed in seeds]
                cm=[results[(regime,dose,seed)][name]['scores']['clean_no_prior_imdb_overlap'] for seed in seeds]
                values=[100*r[metric] for r in allm];clean=[100*r[metric] for r in cm]
                summaries[name][regime][str(dose)]={'values':values,'clean_values':clean,'n':allm[0]['n'],'clean_n':cm[0]['n']}
                if pair:
                    origin=100*statistics.mean(r['original_accuracy'] for r in allm)
                    edited=100*statistics.mean(r['revised_accuracy'] for r in allm)
                    lines.append(f'| {colors[regime]} | {dose} | {origin:.2f} | {edited:.2f} | {statistics.mean(values):.2f} ± {statistics.stdev(values):.2f} | {statistics.mean(clean):.2f} |')
                else:
                    f1=100*statistics.mean(r['macro_f1'] for r in allm)
                    lines.append(f'| {colors[regime]} | {dose} | {statistics.mean(values):.2f} ± {statistics.stdev(values):.2f} | {f1:.2f} | {statistics.mean(clean):.2f} |')
        lines += ['', 'Парные разницы 111−0 по seed, п.п. (полный набор):']
        for regime,seeds in [('dose',evalmod.SEEDS),('tree',evalmod.SEEDS[:3])]:
            va=summaries[name][regime]['111']['values'];vb=summaries[name][regime]['0']['values']
            deltas=[a-b for a,b in zip(va,vb)]
            per_item=[]
            labels=frozen[name]['labels']
            for seed in seeds:
                pa=results[(regime,111,seed)][name]['pred'];pb=results[(regime,0,seed)][name]['pred']
                if pair:
                    y=labels.reshape(-1,2);ca=(pa.reshape(-1,2)==y).all(axis=1);cb=(pb.reshape(-1,2)==y).all(axis=1)
                else:ca=pa==labels;cb=pb==labels
                per_item.append(ca.astype(np.float64)-cb.astype(np.float64))
            item_delta=np.mean(per_item,axis=0)
            lo,hi=bootstrap(item_delta)
            summaries[name][regime]['delta_111_minus_0']={'per_seed':deltas,'mean':statistics.mean(deltas),
                                                           'conditional_bootstrap_95':[100*lo,100*hi]}
            lines.append(f"- {colors[regime]}: "+' / '.join(f'{d:+.2f}' for d in deltas)+
                         f"; среднее {statistics.mean(deltas):+.2f}, условный 95% bootstrap [{100*lo:+.2f}; {100*hi:+.2f}].")
        va=summaries[name]['dose']['111']['values'];vb=summaries[name]['dose']['62']['values']
        deltas=[a-b for a,b in zip(va,vb)]
        summaries[name]['dose']['delta_111_minus_62']={'per_seed':deltas,'mean':statistics.mean(deltas)}
        lines.append('- Стандартная val, 111−62 по seed: '+ ' / '.join(f'{d:+.2f}' for d in deltas)+f'; среднее {statistics.mean(deltas):+.2f} п.п.')
        lines += ['', 'В столбце «чистый срез» исключены точные совпадения текста по последовательности слов и общие 8-граммы как с обучением/внутренними проверками, так и с ранее изученной выборкой IMDb; это приблизительный фильтр, не гарантия независимости.', '']
        if pair:
            lines += ['Дополнительно доля пар, где после обрезания входы различаются; accuracy на таком срезе не доказывает корректность метки всего отзыва для префикса:', '',
                      '| Проверка эпохи | Пар в обучении | Пар с видимым отличием | Оба верны на видимых, % |', '|---|---:|---:|---:|']
            for regime,seeds,doses in [('dose',evalmod.SEEDS,(0,62,111)),('tree',evalmod.SEEDS[:3],(0,111))]:
                for dose in doses:
                    scores=[results[(regime,dose,seed)][name]['scores']['visible'] for seed in seeds]
                    lines.append(f"| {colors[regime]} | {dose} | {scores[0]['n']} | {100*statistics.mean(v['both_correct'] for v in scores):.2f} |")
            lines.append('')
    lines += ['## Ограничения интерпретации', '',
              'Bootstrap фиксирует обученные модели и разметку и пересэмплирует отзывы или пары, не учитывая неопределённость выбора обучающих пар, подбор гипотез и возможную зависимость отзывов; это не доверительный интервал общего эффекта метода. '+
              'Метки Yelp соответствуют полному отзыву, а при 64 токенах модель часто видит только начало. У CAD одна пара текстово идентична с разными метками. '+
              'Редакции CAD и expert не являются независимыми по исходному отзыву. Пять или три seed используют один набор обучающих пар, а модель могла видеть публичные данные на этапе предобучения. '+
              'Срезы не корректируют множественные сравнения; новый домен и оценка пары с целым отзывом отличаются от задачи SST-подфраз.', '',
              '![Разницы по новым наборам](comparison.png)', '']
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=False)
    for ax,(name,title) in zip(axes,[('cad_512','CAD: обе стороны верны'),('expert_512','Эксперты: обе стороны верны'),('yelp_64','Yelp: accuracy')]):
        for i,seed in enumerate(evalmod.SEEDS):
            baseline=summaries[name]['dose']['0']['values'][i]
            values=[summaries[name]['dose'][str(d)]['values'][i]-baseline for d in (0,62,111)]
            ax.plot((0,62,111),values,marker='o',alpha=.45,label=str(seed))
        mean=[statistics.mean(summaries[name]['dose'][str(d)]['values'][i]-summaries[name]['dose']['0']['values'][i] for i in range(5)) for d in (0,62,111)]
        ax.plot((0,62,111),mean,color='black',linewidth=2.5,marker='o',label='Среднее')
        ax.axhline(0,color='gray',linewidth=.7);ax.set_xticks((0,62,111));ax.set_title(title)
        ax.set_xlabel('Число обучающих пар');ax.set_ylabel('Δ к целым предложениям, п.п.');ax.grid(alpha=.2)
    handles,labels=axes[-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=6,fontsize=8,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1));fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    (OUT/'summary.json').write_text(json.dumps({'datasets':summaries,'probability_ties':tie_count},indent=2)+'\n')
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines))

if __name__=='__main__':main()
