"""Compare matching training selections under original and tree-disjoint validation."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,f1_score
from masks import clean_indices

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'results/tree_validation'
OLD=REPO/'results/contrast_dose'
SEEDS=(1103,1201,1301)
DOSES=(0,111)


def read_predictions(path):
    with path.open() as f:rows=list(csv.DictReader(f))
    return ([r.get('orig_idx',r.get('source_idx')) for r in rows],
            [int(r['label']) for r in rows],[int(r['prediction']) for r in rows])


def score(labels,pred,indices):
    labels=[labels[i] for i in indices]; pred=[pred[i] for i in indices]
    return {'accuracy':float(accuracy_score(labels,pred)), 'macro_f1':float(f1_score(labels,pred,average='macro'))}


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while True:
            block=f.read(8*1024*1024)
            if not block:break
            h.update(block)
    return h.hexdigest()


def epoch(info):
    number=int(Path(info['best_checkpoint']).name.split('-')[-1])
    return number/205


def main():
    masks=json.loads((OUT/'external_overlap.json').read_text())['masks']
    report=['# Проверка по деревьям: влияние выбора внутренней val','',
            'Три парных seed, два варианта обучения; точные обучающие строки совпадают с серией 10. '
            'Процедура и ограничения: `experiments/12_tree_validation/PROTOCOL.md`. Среднее ± выборочное SD.','']
    values={}; records=[]
    for source,title in [('glue','GLUE validation'),('original_sst','Открытый SST test'),('imdb','IMDb')]:
        values[source]={}
        reference=None
        for regime in ('old','group'):
            values[source][regime]={}
            for dose in DOSES:
                values[source][regime][str(dose)]={}
                for seed in SEEDS:
                    runid=f'dose_{dose}__ss{seed}__ts{seed}'
                    root=OLD if regime=='old' else OUT
                    folder='runs' if source=='glue' else f'{source}_runs'
                    ids,labels,pred=read_predictions(root/folder/runid/'predictions.csv')
                    if reference is None: reference=(ids,labels)
                    if (ids,labels)!=reference: raise ValueError(f'Inconsistent {source} order')
                    if len(ids)!=masks[source]['n']:raise ValueError('Mask length differs')
                    entry={'full':score(labels,pred,range(len(ids))),
                           'clean':score(labels,pred,clean_indices(masks[source]))}
                    values[source][regime][str(dose)][str(seed)]=entry
        report += [f"## {title}: все {len(reference[0])} строк; очищенный срез {len(clean_indices(masks[source]))}", '',
                   '| Проверка эпохи | Подфразы | Accuracy ± SD, % | Macro-F1, % | Очищенная accuracy, % |',
                   '|---|---:|---:|---:|---:|']
        for regime,label in [('old','Прежняя val'),('group','По деревьям')]:
            for dose in DOSES:
                runs=values[source][regime][str(dose)]
                acc=[100*runs[str(s)]['full']['accuracy'] for s in SEEDS]
                f1=[100*runs[str(s)]['full']['macro_f1'] for s in SEEDS]
                clean=[100*runs[str(s)]['clean']['accuracy'] for s in SEEDS]
                report.append(f'| {label} | {dose} | {statistics.mean(acc):.2f} ± {statistics.stdev(acc):.2f} | {statistics.mean(f1):.2f} | {statistics.mean(clean):.2f} |')
        report += ['', 'Парные разницы accuracy по seed 1103 / 1201 / 1301, п.п.:']
        comparisons=[('Новая val: 111 − 0','group',111,'group',0),
                     ('Смена val для 0','group',0,'old',0),('Смена val для 111','group',111,'old',111)]
        for label,ra,a,rb,b in comparisons:
            delta=[100*(values[source][ra][str(a)][str(s)]['full']['accuracy']-values[source][rb][str(b)][str(s)]['full']['accuracy']) for s in SEEDS]
            report.append('- '+label+': '+' / '.join(f'{v:+.2f}' for v in delta)+f'; среднее {statistics.mean(delta):+.2f}.')
        report.append('')
    def mean_difference(source):
        x=values[source]['group']
        return 100*statistics.mean(x['111'][str(seed)]['full']['accuracy']-x['0'][str(seed)]['full']['accuracy'] for seed in SEEDS)
    report += ['## Интерпретация', '',
               f"При проверке по деревьям 111−0 составляет {mean_difference('glue'):+.2f} п.п. на GLUE validation, {mean_difference('original_sst'):+.2f} на открытом SST test и {mean_difference('imdb'):+.2f} на IMDb. Направление эффекта не совпадает между наборами; все они ранее изучались, а выборка seed и набор пар малы.", '',
               'Это повторные обучения с изменённым составом внутренней val, поэтому сравнение не доказывает, что изменение качества вызвано именно удалением пересечений. Для подтверждения нужен новый заранее отложенный набор и повторные независимые выборки пар.', '']
    report += ['## Выбранные эпохи и проверка условий','',
               '| Seed | Подфразы | Прежняя val: эпоха | Val по деревьям: эпоха |', '|---:|---:|---:|---:|']
    for seed in SEEDS:
        group=json.loads((OUT/'selections'/f'group_val__s{seed}.json').read_text())
        for dose in DOSES:
            runid=f'dose_{dose}__ss{seed}__ts{seed}'
            a=json.loads((OLD/'runs'/runid/'metrics.json').read_text())
            b=json.loads((OUT/'runs'/runid/'metrics.json').read_text())
            if (a['selection_sha256']!=b['selection_sha256'] or b.get('validation_selection_sha256')!=group['sha256']
                or a['training_seed']!=b['training_seed'] or any(a[k]!=b[k] for k in ('device','torch','transformers','model_revision'))):
                raise ValueError('Paired training provenance differs')
            ea,eb=epoch(a),epoch(b)
            report.append(f'| {seed} | {dose} | {ea:g} | {eb:g} |')
            old_weights=REPO/'outputs/contrast_dose/checkpoints'/runid/Path(a['best_checkpoint']).name/'model.safetensors'
            group_weights=REPO/'outputs/tree_validation/checkpoints'/runid/Path(b['best_checkpoint']).name/'model.safetensors'
            old_hash=file_hash(old_weights); group_hash=file_hash(group_weights)
            old_eval=json.loads((OLD/'original_sst_runs'/runid/'metrics.json').read_text())
            group_eval=json.loads((OUT/'original_sst_runs'/runid/'metrics.json').read_text())
            if old_hash!=old_eval['checkpoint_sha256'] or group_hash!=group_eval['checkpoint_sha256']:
                raise ValueError('External evaluation checkpoint mismatch')
            records.append({'seed':seed,'dose':dose,'old_epoch':ea,'group_epoch':eb,
                            'old_seconds':a['seconds'],'group_seconds':b['seconds'],
                            'old_checkpoint_sha256':old_hash,'group_checkpoint_sha256':group_hash,
                            'weight_files_identical':old_hash==group_hash})
    same_epoch=[r for r in records if r['old_epoch']==r['group_epoch']]
    same_files=sum(r['weight_files_identical'] for r in same_epoch)
    report += ['', f"Из {len(same_epoch)} пар запусков с одинаковой выбранной эпохой файлы весов побайтно совпали в {same_files} случаях. Различие файлов не устанавливает причину изменения результатов."]
    weight_checks=json.loads((OUT/'weight_comparison.json').read_text())['runs']
    same_tensors=[r for r in weight_checks if r['same_epoch']]
    if len(same_tensors)!=len(same_epoch): raise ValueError('Weight comparison epoch mismatch')
    differing_all=sum(r['different_tensors']==r['tensor_count'] for r in same_tensors)
    means=[r['mean_absolute_parameter_difference'] for r in same_tensors]
    report += ['', f"Точное сравнение значений подтвердило отличия во всех тензорах в {differing_all} из {len(same_tensors)} пар с одинаковой эпохой; среднее абсолютное отличие параметра составляет {min(means):.6f}–{max(means):.6f} в зависимости от пары. Это абсолютный, не нормированный масштаб; такая проверка не устанавливает причину различий или их вклад в accuracy. Следовательно, сравнение не изолирует выбор эпохи от повторного обучения."]
    label_audit=json.loads((OUT/'label_audit.json').read_text())
    counts=[label_audit[str(seed)]['words_without_punctuation']['conflicting_groups'] for seed in SEEDS]
    report += ['', 'При игнорировании пунктуации в новой val найдено '+ ' / '.join(map(str,counts)) +
               ' групп одинаковых слов с противоположными метками, в прежней val — '+
               str(label_audit['old']['words_without_punctuation']['conflicting_groups'])+
               '. Это потенциальная неоднозначность, а не доказанные ошибки; составы после аудита не менялись.']
    audit=json.loads((OUT/'selection_audit.json').read_text())['runs']
    report += ['', 'Новая val содержит по 2 000 фраз, но из '
               + ' / '.join(str(r['unique_trees']) for r in audit)
               + ' деревьев на трёх seed. Состав, средняя длина и деревья валидирующих фраз отличаются от прежней val; '
                 'совпадение или изменение результата нельзя приписывать только удалению пересечений. '
                 'Тесты ранее использовались в проекте, а всего три seed и один набор из 111 пар ограничивают выводы.', '',
               '![Парные изменения по seed](comparison.png)', '']
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,dose in zip(axes,DOSES):
        for seed in SEEDS:
            x=[values['glue'][regime][str(dose)][str(seed)]['full']['accuracy']*100 for regime in ('old','group')]
            ax.plot([0,1],x,marker='o',alpha=.7,label=str(seed))
        ax.set_xticks([0,1],['Прежняя val','Val по деревьям'])
        ax.set_title(f'{dose} контрастных подфраз')
        ax.set_ylabel('GLUE validation accuracy, %')
        ax.grid(alpha=.25)
    axes[1].legend(title='seed',fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'comparison.png',dpi=160)
    plt.close(fig)
    (OUT/'REPORT.md').write_text('\n'.join(report))
    (OUT/'summary.json').write_text(json.dumps({'metrics':values,'training':records,'weight_comparison':weight_checks},indent=2)+'\n')
    print('\n'.join(report))

if __name__=='__main__':main()
