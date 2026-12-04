# Каталог экспериментов

Из [протокола](../docs/protocol.md) можно узнать, какие сплиты, метрики и условия использует каждая группа сравнений. Ниже указаны ссылки на инструкции и результаты. Исторические номера серий сохранены.

## Отбор и состав выборки

| Серия и код | Вопрос | Результаты |
|---|---|---|
| [Основной отбор](selection_baselines/README.md) | Как влияют случайный отбор, длина, целые предложения, оценки трудности, бюджет и дистилляция? | [Отчёт](../results/selection_baselines/REPORT.md) |
| [Прокси-модели и градиенты](proxy_coresets/README.md) | Что дают неопределённость, k-center, forgetting и приближения GLISTER и CRAIG? | [Отчёт](../results/proxy_coresets/REPORT.md) |
| [01 · Отбор на CPU](01_cpu_selection/) | Как работают нестабильность, редкость, разнообразие и удаление повторов? | [Таблица, `part1`](../results/analysis/all_runs.csv) |
| [02 · Языковые признаки](02_hypotheses/) | Помогает ли отбор отрицаний, противопоставлений и похожих фраз? | [Таблица, `part2`](../results/analysis/all_runs.csv) |
| [03 · Контроли состава](03_followups/PROTOCOL.md) | Как меняется результат после подбора по классу, длине и трудности? | [Таблица, `part3`](../results/analysis/all_runs.csv) |
| [04 · Длинные и нестабильные фразы](04_len_forgetting/README.md) | Помогает ли добавить к длинным фразам примеры с забыванием? | [Отчёт](../results/len_forgetting/REPORT.md) |
| [05 · Смеси по оценкам прокси](05_proxy_mixture/README.md) | Как влияют трудность, редкость и разнообразие на общем фоне? | [Отчёт](../results/proxy_mixture/REPORT.md) |
| [07 · Проверки по литературе](07_literature_strict/README.md) | Что меняется после очистки пересечений и контроля длины? | [Отчёт](../results/literature_strict/REPORT.md) |
| [15 · K-means](15_kmeans/README.md) | Как выбирать представителей кластеров длинных фраз? | [Отчёт](../results/kmeans_comparison/REPORT.md) |
| [16 · Структура предложения](16_root_selection/README.md) | Как целые предложения сравниваются с сопоставленными длинными фрагментами? | [Отчёт](../results/root_selection/REPORT.md) |

Для серий 01–03 используйте [общую инструкцию запуска](../docs/reproduce_selection.md). Материалы [остановленного пилота 06 по литературе](06_literature_selection/PROTOCOL.md) сохранены [отдельно](../results/literature_selection/).

## Подфразы и внешние наборы

| Серия и код | Вопрос | Результаты |
|---|---|---|
| [06 · Пары из дерева SST](06_root_pair_training/README.md) | Что даёт добавление 111 контрастных подфраз, совместный батч и парная функция потерь? | [Отчёт](../results/root_pairs/REPORT.md) |
| [09 · Полярность подфраз](09_contrast_polarity/README.md) | Как сравнить контрастные и неконтрастные подфразы? | [Отчёт](../results/contrast_polarity/REPORT.md) |
| [10 · Число подфраз](10_contrast_dose/README.md) | Как меняется качество с 0, 62 и 111 подфразами? | [Отчёт](../results/contrast_dose/REPORT.md) |
| [11 · Диагностика пар](11_pair_diagnostic/README.md) | На каких связях между предложением и подфразой возникают ошибки? | [Отчёт](../results/pair_diagnostic/REPORT.md) |
| [12 · Валидация по деревьям](12_tree_validation/README.md) | Влияет ли разбиение по исходному предложению на выводы? | [Отчёт](../results/tree_validation/REPORT.md) |
| [13 · Независимые пары](13_independent_evaluation/README.md) | Что показывает оценка на контрастных парах и отзывах Yelp? | [Отчёт](../results/independent_evaluation/REPORT.md) |
| [14 · MultiEmo](14_multiemo_pairs/README.md) | Переносится ли эффект на пары «отзыв — предложение»? | [Отчёт](../results/multiemo_pairs/REPORT.md) |
| [18 · Повтор подфраз](18_root_replication/PROTOCOL.md) | Повторяется ли выигрыш смеси на новых сидах? | [Отчёт](../results/root_replication/REPORT.md) |

## Режим обучения и повторы

| Серия и код | Вопрос | Результаты |
|---|---|---|
| [17 · Чекпойнты](17_checkpoint_average/README.md) | Улучшает ли качество усреднение весов на тех же выборках? | [Отчёт](../results/checkpoint_average/REPORT.md) |
| [19 · SAM в третьей эпохе](19_late_sam/PROTOCOL.md) | Помогает ли SAM при сравнении с AdamW из общего состояния? | [Отчёт](../results/late_sam/REPORT.md) |
| [20 · Повтор SAM](20_sam_replication/PROTOCOL.md) | Повторяется ли результат на десяти новых парах? | [Отчёт](../results/sam_replication/REPORT.md) |
| [21 · Начало SAM](21_sam_timing/PROTOCOL.md) | Что меняется, если включить SAM со второй эпохи? | [Отчёт](../results/sam_timing/REPORT.md) |
| [22 · SAM на DynaSent](22_sam_dynasent/README.md) | Что происходит с accuracy, macro-F1 и Brier на двух раундах? | [Отчёт](../results/dynasent_sam/REPORT.md) |
| [23 · Отбор и SAM](23_selection_sam/README.md) | Зависит ли эффект SAM от способа отбора данных? | [Отчёт](../results/selection_sam/REPORT.md) |
