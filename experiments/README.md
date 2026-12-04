# Каталог экспериментов

Данные и правила сравнения описаны в [общем протоколе](../docs/protocol.md). Ссылки ниже ведут к коду и результатам. Для трёх ранних серий результаты лежат в общей таблице с отдельным полем `part`. Для них есть отдельная [инструкция запуска](../docs/reproduce_selection.md).

| Серия | Что сравнивается | Результаты |
|---|---|---|
| [Основной отбор](selection_baselines/README.md) | Random, длина, целые предложения, прокси, бюджеты и дистилляция | [Отчёт](../results/selection_baselines/REPORT.md) |
| [Proxy-модели и градиенты](proxy_coresets/README.md) | SVP, неопределённость, k-center, forgetting, приближения GLISTER/CRAIG, 131 подфраза | [Отчёт](../results/proxy_coresets/REPORT.md) |
| [01 · Отбор на CPU](01_cpu_selection/) | Нестабильность, редкость, разнообразие и повторы | [Запуски, part1](../results/analysis/all_runs.csv) |
| [02 · Языковые признаки](02_hypotheses/) | Отрицания, контрасты, пары и градиентный отбор | [Запуски, part2](../results/analysis/all_runs.csv) |
| [03 · Контроли состава](03_followups/PROTOCOL.md) | Доза нестабильных примеров, класс, длина и сложность | [Запуски, part3](../results/analysis/all_runs.csv) |
| [04 · Длинные и нестабильные фразы](04_len_forgetting/README.md) | Подмешивание примеров с забыванием | [Отчёт](../results/len_forgetting/REPORT.md) |
| [05 · Смеси по прокси](05_proxy_mixture/README.md) | Сложность, редкость и разнообразие на общем фоне | [Отчёт](../results/proxy_mixture/REPORT.md) |
| [06 · Пилот по литературе](06_literature_selection/PROTOCOL.md) | Ранний остановленный этап | [Материалы](../results/literature_selection/) |
| [06 · Пары из дерева SST](06_root_pair_training/README.md) | 111 контрастных подфраз, состав батча и парная функция потерь | [Отчёт](../results/root_pairs/REPORT.md) |
| [07 · Контроли по литературе](07_literature_strict/README.md) | Покрытие, длина, трудность и градиентные оценки | [Отчёт](../results/literature_strict/REPORT.md) |
| [09 · Полярность подфраз](09_contrast_polarity/README.md) | Контрастные и неконтрастные подфразы | [Отчёт](../results/contrast_polarity/REPORT.md) |
| [10 · Число подфраз](10_contrast_dose/README.md) | 0, 62 и 111 контрастных подфраз | [Отчёт](../results/contrast_dose/REPORT.md) |
| [11 · Диагностика пар](11_pair_diagnostic/README.md) | Метки и ошибки модели на связях внутри дерева SST | [Материалы](../results/pair_diagnostic/) |
| [12 · Валидация по деревьям](12_tree_validation/README.md) | Разбиение, разделяющее исходные предложения | [Материалы](../results/tree_validation/) |
| [13 · Независимые пары](13_independent_evaluation/README.md) | Человеческие контрастные пары и перенос на Yelp | [Отчёт](../results/independent_evaluation/REPORT.md) |
| [14 · MultiEmo](14_multiemo_pairs/README.md) | Внешние пары «отзыв — предложение» | [Материалы](../results/multiemo_pairs/) |
| [15 · K-means](15_kmeans/README.md) | Случайные длинные фразы и два способа выбирать представителей | [Отчёт](../results/kmeans_comparison/REPORT.md) |
| [16 · Структура предложения](16_root_selection/README.md) | Целые предложения и длинные фрагменты с подобранными признаками | [Отчёт](../results/root_selection/REPORT.md) |
| [17 · Контроль режима обучения](17_checkpoint_average/README.md) | Повтор на тех же выборках, режимы обучения и усреднение весов | [Отчёт](../results/checkpoint_average/REPORT.md) |
| [18 · Повтор подфраз](18_root_replication/PROTOCOL.md) | Сравнение целых предложений и смеси на новых сидах | [Отчёт](../results/root_replication/REPORT.md) |
| [19 · SAM в третьей эпохе](19_late_sam/PROTOCOL.md) | Парное сравнение с AdamW из общего состояния | [Отчёт](../results/late_sam/REPORT.md) |
| [20 · Повтор SAM](20_sam_replication/PROTOCOL.md) | Десять новых пар на GLUE и открытом SST | [Отчёт](../results/sam_replication/REPORT.md) |
| [21 · Время включения SAM](21_sam_timing/PROTOCOL.md) | SAM со второй или только с третьей эпохи | [Отчёт](../results/sam_timing/REPORT.md) |
| [22 · SAM на DynaSent](22_sam_dynasent/README.md) | Accuracy, macro-F1 и Brier на двух раундах | [Отчёт](../results/dynasent_sam/REPORT.md) |
| [23 · Отбор × SAM](23_selection_sam/README.md) | Эффект SAM при целых предложениях и случайном отборе | [Отчёт](../results/selection_sam/REPORT.md) |
