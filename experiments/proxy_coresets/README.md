# Отбор с помощью прокси-моделей, SVP и градиентов

Сравниваем неопределённость, k-center, события забывания и градиентный отбор для дообучения ModernBERT-base на 6 534 строках. Дополнительные серии проверяют контрастные подфразы и способы представлять кластеры длинных фраз.

## Готовые результаты

В [отчёте](../../results/proxy_coresets/REPORT.md) приведены условия и контроль каждой серии. Для SVP и первых градиентных запусков сохранены [результаты SVP](../../results/proxy_coresets/svp_results/), [повтор SVP](../../results/proxy_coresets/svp_round2_results/) и [результаты третьего раунда](../../results/proxy_coresets/gradient_round3_results/). Для четвёртого раунда доступна [агрегированная таблица](../../results/proxy_coresets/gradient_round4_analysis/summary_from_notebook.csv). Архив отдельных запусков, индексов и весов этой серии отсутствует.

Таблицы первых трёх раундов можно пересчитать без запуска моделей. Из `experiments/proxy_coresets` в отдельной копии выполните:

```bash
uv run python scripts/analyze_svp.py
uv run python scripts/analyze_svp_round2.py
uv run python scripts/analyze_gradient_round3.py
```

Команды обновляют таблицы анализов. Для просмотра отчёта достаточно сохранённых файлов.

## Подготовить окружение

Из `experiments/proxy_coresets` используйте Python 3.11 и PyTorch с CUDA 12.8. Для градиентных методов дополнительно нужен `faiss-cpu`.

```bash
uv sync
uv run python scripts/download_models.py
uv run python scripts/prepare_data.py
```

Запускайте подготовку и обучение в отдельной рабочей копии. Внешние веса, подготовленные данные и крупные эмбеддинги хранятся вне Git. У разных раундов свои условия. В исходных запусках на T4 использовалась FP16 с масштабированием градиентов.

## Повторить отбор и обучение

### SVP и MiniLM

Сначала обучите вспомогательную ModernBERT одну эпоху на `random_s0`. Затем постройте выборки по неопределённости и k-center. В этой схеме отбор выполняется один раз перед обучением целевой модели. Неопределённость использует `data/svp_proxy_scores.parquet`, а при его отсутствии — доступные оценки `gold_prob_cheap` из `data/scores.parquet`.

```bash
uv run python -m src.analysis.svp_proxy --seed 0 --eval-batch-size 32
uv run python -m src.selection.svp --method uncertainty --seeds 0 1 2
OPENBLAS_NUM_THREADS=1 uv run python -m src.selection.svp --method kcenter --seeds 0 1 2
```

Для кластеризации используйте эмбеддинги замороженной MiniLM-L3. Для оценки забывания тот же энкодер дообучается на всём размеченном пуле.

```bash
uv run python -m src.analysis.svp_small_model embed --batch-size 128
OPENBLAS_NUM_THREADS=1 uv run python -m src.selection.svp_additional --method embeddings --input data/svp_minilm_l3.npy --name svp_kcenter_l3 --normalize --seeds 0 1 2
uv run python -m src.analysis.svp_small_model forgetting --batch-size 64 --epochs 3 --seed 0
uv run python -m src.selection.svp_additional --method forget_epoch --input data/svp_forgetting_proxy.npz --name svp_forget_l3 --seeds 0 1 2
```

### Градиентный отбор

Используются приближения GLISTER и CRAIG на градиентах головы MiniLM-L3. Из 2 000 строк внутренней валидации 1 000 идут на отбор и 1 000 на выбор эпохи. Фильтр длины использует `n_words` из `data/scores.parquet`, поэтому нужны тот же сплит и порядок `pool_idx`.

```bash
uv run python -m src.analysis.gradient_proxy --seed 0
uv run python -m src.selection.gradient_coreset --method glister --seeds 0 1 2
OPENBLAS_NUM_THREADS=1 uv run python -m src.selection.gradient_coreset --method craig --seeds 0 1 2
OPENBLAS_NUM_THREADS=1 uv run python -m src.selection.gradient_round4 --seeds 0 1 2
uv run python -m src.train --subset r4_craig_len8_s0 --seed 0 --val-indices data/gradient_epoch_val_idx.npy --subset-weights ../../results/proxy_coresets/subsets/r4_craig_len8_s0_weights.npy
```

Последняя команда обучает ModernBERT на заново построенной выборке с весами. Для варианта с теми же индексами и равными весами уберите `--subset-weights`. Расходы на обучение прокси и вычисление градиентов учитываются отдельно от бюджета 10% целевой модели.

### Короткие серии с подфразами и кластерами

Обучение на сохранённых индексах одной пары:

```bash
uv run python -m src.train --subset roots_contrast_s0 --seed 0
uv run python -m src.train --subset roots_s0 --seed 0
```

В тех же командах можно использовать `km_center_s0`, `km_root_s0`, `km_random_s0` или `fragmentation_s0`. Контроль `len8_s0` в метриках соответствует `len_ge8_s0.npy`. Для пятиэпохового запуска используйте `--subset len_ge8_s0 --seed 0 --epochs 5`.

Чтобы заново построить подмножества на CPU в отдельной папке:

```bash
uv run python -m src.selection.sst2_short roots --seeds 0 1 2 --output data/rebuilt_roots
uv run python -m src.selection.sst2_short pilot --seeds 0 --output data/rebuilt_pilot
```

Для построения нужен train-файл SetFit/sst2, для кластерного пилота дополнительно нужны MiniLM-L3 и токенизатор ModernBERT. Сравнить новую выборку с опубликованной можно по полю `subset_sha256`. Результат кластеризации может зависеть от версий библиотек. [Результаты коротких экспериментов](../../results/proxy_coresets/REPORT.md#полные-предложения-и-контрастные-подфразы)
