# Отбор данных × SAM

В [протоколе](PROTOCOL.md) зафиксировано сравнение случайных и целых предложений на пяти сидах. [Отчёт](../../results/selection_sam/REPORT.md) и [таблицы](../../results/selection_sam/TABLES.md) содержат парные эффекты и их разности.

Для повторной проверки нужны локальные данные и токенизатор серии 01, веса серий 19 и 23 в outputs и закреплённый файл открытого SST test.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/23_selection_sam/evaluate.py --sst-test /path/to/stsa.binary.test --verify-only
python experiments/23_selection_sam/summarize.py --sst-test /path/to/stsa.binary.test
python experiments/23_selection_sam/glue_clean.py --repo . --sst-test /path/to/stsa.binary.test --output /path/to/glue_clean.json
```

Первая команда проверяет сохранённые результаты, вторая пересчитывает сводку из них. Третья независимо проверяет происхождение файлов и пересчитывает GLUE по общей очищенной маске. Для переобучения используйте run.py.
