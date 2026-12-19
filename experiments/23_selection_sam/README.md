# Отбор данных и SAM

На пяти сидах сравниваем SAM и AdamW на двух отборах. Первый содержит целые предложения, второй — случайные строки с теми же квотами классов. Обе модели каждой пары проходят первые две эпохи совместно. [Протокол](PROTOCOL.md) определяет сравнения, включая разницу эффектов между отборами.

## Готовые результаты

В [отчёте](../../results/selection_sam/REPORT.md) и [таблицах](../../results/selection_sam/TABLES.md) приведены accuracy, macro-F1, Brier и парные интервалы. Метрики по сохранённым прогнозам можно пересчитать из корня командой `python scripts/verify_predictions.py` с установленным NumPy.

## Повторное обучение и полная проверка

Нужны данные и токенизатор серии 01, сохранённые модели целых предложений из серии 19 и закреплённый файл открытого SST test. Скрипт обучения запускает на MPS пары со случайным отбором. При полном повторе из корня отдельной копии сначала сохраните архивные файлы:

```bash
mkdir -p outputs/selection_sam_archive
mv results/selection_sam/runs results/selection_sam/orders results/selection_sam/evaluation outputs/selection_sam_archive/
```

Запустите обучение и последующую оценку:

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/23_selection_sam/run.py
python experiments/23_selection_sam/evaluate.py --sst-test /path/to/stsa.binary.test
```

Для полной сверки с локальными весами и пересчёта сводки:

```bash
python experiments/23_selection_sam/evaluate.py --sst-test /path/to/stsa.binary.test --verify-only
python experiments/23_selection_sam/summarize.py --sst-test /path/to/stsa.binary.test
python experiments/23_selection_sam/glue_clean.py --repo . --sst-test /path/to/stsa.binary.test --output /path/to/glue_clean.json
```

Последняя команда пересчитывает GLUE по общей очищенной маске. Подготовить случайные выборки заново в отдельном каталоге можно командой `python experiments/23_selection_sam/prepare.py --repo . --output /path/to/new_selections`.
