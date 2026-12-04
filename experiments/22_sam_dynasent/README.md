# Проверка SAM на DynaSent

Оцениваем пять сохранённых пар AdamW и SAM из серии 19 на двух бинарных раундах DynaSent. Метрики — accuracy, macro-F1 и Brier. Условия и результаты приведены в [протоколе](PROTOCOL.md) и [отчёте](../../results/dynasent_sam/REPORT.md).

## Готовые результаты

[Сводка](../../results/dynasent_sam/summary.json), [метрики по сидам](../../results/dynasent_sam/per_seed.csv) и прогнозы входят в репозиторий. Из корня можно пересчитать сохранённые прогнозы командой `python scripts/verify_predictions.py` с установленным NumPy.

## Сверить чекпойнты или повторить оценку

Для проверки модели нужны чекпойнты серии 19 из `outputs/late_sam/checkpoints/`, данные и токенизатор серии 01 и архив DynaSent v1.1. Источник и хэш архива указаны в [манифесте](../16_root_selection/dynasent_source.json).

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/22_sam_dynasent/evaluate.py --archive /path/to/dynasent-v1.1.zip --verify-only
```

Для нового прогона укажите отдельный каталог `--output` и сначала запустите оценщик с `--prepare-only`. Затем повторите вызов с тем же каталогом без этого флага. Устройство задаётся через `--device mps`, `--device cuda` или `--device cpu`. Для повторного обучения моделей используйте [серию 19](../19_late_sam/PROTOCOL.md).
