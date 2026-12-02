# Проверка SAM на DynaSent

[Протокол](PROTOCOL.md) и [результаты](../../results/dynasent_sam/REPORT.md) описывают пять пар уже обученных моделей. Метрики и прогнозы записаны в `results/dynasent_sam/`.

Скрипту нужны локальные чекпойнты серии 19 в `outputs/late_sam/checkpoints/`, данные и токенизатор серии 01, а также архив DynaSent v1.1 с контрольной суммой из `experiments/16_root_selection/dynasent_source.json`. Установите зависимости проекта и настройте локальный кэш модели.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/22_sam_dynasent/evaluate.py --archive /path/to/dynasent-v1.1.zip --verify-only
```

Команда проверяет файлы весов и заново вычисляет метрики из сохранённых логитов. Для повторного инференса используйте тот же вызов без `--verify-only`, указав новый каталог через `--output` и сначала запустив его с `--prepare-only`. Для CPU можно добавить `--device cpu`.
