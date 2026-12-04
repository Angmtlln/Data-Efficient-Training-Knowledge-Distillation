# Отбор целых предложений и подфраз SST-2

[Протокол](PROTOCOL.md) описывает три варианта отбора, общую валидацию и правило сравнения. Используются исходные веса и токенизация ModernBERT серии 01 и размеченные деревья серии 09. План, воспроизводимые индексы и результаты находятся в `results/root_selection`. Локальные логи и веса лучших эпох сохраняются в `outputs/root_selection`.

Из корня репозитория в установленном окружении проекта:

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/16_root_selection/prepare.py --check-only
python experiments/16_root_selection/run.py
python experiments/16_root_selection/evaluate.py --sst-test /path/to/stsa.binary.test
python experiments/16_root_selection/evaluate.py --sst-test /path/to/stsa.binary.test --verify-only
```

Проверка восстанавливает все выборки из исходных данных и сравнивает с сохранёнными индексами и хэшами. Новый план без сохранённых индексов создаётся командой `prepare.py` без флага. `run.py` продолжает прерванные обучения из локальных чекпоинтов и пропускает завершённые. Внешняя оценка требует исходного открытого SST test с контрольной суммой из `results/literature_strict/original_sst_manifest.json` и сверяет веса, предсказания и метрики. Для DynaSent используется отдельная [инструкция](DYNASENT.md).
