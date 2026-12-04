# Дообучение ModernBERT на исходных выборках целых предложений и подфраз

Серия проверяет, можно ли увеличить accuracy при том же бюджете в 6 534 текста. В [протоколе](PROTOCOL.md) зафиксированы варианты, сиды, веса для оценки и итоговые сплиты. Исходные манифесты и контрольные суммы хранятся в [каталоге результатов](../../results/checkpoint_average).

Используйте окружение предыдущих серий и локальный кэш ModernBERT-base. Входные данные и токенизацию подготавливает `experiments/01_cpu_selection`. Для проверки архивного источника выборок нужен объект Git `9d77d3a12ea87749b4425f22a7159e496cb91498`. Файл открытого SST test должен совпадать с хэшем в `results/literature_strict/original_sst_manifest.json`.

Из корня репозитория:

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/17_checkpoint_average/run.py
python experiments/17_checkpoint_average/evaluate.py --sst-test /path/to/stsa.binary.test
python experiments/17_checkpoint_average/summarize.py
```

`run.py` последовательно запускает обучение по `plan.json`. Для каждого запуска сохраняются контрольные суммы весов и журнал обучения. Повторный запуск проверяет сохранённый результат и продолжает незавершённый с последнего чекпойнта. Веса и логи находятся в `outputs/checkpoint_average`.

`evaluate.py` проверяет все девять обучений перед первой оценкой, собирает усреднённые веса и сохраняет accuracy, macro-F1 и прогнозы по строкам. Для проверки готовых артефактов без повторного инференса используется флаг `--verify-only`. `summarize.py` формирует таблицы и парные разницы между запусками.

`prepare.py` позволяет повторно извлечь архивные выборки с помощью `--repo . --output results/checkpoint_average`. `average.py` отдельно усредняет веса двух снимков одной траектории.
