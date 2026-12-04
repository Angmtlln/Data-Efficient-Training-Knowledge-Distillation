# Повтор серий 01–03

В [таблице по запускам](../results/analysis/all_runs.csv) сохранены метрики для 84 обучений. Соответствие папок и полей `part` указано в [каталоге](../experiments/README.md).

## Пересчитать метрики из сохранённых прогнозов

Используйте Python 3.11–3.12. Команды выполняются из корня репозитория.

```bash
python -m pip install -r requirements.txt
python experiments/02_hypotheses/code/download_data.py
python scripts/analyze_all.py --dataset experiments/02_hypotheses/data/sst2
python scripts/selection_evidence.py --dataset experiments/02_hypotheses/data/sst2
```

Скрипты скачивают закреплённый снимок SST-2, сверяют его и пересчитывают accuracy и F1. После пересчёта можно обновить исторический отчёт командой `python scripts/build_all_report.py`. Она обновляет `REPORT.md` и карточки методов. Для общей таблицы используйте `python scripts/build_summary.py`.

## Повторить обучение на сохранённых индексах

Установите сборку PyTorch, подходящую для GPU. Версии библиотек отдельных запусков записаны в `environment.json` рядом с прогнозами.

```bash
python experiments/03_followups/code/download_data.py
python experiments/03_followups/code/tokenize_data.py
python scripts/run_queue.py --part 03_followups --output outputs/part3 --local local_checkpoints/part3 --dry-run
python scripts/run_queue.py --part 03_followups --methods forget_random --seeds 202 --output outputs/part3 --local local_checkpoints/part3 --pilot
```

`--dry-run` перечисляет запуски. `--pilot` выполняет короткое обучение. Без этих параметров очередь запускает указанную серию. Подставьте `01_cpu_selection` или `02_hypotheses` и отдельную папку вывода, чтобы повторить ранние серии. Сиды первых двух серий — 17, 42 и 101, третьей — 202, 303 и 404. При повторном запуске очередь пропускает готовые обучения и восстанавливает незавершённое по чекпойнту.
