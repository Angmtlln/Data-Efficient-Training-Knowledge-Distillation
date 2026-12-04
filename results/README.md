# Результаты

[Общая таблица](summary.csv) собирает метрики из исходных таблиц и подписывает протоколы, сплиты и варианты F1. [Итоговый отчёт](../docs/final_report.md) объясняет, какие сравнения поддерживают выводы.

Код и протокол каждой серии доступны в [каталоге экспериментов](../experiments/README.md). Результаты первых трёх серий хранятся в [таблице по запускам](analysis/all_runs.csv) и в общих папках `raw/`, `selections/` и `executed_code/`.

Проверка из корня репозитория:

```bash
python3 scripts/artifacts.py verify
python3 scripts/build_summary.py --check
```
