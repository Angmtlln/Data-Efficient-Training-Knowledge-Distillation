# Отбор по мотивам статей после очистки пула

Сравниваем восемь способов выбрать 6 534 строки SST-2, по три сида на способ. Перед отбором исключаем точные совпадения и общие 8-граммы с оценочными наборами. Более короткие сходства и связи между частями одного предложения могут сохраниться. Идеи методов описаны в [обзоре литературы](LITERATURE.md), условия — в [протоколе](PROTOCOL.md).

## Готовые результаты

[Отчёт](../../results/literature_strict/REPORT.md) включает GLUE validation, открытый SST и IMDb. В [каталоге результатов](../../results/literature_strict/) сохранены индексы выборок, прогнозы, метрики, хэши и аудиты. Оценочные наборы уже использовались в проекте, а совпадения с предобучением неизвестны.

Для чтения отчёта достаточно файлов в Git. Из корня рабочей копии можно вызвать `python experiments/07_literature_strict/report.py`, чтобы перестроить отчёт из готовых аналитических файлов. Полный `analyze.py` также проверяет контрольные суммы весов, поэтому для него нужны локальные чекпойнты.

## Повторное обучение и внешняя оценка

Работайте из корня отдельной рабочей копии. Используйте Python 3.11–3.12, [зависимости проекта](../../requirements.txt) и PyTorch для CUDA или Apple MPS. На MPS установите `PYTORCH_ENABLE_MPS_FALLBACK=1`. При смене устройства результаты могут измениться.

```bash
python experiments/01_cpu_selection/code/download_data.py
python experiments/01_cpu_selection/code/tokenize_data.py
```

Индексы входят в репозиторий. Чтобы построить их заново, последовательно запустите в серии `prepare.py`, `prepare_gsnr.py`, `audit_roots.py` и `prepare_roots.py`. Команды обновляют индексы и аудиты в `results/literature_strict`. Градиентная оценка и целые предложения описаны в [протоколе градиентов](PROTOCOL_GSNR.md) и [протоколе структуры](PROTOCOL_ROOTS.md).

Для полного повтора сохраните исходные файлы отдельно. Очередь пропускает готовые запуски, а Git хранит их метрики без чекпойнтов:

```bash
mkdir -p outputs/original_results
mv results/literature_strict/runs results/literature_strict/imdb_holdout_runs results/literature_strict/original_sst_runs results/literature_strict/checkpoint_integrity.json outputs/original_results/
```

Для запуска 24 обучений и оценки IMDb укажите путь к тестовым данным. Манифест сверяет их хэш.

```bash
export IMDB_SOURCE=/path/to/imdb-test
python -c 'import os; from datasets import load_dataset; load_dataset("stanfordnlp/imdb", revision="e6281661ce1c48d982bc483cf8a173c1bbeb5d31", split="test").save_to_disk(os.environ["IMDB_SOURCE"])'
export EXPERIMENT_PYTHON=python
bash experiments/07_literature_strict/run_all.sh
```

На Mac очередь проверяет питание перед каждым заданием. Переменная `EXPERIMENT_ALLOW_BATTERY=1` разрешает запуск при заряде от 40%. Условия оценки открытого SST и хэш исходного файла указаны в [протоколе SST test](PROTOCOL_SST_TEST.md).

```bash
export ORIGINAL_SST_TEST=/path/to/stsa.binary.test
bash experiments/07_literature_strict/finalize_original_sst.sh
```

Для проверки кода отбора, контрольных сумм и построения отчёта можно выполнить `python -m unittest discover -s experiments/07_literature_strict -p 'test_*.py' -v`.
