# Отбор длинных фраз и K-means

Сравниваем случайный отбор длинных фраз, случайного представителя кластера и ближайшего к центру. У трёх методов общие квоты по классу, длине и признаку целого предложения. [Протокол](PROTOCOL.md) описывает внутреннюю проверку по деревьям SST и пять сидов.

## Готовые результаты

[Отчёт](../../results/kmeans_comparison/REPORT.md) содержит accuracy и macro-F1 на GLUE, открытом SST и одной подвыборке Yelp при 64 и 512 токенах. Сводку и график можно пересобрать из готовых метрик командой `python experiments/15_kmeans/analyze.py`. Она записывает файлы в `results/kmeans_comparison`.

## Повторное обучение и оценка

Нужны данные и токенизатор серии 01, деревья SST серии 09, сохранённые внешние подвыборки серии 13 и MiniLM закреплённой ревизии. Для обучения и оценки нужен CUDA или MPS. В отдельной копии перед новым запуском сохраните исходные файлы в резервном каталоге:

```bash
mkdir -p outputs/kmeans_archive
mv results/kmeans_comparison/runs results/kmeans_comparison/external results/kmeans_comparison/selections outputs/kmeans_archive/
```

Для нового построения выборок, обучения и оценки из корня выполните:

```bash
python experiments/15_kmeans/prepare.py
python experiments/15_kmeans/audit_overlap.py
EXPERIMENT_PYTHON=python bash experiments/15_kmeans/run.sh
python experiments/15_kmeans/evaluate.py --sst-test /path/to/stsa.binary.test --imdb-source /path/to/imdb_test
python experiments/15_kmeans/verify.py --sst-test /path/to/stsa.binary.test --imdb-source /path/to/imdb_test
python experiments/15_kmeans/analyze.py
```

`--imdb-source` нужен общей загрузке закреплённых внешних данных. Результаты этой серии на внешних наборах относятся к SST и Yelp. Скрипт проверки сверяет прогнозы и веса в `outputs/kmeans_comparison`. Другие версии библиотек могут изменить кластеризацию.
