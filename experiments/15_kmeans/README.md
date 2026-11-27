# Сравнение отбора длинных фраз и K-means

Протокол находится в `PROTOCOL.md`, результаты — в `results/kmeans_comparison/REPORT.md`. Для воспроизведения нужны подготовленные данные и ModernBERT серии 01, деревья SST серии 09, зафиксированные Yelp и SST из серии 13 и веса MiniLM по указанной в скрипте ревизии.

```bash
python experiments/15_kmeans/prepare.py
python experiments/15_kmeans/audit_overlap.py
EXPERIMENT_PYTHON=python bash experiments/15_kmeans/run.sh
python experiments/15_kmeans/evaluate.py --sst-test /путь/к/sst_test.txt --imdb-source /путь/к/imdb_test
python experiments/15_kmeans/verify.py --sst-test /путь/к/sst_test.txt --imdb-source /путь/к/imdb_test
python experiments/15_kmeans/analyze.py
```

Веса и логи находятся в `outputs/kmeans_comparison`, индексы выборок и результаты — в `results/kmeans_comparison`. Пути к внешним источникам можно передать аргументами скриптам оценки и проверки. До повторной подготовки сохраните исходные выборки отдельно: переобучение и кластеризация на другом устройстве могут отличаться.
