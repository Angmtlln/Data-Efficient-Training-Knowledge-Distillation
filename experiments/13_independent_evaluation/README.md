# Человеческие контрфактические пары и новый внешний домен

Условия, ограничения меток и порядок фиксации данных — в `PROTOCOL.md`. Данные берутся из закреплённых версий опубликованных источников; отзывы и токенизированные тексты не сохраняются в Git. Результаты — `results/independent_evaluation/REPORT.md`.

Из корня репозитория при подготовленных модели и данных серий 01, 10 и 12 и сохранённых 21 checkpoint:

```bash
python experiments/13_independent_evaluation/download.py --sources /путь/к/источникам
python experiments/13_independent_evaluation/prepare.py --sources /путь/к/источникам --yelp-test /путь/к/test.parquet --imdb-source /путь/к/imdb-test --sst-test /путь/к/stsa.binary.test
python -m unittest discover -s experiments/13_independent_evaluation -p 'test_*.py' -v
python experiments/13_independent_evaluation/evaluate.py --check-only
python experiments/13_independent_evaluation/evaluate.py
python experiments/13_independent_evaluation/analyze.py
```

`download.py` выводит путь к Yelp parquet в кэше Hugging Face и сверяет контрольные суммы. `prepare.py` фиксирует общие маски пересечений, индексы сбалансированной подвыборки и токены в игнорируемом `outputs/`. Повторная оценка пропускает уже проверенные результаты; для сравнения понадобятся веса и контрольные суммы предшествующих серий. Очищенные срезы не гарантируют отсутствия всех пересечений или данных в предобучении.
