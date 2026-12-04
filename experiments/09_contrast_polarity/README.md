# Целые предложения и подфразы с той же / противоположной тональностью

[Протокол](PROTOCOL.md) фиксирует подготовку и ограничения; результаты сохраняются в `results/contrast_polarity/`, тяжёлые веса и логи — в игнорируемой `outputs/contrast_polarity/`. Код и результаты остаются локальными до отдельной публикации.

- `prepare.py` сопоставляет исходные деревья SST и пары из исходной серии с 111 парами с нашим замороженным пулом, формирует три выборки на каждый из пяти seed и сохраняет аудит.
- `test_prepare.py` проверяет реальные поддеревья, метки, общие родители, фон, размер и баланс классов всех 15 выборок.
- `run.sh` обучает ModernBERT последовательно на каждом варианте; перед новым обучением проверяет заряд и свободное место. При повторном запуске готовые результаты пропускаются.
- `audit_external.py` проверяет совпадения с замороженными наборами и фиксирует одинаковые дополнительные очищенные срезы.
- `evaluate.py` оценивает все 15 сохранённых моделей на открытом SST binary test и IMDb, проверяя хэши исходных текстов, выборок и весов.
- `analyze.py` сверяет порядок и метки строк, заново вычисляет accuracy и macro-F1 и строит `REPORT.md`, `analysis.json`, `comparison.png`.
- `inputs/` содержит использованные исходные деревья и результаты просмотра кандидатов из исходной серии с 111 парами; источники и хэши записаны в протоколе и манифестах.

Нужны подготовленные данные и модель серии 01, Python с пакетами корневого `requirements.txt` и подходящий PyTorch. Веса и локальные данные не входят в Git. Команды из корня репозитория:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/09_contrast_polarity/prepare.py
python -m unittest discover -s experiments/09_contrast_polarity -p 'test_*.py' -v
python experiments/09_contrast_polarity/audit_external.py --sst-test /путь/к/stsa.binary.test --imdb-source /путь/к/imdb-test
EXPERIMENT_PYTHON=python bash experiments/09_contrast_polarity/run.sh
python experiments/09_contrast_polarity/evaluate.py --sst-test /путь/к/stsa.binary.test --imdb-source /путь/к/imdb-test
python experiments/09_contrast_polarity/analyze.py --sst-test /путь/к/stsa.binary.test --imdb-source /путь/к/imdb-test
```

Для оценки нужны сохранённые веса всех 15 моделей, проверенные по хэшу исходные SST и IMDb. При повторном полном обучении используйте отдельную копию результатов и каталога весов: завершённые записи иначе будут пропущены. Данные для внешней проверки уже использовались в проекте и не являются новым слепым тестом.
