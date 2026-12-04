# 0, 62 и 111 контрастных подфраз

Протокол — `PROTOCOL.md`; результаты — `results/contrast_dose/REPORT.md`. Нужны подготовленные данные и исходная модель серии 01, а для внешней оценки — прежние замороженные наборы SST test и IMDb. Веса лежат в игнорируемом `outputs/`.

```bash
python experiments/10_contrast_dose/prepare.py
python experiments/10_contrast_dose/pair_audit.py
python experiments/10_contrast_dose/audit_validation.py
python experiments/10_contrast_dose/audit_tree_validation.py
python experiments/10_contrast_dose/audit_tree_validation.py --study polarity  # аудит прошлой серии
python -m unittest discover -s experiments/10_contrast_dose -p 'test_*.py' -v
python experiments/10_contrast_dose/external.py audit --sst-test /путь/к/stsa.binary.test --imdb-source /путь/к/imdb-test
python experiments/10_contrast_dose/pair_evaluate.py audit
EXPERIMENT_PYTHON=python bash experiments/10_contrast_dose/run.sh
python experiments/10_contrast_dose/external.py evaluate --sst-test /путь/к/stsa.binary.test --imdb-source /путь/к/imdb-test
python experiments/10_contrast_dose/analyze.py
python experiments/10_contrast_dose/pair_evaluate.py evaluate
python experiments/10_contrast_dose/pair_evaluate.py analyze
```

Очередь пропускает завершённые запуски; для каждого проверенного завершённого запуска очищает временные optimizer и промежуточные checkpoint, сохраняя лучшую модель. Предыдущие эксперименты не изменяются. Все используемые для сравнения seed и правила заданы до обучения.
