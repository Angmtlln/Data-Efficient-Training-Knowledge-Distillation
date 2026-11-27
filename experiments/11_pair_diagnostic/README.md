# Диагностика контрастных и неконтрастных фраз

Замороженный протокол — `PROTOCOL.md`, связь с литературой — `RESEARCH.md`; результаты и ограничения — `results/pair_diagnostic/REPORT.md`. Исходные деревья взяты из указанного в протоколе коммита и сохранены в `inputs/`.

Из корня проекта, при подготовленных данных серии 01 и 15 сохранённых checkpoint серии 09:

```bash
python experiments/11_pair_diagnostic/prepare.py
python -m unittest discover -s experiments/11_pair_diagnostic -p 'test_*.py' -v
python experiments/11_pair_diagnostic/evaluate.py
python experiments/11_pair_diagnostic/audit_labels.py
python experiments/11_pair_diagnostic/audit_pool.py
python experiments/11_pair_diagnostic/audit_tree_conflicts.py
python experiments/11_pair_diagnostic/audit_test_exposure.py --sst-test /путь/к/stsa.binary.test
python experiments/11_pair_diagnostic/analyze.py
python experiments/11_pair_diagnostic/exploratory_filter.py
python experiments/11_pair_diagnostic/bootstrap.py
python experiments/11_pair_diagnostic/stratify.py
python experiments/11_pair_diagnostic/plot.py
python experiments/11_pair_diagnostic/prepare_review.py
```

Подготовка фиксирует наборы без использования ответов; оценка проверяет контрольные суммы выборок, датасета и старых моделей. Дополнительные анализы после `analyze.py` придуманы после просмотра результатов, он не заменяет исходный набор.

`prepare_review.py` создаёт две одинаковые формы для независимой ручной разметки 30 случайных тестовых деревьев (90 перемешанных фраз). В формах нет меток SST, ролей и ответов моделей; ключ лежит отдельно в `results/pair_diagnostic/review_key.json`. Это ещё не результаты ручной проверки. Сначала каждому разметчику следует независимо присвоить каждой фразе positive / negative / neutral / unclear и указать уверенность; затем сопоставить ответы и разобрать разногласия. Отбор формы проведён после первичной оценки, поэтому последующую проверку следует описывать как дополнительную, без утверждения о новом скрытом тесте.
