# Контроль по независимым деревьям

Дизайн и ограничения — в `PROTOCOL.md`. Здесь переобучаются шесть моделей на точно тех же данных, что 0 и 111 пар серии 10, но эпоха выбирается по внутренней проверке из других исходных деревьев. Одна проверка используется для обоих вариантов seed. Итоговая оценка остаётся поисковой, так как все тесты ранее изучались.

```bash
python experiments/12_tree_validation/prepare.py
python -m unittest discover -s experiments/12_tree_validation -p 'test_*.py' -v
python experiments/12_tree_validation/audit_labels.py
python experiments/12_tree_validation/audit_external.py --sst-test /путь/к/stsa.binary.test --imdb-source /путь/к/imdb-test
EXPERIMENT_PYTHON=python bash experiments/12_tree_validation/run.sh
python experiments/12_tree_validation/evaluate.py --sst-test /путь/к/stsa.binary.test --imdb-source /путь/к/imdb-test
python experiments/12_tree_validation/verify.py --sst-test /путь/к/stsa.binary.test --imdb-source /путь/к/imdb-test
python experiments/12_tree_validation/compare_weights.py
python experiments/12_tree_validation/analyze.py
```

Скрипт обучения принимает явный файл новой внутренней проверки и проверяет его контрольную сумму и соответствие исходной обучающей выборке. Веса, временные optimizer и логи лежат в игнорируемом `outputs/tree_validation/`; для завершённых запусков сохраняется лучший checkpoint, а временные файлы удаляются только после проверки результата. Потребуются данные и модель серии 01 и локальные внешние тесты из прежних серий.
