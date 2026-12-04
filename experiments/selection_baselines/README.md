# Основная серия отбора SST-2

Сравниваем случайный отбор, длину, целые предложения, оценки качества и трудности, разнообразие и гибриды. Базовый бюджет дообучения ModernBERT-base составляет 6 534 строки. Отдельно проверяем другие бюджеты и дистилляцию.

## Готовые результаты

- [Отчёт](../../results/selection_baselines/REPORT.md) содержит сравнения, графики и ограничения.
- [Сводка](../../results/selection_baselines/summary.csv) содержит средние accuracy и F1 положительного класса. [Результаты запусков](../../results/selection_baselines/results.csv) позволяют найти отдельный сид.
- [Сохранённые индексы](../../results/selection_baselines/subsets/) задают обучающие подмножества. Сплиты и правила интерпретации описаны в [общем протоколе](../../docs/protocol.md).

Эти файлы можно читать без установки зависимостей. Проверка общей таблицы описана в [каталоге результатов](../../results/README.md).

## Повторное обучение

В отдельной рабочей копии перейдите в `experiments/selection_baselines`. Для этого кода используется Python 3.11 и PyTorch с CUDA 12.8. Зависимости версии эксперимента указаны в [pyproject.toml](pyproject.toml) и [uv.lock](uv.lock).

```bash
uv sync
uv run python scripts/download_models.py
uv run python scripts/prepare_data.py
```

Команда ниже повторяет один запуск на сохранённых индексах. Вторая обучает модель на всём пуле и записывает динамику обучения для расчёта показателей трудности.

```bash
uv run python -m src.train --subset random_s0 --seed 0
uv run python -m src.train --subset full --seed 0 --log-dynamics
```

Если нужны новые случайные подмножества, `uv run python -m src.selection.random_baseline --seeds 0 1 2 3 4` записывает соответствующие файлы индексов. Учебные запуски дописывают строки в `results/selection_baselines/results.csv`. Итоговая метрика берётся с эпохи, выбранной по внутренней валидации. Модели и подготовленные датасеты загружаются отдельно.
