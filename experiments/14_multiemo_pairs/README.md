# Проверка на предложениях внутри отзывов MultiEmo

Сначала прочитайте `PROTOCOL.md`. Скачать `multiemo.zip` с [CLARIN-PL](https://clarin-pl.eu/dspace/handle/11321/798), сверить SHA-256 и подготовить данные:

```bash
python experiments/14_multiemo_pairs/experiment.py prepare --archive /path/to/multiemo.zip
python experiments/14_multiemo_pairs/experiment.py run
python experiments/14_multiemo_pairs/experiment.py analyze
```

Нужны исходные локальные модели предыдущих серий и окружение проекта. Английские тексты переведены машиной с польского; отдельно они людьми не размечались. Сырые тексты и веса в Git не включены.
