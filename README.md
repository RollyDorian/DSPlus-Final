# Муза

Двухуровневая рекомендация музыкальных треков. Популярность, ALS, модели по альбомам и исполнителям и ItemKNN собирают кандидатов. CatBoost строит итоговый список из 20 треков.

## Данные

Исходные файлы `listens.parquet`, `likes.parquet`, `dislikes.parquet` и `item_features.parquet` лежат в корне учебного бакета `s3-ds-source`. Доступ выдаёт сниппет активации БД и S3 в Практикуме.

| Для локальных экспериментов | Локальный путь от корня репозитория |
|---|---|
| `likes.parquet`, `dislikes.parquet` из исходного бакета | `../data/prod/logs/` |
| `item_features.parquet` из исходного бакета | `../data/prod/catalog/` |
| Каталоги `train`, `val` и `test` из `dsplus-final/data/prod/recsys/candgen/` личного бакета | `../data/prod/recsys/candgen/` |

## Подготовка выборок

Запустите `ds_plus_final_EDA.ipynb` со Spark 3.3.2. В учебном JupyterLab исходные файлы читаются из `s3a://s3-ds-source` через Spark S3A. Задайте `MUZA_CANDGEN_ROOT` равным `s3a://<личный-бакет>/dsplus-final/data/prod/recsys/candgen`, чтобы сохранить выборки в S3. Для локального запуска укажите в `MUZA_SOURCE_ROOT` каталог с четырьмя исходными файлами. По умолчанию выборки сохраняются в `../data/prod/recsys/candgen/`. Последние ячейки прочитают сохранённые выборки и проверят границы дней и число строк.

| Выборка | Дни | Строки |
|---|---:|---:|
| `train` | 1–250 | 35 079 715 |
| `val` | 251–275 | 4 536 324 |
| `test` | 276–301 | 5 009 241 |

## Обучение и оценка

Для локального запуска нужен Python 3.10. Выполните команды в PowerShell из корня репозитория.

```powershell
python -m venv ..\.venv
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe -m jupyter lab
```

Для учебного MLflow перед запуском JupyterLab установите `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`. При запуске без URI тетрадь записывает эксперименты в локальный каталог `../data/prod/recsys/mlruns`.

Выполните `ds_plus_final_experiments.ipynb` сверху вниз. Генераторы учатся на `train`. Дни 251–263 дают метки для ранкера, дни 264–275 используются для выбора модели. Последняя проверка выполняется на `test`.

Таблица метрик сохраняется в `../data/prod/recsys/metrics.csv`. В `candgen/` лежит объединённый список кандидатов. В `ranker/` тетрадь сохраняет датасет ранкера, итоговые рекомендации, важность признаков, модель `catboost_best_model.pkl` и список признаков `ranker_features.json`. Для записи этих же артефактов в личный бакет задайте `MUZA_ARTIFACT_ROOT` как `s3://<личный-бакет>/dsplus-final/data/prod/recsys` и передайте S3-ключи через переменные окружения.

В контрольном запуске CatBoostRanker получил MAP@20 0,04038 на `test`, модель популярности - 0,01594. В итоговом Parquet 182 920 рекомендаций, по 20 для каждого из 9 146 пользователей.

## Пакетный расчёт

Тестовый экземпляр Airflow 2.10.5 загрузил `dags/recsys_batch_inference.py` из учебного GitLab. Для выполнения задач на worker нужны PySpark с подключением к S3A и библиотеки из `requirements.txt`.

В Airflow Variables укажите бакеты, исходные файлы и ключи объектов в личном бакете.

| Переменная | Значение |
|---|---|
| `s3_source_bucket_name` | `s3-ds-source` |
| `s3_bucket_name` | Имя личного бакета |
| `s3_access_key`, `s3_secret_key` | Ключи доступа к S3 |
| `s3_endpoint_url` | `https://storage.yandexcloud.net` |
| `s3_listens_path`, `s3_likes_path`, `s3_dislikes_path`, `s3_item_features_path` | `listens.parquet`, `likes.parquet`, `dislikes.parquet`, `item_features.parquet` соответственно |
| `s3_model_key`, `s3_features_path` | Ключи `catboost_best_model.pkl` и `ranker_features.json` из предыдущего этапа |
| `s3_recsys_work_dir` | Рабочий префикс, по умолчанию `data/recsys/batch` |
| `s3_published_recs_path` | Ключ итогового Parquet, по умолчанию `data/recsys/ranker/recommendations.parquet` |

DAG последовательно готовит историю, генерирует кандидатов, рассчитывает признаки и применяет ранкер. Настройки по умолчанию берут дни от `T-75` до `T-30` включительно, где `T` - последний день журнала. Порог допуска трека - 100 взаимодействий за это окно. После запуска проверьте в личном бакете `candgen_train/`, `all_candidates.parquet`, `ranker_features.parquet` в префиксе запуска и опубликованный Parquet по `s3_published_recs_path`. Итоговая таблица содержит `uid`, `item_id`, `rank`, `ranker_score`.

> **Комментарий для ревьюера.** Учебный Airflow импортирует DAG. Проверочный прогон останавливается в первой задаче `preprocess_data`, поскольку на worker отсутствует PySpark. Ошибка в логе — `ModuleNotFoundError: No module named 'pyspark'`.
>
> Предобработку полного журнала выполнили отдельно в учебном Spark. Parquet с 5 544 853 событиями сохранили в S3 и прочитали обратно. Объединение кандидатов, расчёт признаков и ранжирование проверили на синтетических данных. Поэтому для проверки приложены код DAG и результаты этих проверок.

Наблюдения по данным и результаты экспериментов собраны в `ds_plus_final_project.md`.
