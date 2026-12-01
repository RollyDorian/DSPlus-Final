"""Airflow-callable этапы batch-инференса рекомендательной системы"""

from __future__ import annotations

import logging

from .config import Settings

logger = logging.getLogger(__name__)


def preprocess_data(settings: Settings | None = None, run_id: str | None = None):
    """Готовит историю взаимодействий для генерации кандидатов"""
    from .preprocessing import create_spark_session, run_preprocessing

    settings = (settings or Settings()).for_run(run_id)
    spark = create_spark_session(
        s3_endpoint=settings.s3_endpoint_url,
        s3_access_key=settings.s3_access_key,
        s3_secret_key=settings.s3_secret_key,
    )
    logger.info("Spark session created")

    try:
        return run_preprocessing(
            spark=spark,
            listens_uri=(
                f"s3a://{settings.source_bucket}/"
                f"{settings.listens_path}"
            ),
            item_features_uri=(
                f"s3a://{settings.source_bucket}/"
                f"{settings.item_features_path}"
            ),
            train_uri=(
                f"s3a://{settings.s3_bucket}/"
                f"{settings.train_path}"
            ),
            history_start_days_ago=(
                settings.history_start_days_ago
            ),
            history_end_days_ago=(
                settings.history_end_days_ago
            ),
            min_item_interactions=(
                settings.min_item_interactions
            ),
        )
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception:
                logger.exception(
                    "Spark JVM already stopped; ignoring stop error"
                )

def generate_candidates(settings: Settings | None = None, run_id: str | None = None):
    """Обучает генераторы, объединяет их рекомендации и пишет кандидатов в S3."""
    from pyspark.sql import functions as F

    from .candidate_generators import merge_candidates
    from .io_utils import read_table, write_table
    from .models import (
        ALSRecommender,
        AlbumArtistRecommender,
        InteractionItemKNNRecommender,
        PopularRecommender,
    )
    from .preprocessing import create_spark_session

    settings = (settings or Settings()).for_run(run_id)
    spark = create_spark_session(
        s3_endpoint=settings.s3_endpoint_url,
        s3_access_key=settings.s3_access_key,
        s3_secret_key=settings.s3_secret_key,
    )
    train_uri = f's3a://{settings.s3_bucket}/{settings.train_path}'
    logger.info('Reading train through Spark: %s', train_uri)
    try:
        events = spark.read.parquet(train_uri)
        first = events.select('history_cutoff').first()
        if first is None:
            raise ValueError('История генераторов пуста')
        cutoff = first.history_cutoff
        users = sorted(row.uid for row in events.select('uid').distinct().collect())
        train = events.where(F.col('target') == 1).groupBy('uid', 'item_id').agg(
            F.count('*').cast('int').alias('weight'),
            F.max('timestamp').alias('timestamp'),
        ).orderBy('uid', 'item_id').toPandas()
    finally:
        spark.stop()

    if train.empty:
        raise ValueError('В истории генераторов нет положительных взаимодействий')
    logger.info('Loaded %d positive pairs for %d users', len(train), len(users))
    items = read_table(
        settings.source_bucket, settings.item_features_path,
        columns=['item_id', 'album_id', 'artist_id'],
    )
    dislikes = read_table(
        settings.source_bucket, settings.dislikes_path,
        columns=['uid', 'item_id', 'timestamp'],
    )
    keys = ['uid', 'item_id']
    blocked = dislikes.loc[dislikes['timestamp'] < cutoff, keys].drop_duplicates()
    blocked = blocked.assign(blocked=True)
    models = {
        'popular': PopularRecommender(weight_col='weight'),
        'als': ALSRecommender(weight_col='weight', random_state=settings.random_state),
        'album_artist': AlbumArtistRecommender(),
        'itemknn': InteractionItemKNNRecommender(binary=True, batch_size=16),
    }

    all_recs = []
    source_names = tuple(models)
    for model_name in source_names:
        model = models.pop(model_name)
        model.fit(train, items if model_name == 'album_artist' else None)
        # Для каждой модели соберите рекомендации
        recs = model.recommend(users, n_recommendations=2 * settings.top_k_candidates)
        recs = recs.merge(blocked, on=keys, how='left', validate='m:1')
        recs = recs.loc[recs['blocked'].isna()].drop(columns='blocked')
        recs = recs.sort_values(['uid', 'rank', 'item_id']).drop_duplicates(keys)
        recs = recs.groupby('uid').head(settings.top_k_candidates).copy()
        recs['rank'] = recs.groupby('uid').cumcount() + 1

        # Добавьте поле source (аналогично логике из урока 4)
        recs['source'] = model_name
        all_recs.append(recs)
        logger.info('Source %s: %d candidates', model_name, len(recs))

    del model, train
    candidates = merge_candidates(all_recs, source_names)
    logger.info('Combined candidate rows: %d', len(candidates))
    return write_table(candidates, settings.s3_bucket, settings.candidates_path)


def build_ranker_features(settings: Settings | None = None, run_id: str | None = None):
    """Строит таблицу признаков ранжировщика и сохраняет её в S3"""
    import numpy as np

    from .features import build_ranker_table
    from .io_utils import load_json, read_table, write_table

    settings = (settings or Settings()).for_run(run_id)
    candidates = read_table(
        settings.s3_bucket,
        str(settings.candidates_path),
    )

    train = read_table(
        settings.s3_bucket,
        str(settings.train_path),
        columns=['uid', 'item_id', 'timestamp', 'history_cutoff'],
    )

    likes = read_table(
        settings.source_bucket,
        str(settings.likes_path),
        columns=['uid', 'item_id', 'timestamp'],
    )

    model_features = load_json(settings.s3_bucket, settings.model_features_path)
    catalog_columns = ['item_id', 'track_length_seconds', 'album_id', 'artist_id']
    if settings.embedding_col in model_features:
        catalog_columns.append(settings.embedding_col)
    item_features = read_table(
        settings.source_bucket, settings.item_features_path, columns=catalog_columns
    )
    table = build_ranker_table(
        candidates=candidates,
        train=train,
        likes=likes,
        popularity_window_days=settings.popularity_window_days,
        item_features=item_features,
        history_cutoff=int(train['history_cutoff'].iloc[0]) if not train.empty else None,
    )
    if settings.embedding_col in table and not table.empty:
        example = next((value for value in item_features[settings.embedding_col]
                        if isinstance(value, (list, np.ndarray)) and len(value)), None)
        if example is None:
            raise ValueError(f'В каталоге нет векторов {settings.embedding_col}')
        missing_vector = np.zeros(len(example), dtype=np.float32)
        table[settings.embedding_col] = table[settings.embedding_col].map(
            lambda value: value if isinstance(value, (list, np.ndarray)) else missing_vector
        )
    for column in table.columns[table.isna().any()]:
        if column.startswith('score_'):
            table[column] = table[column].fillna(0)
        elif column.startswith('rank_'):
            table[column] = table[column].fillna(2 * settings.top_k_candidates)

    logger.info(
        "Ranker table built: rows=%d, columns=%d, memory=%.2f MB",
        len(table),
        len(table.columns),
        table.memory_usage(deep=True).sum() / 1024**2,
    )

    return write_table(
        table,
        settings.s3_bucket,
        str(settings.ranker_table_path),
    )


def rerank_candidates(settings: Settings | None = None, run_id: str | None = None):
    """Загружает модель, ранжирует кандидатов и публикует рекомендации"""
    from .io_utils import load_json, load_pickle, read_table, write_table
    from .ranking import rerank

    settings = (settings or Settings()).for_run(run_id)
    table = read_table(
        settings.s3_bucket,
        str(settings.ranker_table_path),
    )

    model = load_pickle(
        settings.s3_bucket,
        str(settings.model_path),
    )

    features = load_json(
        settings.s3_bucket,
        str(settings.model_features_path),
    )

    uses_embeddings = settings.embedding_col in features
    if settings.use_embeddings is not None and settings.use_embeddings != uses_embeddings:
        raise ValueError('use_embeddings не совпадает со списком признаков модели')
    embedding = settings.embedding_col if uses_embeddings else None

    recs = rerank(
        model,
        table,
        features,
        settings.top_k_final,
        settings.model_type or ('classifier' if hasattr(model, 'predict_proba') else 'ranker'),
        embedding,
    )
    logger.info('Final recommendations: %d rows for %d users', len(recs), recs['uid'].nunique())

    return write_table(
        recs,
        settings.s3_bucket,
        str(settings.published_recs_path),
    )
