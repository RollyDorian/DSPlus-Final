"""Централизованная конфигурация batch-инференса через Airflow Variables"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256

from airflow.models import Variable


@dataclass(frozen=True)
class Settings:
    """Неизменяемые настройки путей, окон данных и параметров моделей"""

    s3_bucket: str = field(default_factory=lambda: Variable.get('s3_bucket_name'))
    s3_source_bucket: str | None = field(
        default_factory=lambda: Variable.get('s3_source_bucket_name', default_var=None)
    )
    s3_access_key: str | None = field(
        default_factory=lambda: Variable.get('s3_access_key', default_var=None)
    )
    s3_secret_key: str | None = field(
        default_factory=lambda: Variable.get('s3_secret_key', default_var=None)
    )
    s3_endpoint_url: str | None = field(
        default_factory=lambda: Variable.get('s3_endpoint_url', default_var=None)
    )

    listens_path: str = field(
        default_factory=lambda: Variable.get('s3_listens_path', default_var='data/logs/listens.parquet')
    )
    likes_path: str = field(
        default_factory=lambda: Variable.get('s3_likes_path', default_var='data/logs/likes.parquet')
    )
    dislikes_path: str = field(
        default_factory=lambda: Variable.get('s3_dislikes_path', default_var='data/logs/dislikes.parquet')
    )
    item_features_path: str = field(
        default_factory=lambda: Variable.get('s3_item_features_path', default_var='data/catalog/item_features.parquet')
    )
    work_dir: str = field(
        default_factory=lambda: Variable.get('s3_recsys_work_dir', default_var='data/recsys/batch')
    )
    model_path: str = field(
        default_factory=lambda: Variable.get(
            's3_model_key', default_var='data/prod/recsys/ranker/catboost_best_model.pkl'
        )
    )
    model_features_path: str = field(
        default_factory=lambda: Variable.get(
            's3_features_path', default_var='data/prod/recsys/ranker/ranker_features.json'
        )
    )
    published_recs_path: str = field(
        default_factory=lambda: Variable.get(
            's3_published_recs_path', default_var='data/recsys/ranker/recommendations.parquet'
        )
    )

    history_start_days_ago: int = field(
        default_factory=lambda: int(Variable.get('recsys_history_start_days_ago', default_var=75))
    )
    history_end_days_ago: int = field(
        default_factory=lambda: int(Variable.get('recsys_history_end_days_ago', default_var=30))
    )
    min_item_interactions: int = field(
        default_factory=lambda: int(Variable.get('recsys_min_item_interactions', default_var=100))
    )
    top_k_candidates: int = field(
        default_factory=lambda: int(Variable.get('recsys_top_k_candidates', default_var=100))
    )
    top_k_final: int = field(
        default_factory=lambda: int(Variable.get('recsys_top_k_final', default_var=20))
    )
    popularity_window_days: int = field(
        default_factory=lambda: int(Variable.get('recsys_popularity_window_days', default_var=30))
    )
    random_state: int = field(
        default_factory=lambda: int(Variable.get('recsys_random_state', default_var=42))
    )
    model_type: str | None = field(
        default_factory=lambda: Variable.get('recsys_model_type', default_var=None)
    )
    use_embeddings: bool | None = field(default_factory=lambda: Variable.get(
        'recsys_use_embeddings', default_var=None, deserialize_json=True,
    ))
    embedding_col: str = field(
        default_factory=lambda: Variable.get('recsys_embedding_col', default_var='item_embedding')
    )

    def __post_init__(self):
        if not 1 <= self.top_k_final <= 20:
            raise ValueError('recsys_top_k_final должен быть в диапазоне от 1 до 20')
        if self.top_k_candidates < self.top_k_final:
            raise ValueError('Количество кандидатов должно быть не меньше размера итогового списка')

    @property
    def source_bucket(self) -> str:
        return self.s3_source_bucket or self.s3_bucket

    def for_run(self, run_id: str | None):
        if run_id is None:
            return self
        suffix = sha256(run_id.encode('utf-8')).hexdigest()[:20]
        return replace(self, work_dir=f'{self.work_dir.rstrip("/")}/{suffix}')

    @property
    def train_path(self) -> str:
        """Префикс обучающей части взаимодействий"""
        return f"{self.work_dir}/candgen_train"

    @property
    def candidates_path(self) -> str:
        """Путь объединённого пула кандидатов"""
        return f"{self.work_dir}/all_candidates.parquet"

    @property
    def ranker_table_path(self) -> str:
        """Путь таблицы признаков ранжировщика"""
        return f"{self.work_dir}/ranker_features.parquet"
