"""Применение обученной модели ранжирования к пулу кандидатов"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import Pool


def rerank(
    model,
    candidates: pd.DataFrame,
    feature_columns: list[str],
    k: int = 20,
    model_type: str = "classifier",
    embedding_col: str | None = None,
) -> pd.DataFrame:
    """Считает score модели и возвращает топ-K объектов каждого пользователя"""
    if k <= 0:
        raise ValueError("K должен быть положительным")

    missing = set(feature_columns) - set(candidates.columns)
    if missing:
        raise ValueError(f"Не найдены признаки модели: {sorted(missing)}")
    if candidates.empty:
        return candidates[['uid', 'item_id']].assign(
            rank=pd.Series(dtype='int64'), ranker_score=pd.Series(dtype='float64')
        )

    pool_args = {"data": candidates[feature_columns]}
    if embedding_col:
        vectors = pool_args['data'][embedding_col]
        example = next((value for value in vectors if isinstance(value, (list, np.ndarray))), None)
        if example is None:
            raise ValueError(f'Нельзя определить размер эмбеддинга из {embedding_col}')
        missing_vector = np.zeros(len(example), dtype=np.float32)
        pool_args['data'] = pool_args['data'].assign(
            **{embedding_col: vectors.map(
                lambda value: np.asarray(value, dtype=np.float32)
                if isinstance(value, (list, np.ndarray)) else missing_vector
            )}
        )
        pool_args["embedding_features"] = [embedding_col]

    pool = Pool(**pool_args)
    result = candidates[["uid", "item_id"]].copy()
    if model_type == "ranker":
        result["ranker_score"] = model.predict(pool)
    elif model_type == "classifier":
        result["ranker_score"] = model.predict_proba(pool)[:, 1]
    else:
        raise ValueError(f"Неизвестный model_type: {model_type}")

    result = result.sort_values(
        ["uid", "ranker_score", "item_id"], ascending=[True, False, True]
    )
    result["rank"] = result.groupby("uid").cumcount() + 1
    return result.loc[
        result["rank"] <= k,
        ["uid", "item_id", "rank", "ranker_score"],
    ]
