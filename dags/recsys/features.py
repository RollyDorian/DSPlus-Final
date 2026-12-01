"""Исторические признаки для пакетного ранжирования кандидатов."""

from __future__ import annotations

import pandas as pd

ITEM_COLUMNS = [
    "item_id", "track_length_seconds", "album_id", "artist_id", "item_embedding"
]


def build_ranker_table(
    candidates: pd.DataFrame,
    train: pd.DataFrame,
    likes: pd.DataFrame,
    popularity_window_days: int = 30,
    *,
    item_features: pd.DataFrame | None = None,
    history_cutoff: int | None = None,
) -> pd.DataFrame:
    """Добавляет item/user/history-признаки к кандидатам."""
    if train.empty:
        raise ValueError('История для расчёта признаков пуста')
    catalog = train if item_features is None else item_features
    item_cols = [column for column in ITEM_COLUMNS if column in catalog.columns]
    items = catalog[item_cols].drop_duplicates('item_id')
    result = candidates.merge(items, on='item_id', how='left', validate='m:1')

    # Реализуйте логику расчета дополнительных признаков
    # Переиспользуйте свой код из тетрадки Jupyter в уроке 4
    seconds_in_day = 86_400
    cutoff = history_cutoff
    if cutoff is None:
        cutoff = (int(train['timestamp'].max()) // seconds_in_day + 1) * seconds_in_day
    recent = train.loc[train['timestamp'] >= cutoff - popularity_window_days * seconds_in_day]
    result['item_unique_users_last_30d'] = result['item_id'].map(
        recent.groupby('item_id')['uid'].nunique()
    ).fillna(0)
    result['item_unique_users_all_time'] = result['item_id'].map(
        train.groupby('item_id')['uid'].nunique()
    ).fillna(0)
    result['unique_listened_tracks_before'] = result['uid'].map(
        train.groupby('uid')['item_id'].nunique()
    ).fillna(0)

    artists = items[['item_id', 'artist_id']].dropna(subset=['artist_id'])
    artists = artists.loc[artists['artist_id'] != -1]
    prior_artists = train[['uid', 'item_id']].merge(artists, on='item_id')
    result['artist_unique_users_all_time'] = result['artist_id'].map(
        prior_artists.groupby('artist_id')['uid'].nunique()
    ).fillna(0)

    prior_likes = likes.loc[likes['timestamp'] < cutoff, ['uid', 'item_id']]
    artist_likes = (
        prior_likes.merge(artists, on='item_id')
        .groupby(['uid', 'artist_id'], as_index=False)['item_id'].nunique()
        .rename(columns={'item_id': 'liked_tracks_by_artist_before'})
    )
    result = result.merge(artist_likes, on=['uid', 'artist_id'], how='left', validate='m:1')
    result['liked_tracks_by_artist_before'] = result['liked_tracks_by_artist_before'].fillna(0)
    return result
