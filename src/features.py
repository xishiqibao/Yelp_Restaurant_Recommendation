"""Causal review/tip features; no feature cache or test-period parsing."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import ROOT, rebuild
from .project import load_json


def history_features(events, queries, key, prefix, ratings=True):
    """Strictly earlier event windows, including all earlier repeats.

    Searchsorted at the LEFT edge of timestamp blocks prevents tied outcomes
    entering one another's features. Query rows need not be observed events.
    """
    names = ['count', 'days_since_last', 'count_180d', 'count_365d']
    if ratings:
        names += ['like_180d', 'like_365d', 'stars_180d', 'stars_365d',
                  'last_timestamp_stars', 'ew_count', 'ew_like', 'ew_stars']
    out = pd.DataFrame(np.nan, index=queries.index, columns=[prefix + n for n in names])
    relevant = events[events[key].isin(set(queries[key]))]
    groups = {k: g.sort_values(['date'], kind='stable') for k, g in relevant.groupby(key, sort=False)}
    day = 86400 * 1e9
    for entity, q in queries.groupby(key, sort=False):
        if entity not in groups:
            out.loc[q.index, prefix + 'count'] = 0
            out.loc[q.index, [prefix + 'count_180d', prefix + 'count_365d']] = 0
            continue
        g = groups[entity]
        t = g.date.to_numpy(dtype='datetime64[ns]').astype(np.int64)
        qt = q.date.to_numpy(dtype='datetime64[ns]').astype(np.int64)
        end = np.searchsorted(t, qt, side='left')
        result = {'count': end.astype(float)}
        prev = np.maximum(end - 1, 0)
        result['days_since_last'] = np.where(end > 0, (qt - t[prev]) / day, np.nan)
        if ratings:
            stars = g.stars.to_numpy(float)
            likes = (stars >= 4).astype(float)
            ps = np.r_[0., np.cumsum(stars)]
            pl = np.r_[0., np.cumsum(likes)]
            startprev = np.searchsorted(t, t[prev], side='left')
            result['last_timestamp_stars'] = np.divide(
                ps[end] - ps[startprev], end - startprev,
                out=np.full(len(q), np.nan), where=end > 0)
        for window in (180, 365):
            start = np.searchsorted(t, qt - int(window * day), side='left')
            n = end - start
            result[f'count_{window}d'] = n
            if ratings:
                for name, sums in [('like', pl), ('stars', ps)]:
                    result[f'{name}_{window}d'] = np.divide(
                        sums[end] - sums[start], n,
                        out=np.full(len(q), np.nan), where=n > 0)
        if ratings:
            # State after each distinct historical timestamp. Decay only earlier
            # state to query time; no outcome at query time enters the state.
            unique, first, counts = np.unique(t, return_index=True, return_counts=True)
            state = np.zeros((len(unique), 3))
            sums = np.column_stack([counts, np.add.reduceat(likes, first), np.add.reduceat(stars, first)])
            for i in range(len(unique)):
                state[i] = sums[i]
                if i:
                    state[i] += state[i - 1] * 2 ** (-(unique[i] - unique[i - 1]) / day / 180)
            prior = np.searchsorted(unique, qt, side='left') - 1
            idx = np.maximum(prior, 0)
            decayed = state[idx] * (2 ** (-(qt - unique[idx]) / day / 180))[:, None]
            decayed[prior < 0] = 0
            result['ew_count'] = decayed[:, 0]
            for j, name in [(1, 'ew_like'), (2, 'ew_stars')]:
                result[name] = np.divide(decayed[:, j], decayed[:, 0],
                                         out=np.full(len(q), np.nan), where=decayed[:, 0] > 0)
        out.loc[q.index] = np.column_stack([result[name] for name in names])
    return out


def global_priors(reviews, queries):
    g = reviews.groupby('date').agg(n=('stars', 'size'), likes=('target_like', 'sum'), stars=('stars', 'sum'))
    counts = g.n.to_numpy()
    end = np.searchsorted(g.index.to_numpy(), queries.date.to_numpy(), side='left')
    n = np.r_[0, np.cumsum(counts)][end]
    likes = np.r_[0, np.cumsum(g.likes)][end]
    stars = np.r_[0., np.cumsum(g.stars)][end]
    # Fixed neutral priors cover the earliest observations only.
    return (likes + 1) / (n + 2), (stars + 3) / (n + 1)


def engineer(data, reviews, tips):
    x = pd.DataFrame(index=data.index)
    p, stars = global_priors(reviews, data)
    x['global_prior_like'] = p
    x['global_prior_stars'] = stars
    for entity, prefix in [('user_id', 'u_'), ('business_id', 'r_')]:
        hist = history_features(reviews, data, entity, prefix)
        # Lifetime means already exist; add windowed and recency information.
        hist = hist.drop(columns=prefix + 'count')
        x = pd.concat([x, hist], axis=1)
        tips_hist = history_features(tips, data, entity, prefix + 'tip_', ratings=False)
        x = pd.concat([x, tips_hist], axis=1)
    for prefix, count, like, avg in [
        ('user', 'user_review_count', 'user_like_ratio', 'user_avg_stars'),
        ('restaurant', 'restaurant_review_count', 'restaurant_like_ratio', 'restaurant_avg_stars'),
        ('cuisine', 'user_cuisine_review_count', 'user_cuisine_like_ratio', 'user_cuisine_avg_stars')]:
        n = data[count].to_numpy(float)
        x[prefix + '_log_count'] = np.log1p(n)
        x[prefix + '_smooth_like'] = (n * data[like].fillna(0).to_numpy() + 20 * p) / (n + 20)
        x[prefix + '_smooth_stars'] = (n * data[avg].fillna(0).to_numpy() + 20 * stars) / (n + 20)
    for c in list(x):
        if 'count' in c and '_log_count' not in c:
            x[c] = np.log1p(x[c])
    for c in ['like', 'stars']:
        x['recent_user_item_' + c + '_difference'] = x['u_' + c + '_180d'] - x['r_' + c + '_180d']
        x['user_recent_' + c + '_shift'] = x['u_' + c + '_180d'] - data['user_like_ratio' if c == 'like' else 'user_avg_stars']
    logit = lambda a: np.log(np.clip(a, 1e-5, 1 - 1e-5) / (1 - np.clip(a, 1e-5, 1 - 1e-5)))
    x['combined_like_logit'] = logit(x.user_smooth_like) + logit(x.restaurant_smooth_like) - logit(p)
    x['user_item_mean_difference'] = x.user_smooth_stars - x.restaurant_smooth_stars
    x['month_sin'] = np.sin(2 * np.pi * data.date.dt.month / 12)
    x['month_cos'] = np.cos(2 * np.pi * data.date.dt.month / 12)
    x['weekend'] = (data.date.dt.dayofweek >= 5).astype(float)
    for c in ['user_review_count', 'restaurant_review_count', 'user_cuisine_review_count']:
        if c == 'user_review_count':
            np.testing.assert_allclose(history_features(reviews, data, 'user_id', 'check_', False).check_count, data[c])
    assert not np.isinf(x.to_numpy(float)).any()
    return x


def build(raw):
    config = load_json('processed_data/dataset_config.json')
    data, ns = rebuild(raw, config['cutoff_date'], config['minimum_user_history'])
    assert len(data) == config['train_samples']  # original CSVs remain in the verified external backup
    reviews = ns['reviews'][['review_id', 'user_id', 'business_id', 'date', 'stars', 'target_like']].copy()
    ids = set(ns['restaurants'].business_id)
    records = []
    date_field = re.compile(r'"date"\s*:\s*"([0-9 :\-]+)"')
    with (Path(raw) / 'yelp_academic_dataset_tip.json').open(encoding='utf-8') as stream:
        for line in stream:
            match = date_field.search(line)
            if match is None:
                raise ValueError('Tip timestamp missing')
            if match.group(1) >= config['cutoff_date']:
                continue
            row = json.loads(line)
            if row['business_id'] in ids:
                records.append({k: row[k] for k in ['user_id', 'business_id', 'date']})
    tips = pd.DataFrame(records)
    tips['date'] = pd.to_datetime(tips.date)
    extra = engineer(data, reviews, tips)
    combined = pd.concat([data[config['feature_columns']], extra], axis=1)
    snapshot = config['feature_groups']['Restaurant Attributes'] + config['feature_groups']['Restaurant Categories']
    snapshot += ['user_avg_price', 'user_cuisine_review_count', 'user_cuisine_avg_stars',
                 'user_cuisine_like_ratio', 'cuisine_preference_missing', 'price_difference']
    snapshot += [c for c in extra if c.startswith('cuisine_')]
    groups = {'original': config['feature_columns'], 'engineered': combined.columns.tolist(),
              'history_only': [c for c in combined if c not in snapshot]}
    return data, combined, groups, dict(raw_development_reviews=len(reviews), tips=len(tips),
                                       extra_features=extra.columns.tolist(), snapshot_dependent=snapshot)
