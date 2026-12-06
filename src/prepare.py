"""Rebuild development features using the team's notebook implementation.

No test outcomes are loaded. Run with python -B -m src.prepare --help.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from .project import ROOT, load_json

import numpy as np
import pandas as pd

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rebuild(raw, cutoff, minimum):
    """Reuse computation cells, excluding notebook exports and diagnostics.

    The notebook remains the single feature-definition source. Cell boundaries
    are identified by their comments, and failures are explicit if it changes.
    """
    notebook = json.loads((ROOT / 'notebooks/data_preparation.ipynb').read_text(encoding='utf-8'))
    namespace = dict(Path=Path, json=json, np=np, pd=pd, DATA=raw,
                     MIN_HISTORY=minimum)
    # Retain the team's calculations verbatim, stopping before displays/diagnostics.
    sections = {
        2: '# Check dataset size', 4: '# Analyze attribute coverage',
        6: '# Check encoded features', 7: '# Count the number',
        8: '# Calculate category coverage', 9: '# Validate category features',
        10: '# Validate the final restaurant feature table',
        15: '# Validate historical features', 16: '# Validate historical features',
        18: '# Validate interaction features', 19: '# Validate the modeling dataset',
    }
    def run_cell(index):
        source = ''.join(notebook['cells'][index]['source'])
        marker = sections[index]
        if marker not in source:
            raise ValueError(f'Notebook cell {index} changed: missing {marker}')
        exec(compile(source.split(marker)[0], f'notebook-cell-{index}', 'exec'), namespace)

    for index in (2, 4, 6, 7, 8, 9, 10):
        run_cell(index)
    restaurants = namespace['restaurants']
    assert restaurants.business_id.is_unique
    ids = set(restaurants.business_id)
    records = []
    date_field = re.compile(r'"date"\s*:\s*"([0-9 :\-]+)"')
    with (raw / 'yelp_academic_dataset_review.json').open(encoding='utf-8') as stream:
        for line in stream:
            # Gate by the serialized timestamp before parsing outcomes/text.
            match = date_field.search(line)
            if match is None:
                raise ValueError('Review has no recognizable date field')
            if match.group(1) >= cutoff:
                continue
            row = json.loads(line)
            if row['date'] < cutoff and row['business_id'] in ids:
                records.append({key: row[key] for key in
                                ('review_id', 'user_id', 'business_id', 'stars', 'date')})
    reviews = pd.DataFrame(records)
    del records
    assert reviews.notna().all().all()
    assert reviews.review_id.is_unique
    assert reviews.stars.isin([1, 2, 3, 4, 5]).all()
    reviews['date'] = pd.to_datetime(reviews.date, errors='raise')
    reviews['target_like'] = (reviews.stars >= 4).astype(int)
    reviews['split'] = 'train'
    namespace['reviews'] = reviews.sort_values(['date', 'review_id']).reset_index(drop=True)
    for index in (15, 16, 18, 19):
        run_cell(index)
    return namespace['modeling_data'], namespace


def validate_history(data, ns):
    """Independent raw-history checks, including tied timestamps and repeats."""
    reviews = ns['reviews']
    user_indices = reviews.groupby('user_id').indices
    item_indices = reviews.groupby('business_id').indices
    for row in data.sample(min(200, len(data)), random_state=242).itertuples(index=False):
        user = reviews.iloc[user_indices[row.user_id]]
        user = user[user.date < row.date]
        item = reviews.iloc[item_indices[row.business_id]]
        item = item[item.date < row.date]
        assert not user.business_id.eq(row.business_id).any()
        masks = user.business_id.map(ns['restaurant_masks']).astype(np.int64)
        matched = user[(masks & ns['restaurant_masks'][row.business_id]) != 0]
        preference = matched if len(matched) else user
        expected = {
            'user_review_count': len(user), 'user_avg_stars': user.stars.mean(),
            'user_like_ratio': user.target_like.mean(), 'user_std_stars': user.stars.std(),
            'user_avg_price': user.price_level.mean(), 'restaurant_review_count': len(item),
            'restaurant_avg_stars': item.stars.mean(),
            'restaurant_like_ratio': item.target_like.mean(),
            'user_cuisine_review_count': len(matched),
            'user_cuisine_avg_stars': preference.stars.mean(),
            'user_cuisine_like_ratio': preference.target_like.mean(),
            'cuisine_preference_missing': int(not len(matched)),
            'price_difference': abs(row.price_level - user.price_level.mean()),
        }
        for feature, value in expected.items():
            assert np.isclose(getattr(row, feature), value, equal_nan=True), feature
    return {
        'raw_development_reviews': len(reviews),
        'raw_development_users': reviews.user_id.nunique(),
        'raw_development_restaurants': reviews.business_id.nunique(),
        'repeated_pair_rows_in_history': int(reviews.duplicated(['user_id', 'business_id']).sum()),
        'rows_in_tied_user_timestamps': int(reviews.duplicated(['user_id', 'date'], keep=False).sum()),
        'independent_history_checks': min(200, len(data)),
        'restaurant_catalog_size': len(ns['restaurants']),
    }


def main():
    parser=argparse.ArgumentParser(description='Reconstruct/audit pre-test data in memory; no training or exports')
    parser.add_argument('--raw',type=Path,default=Path(os.environ.get('YELP_RAW_DIR',ROOT.parent/'archive')))
    args=parser.parse_args()
    cfg=load_json('processed_data/dataset_config.json')
    data,ns=rebuild(args.raw,cfg['cutoff_date'],cfg['minimum_user_history'])
    assert len(data)==cfg['train_samples']
    print(json.dumps(validate_history(data,ns),indent=2))

if __name__=='__main__':main()
