"""Historical classification-based restaurant recommendations; never trains models."""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .models import score
from .project import artifact, verify, load_json
from .prepare import ROOT, sha256

FAMILIES = {
    'american': ['American (New)', 'American (Traditional)', 'Burgers', 'Diners'],
    'italian': ['Italian', 'Pizza'],
    'east_asian': ['Chinese', 'Japanese', 'Korean', 'Thai', 'Vietnamese', 'Asian Fusion', 'Sushi Bars'],
    'latin': ['Mexican', 'Caribbean', 'Latin American'],
    'mediterranean': ['Mediterranean', 'Middle Eastern', 'Greek', 'Turkish'],
    'south_asian': ['Indian', 'Pakistani', 'Himalayan/Nepalese'],
    'plant_based': ['Vegan', 'Vegetarian'],
}
FAMILY_TAGS = [{v.casefold() for v in values} for values in FAMILIES.values()]


def catalog(raw):
    """Use the team's exact static encodings, omitting exports and displays."""
    notebook = json.loads((ROOT / 'notebooks/data_preparation.ipynb').read_text(encoding='utf-8'))
    ns = dict(DATA=Path(raw), pd=pd, np=np)
    markers = {2:'# Check dataset size',4:'# Analyze attribute coverage',6:'# Check encoded features',
               7:'# Count the number',8:'# Calculate category coverage',9:'# Validate category features',
               10:'# Validate the final restaurant feature table'}
    for i, marker in markers.items():
        source = ''.join(notebook['cells'][i]['source'])
        assert marker in source
        exec(compile(source.split(marker)[0], f'catalog-cell-{i}', 'exec'), ns)
    frame = ns['restaurant_features'].set_index('business_id', drop=False)
    masks = {bid: sum(1 << ns['selected_categories'].index(c) for c in cats)
             for bid,cats in zip(ns['restaurants'].business_id, ns['filtered_categories'])}
    return frame, masks


def read_events(raw, name, end, ids):
    fields = ['user_id','business_id','date'] + (['review_id','stars'] if name == 'review' else [])
    date_field = re.compile(r'"date"\s*:\s*"([0-9 :\-]+)"')
    records = []
    with (Path(raw) / f'yelp_academic_dataset_{name}.json').open(encoding='utf-8') as stream:
        for line in stream:
            match = date_field.search(line)
            if match is None:
                raise ValueError('Missing event date')
            if match.group(1) >= str(pd.Timestamp(end)):
                continue
            row = json.loads(line)
            if row['business_id'] in ids:
                records.append({k:row[k] for k in fields})
    result = pd.DataFrame(records, columns=fields)
    result['date'] = pd.to_datetime(result.date)
    if name == 'review':
        result['target_like'] = (result.stars >= 4).astype(int)
    return result.sort_values(['date'] + (['review_id'] if name=='review' else []), kind='stable').reset_index(drop=True)


def snapshot_events(events, key, at, ratings=True):
    """Vectorized single-as-of equivalent of features.history_features."""
    past = events[events.date < at].copy()
    g = past.groupby(key)
    out = g.size().to_frame('count')
    out['days_since_last'] = (at-g.date.max()).dt.total_seconds()/86400
    for days in [180,365]:
        recent = past[past.date >= at-pd.Timedelta(days=days)].groupby(key)
        out[f'count_{days}d'] = recent.size().reindex(out.index, fill_value=0)
        if ratings:
            out[f'like_{days}d'] = recent.target_like.mean()
            out[f'stars_{days}d'] = recent.stars.mean()
    if ratings:
        last = g.date.transform('max')
        out['last_timestamp_stars'] = past[past.date.eq(last)].groupby(key).stars.mean()
        w = 2**(-(at-past.date).dt.total_seconds()/86400/180)
        past = past.assign(w=w, wl=w*past.target_like, ws=w*past.stars)
        ew = past.groupby(key)[['w','wl','ws']].sum()
        out['ew_count'] = ew.w
        out['ew_like'] = ew.wl/ew.w
        out['ew_stars'] = ew.ws/ew.w
    return out


class Data:
    def __init__(self, raw, end):
        self.end = pd.Timestamp(end)
        self.catalog, self.masks = catalog(raw)
        ids = set(self.catalog.index)
        self.reviews = read_events(raw, 'review', end, ids)
        self.tips = read_events(raw, 'tip', end, ids)
        self.reviews['price_level'] = self.reviews.business_id.map(self.catalog.price_level)
        self.first_seen = self.reviews.groupby('business_id').date.min()

    def at(self, date):
        date = pd.Timestamp(date)
        if date > self.end:
            raise ValueError('Query exceeds the loaded history boundary')
        return Snapshot(self, date)


class Snapshot:
    def __init__(self, data, date):
        self.data, self.date = data, pd.Timestamp(date)
        self.reviews = data.reviews[data.reviews.date < self.date]
        self.tips = data.tips[data.tips.date < self.date]
        self.u = self.reviews.groupby('user_id').agg(user_review_count=('stars','size'), user_avg_stars=('stars','mean'),
            user_like_ratio=('target_like','mean'),user_std_stars=('stars','std'),user_avg_price=('price_level','mean'))
        self.r = self.reviews.groupby('business_id').agg(restaurant_review_count=('stars','size'),
            restaurant_avg_stars=('stars','mean'),restaurant_like_ratio=('target_like','mean'))
        self.history = {}
        for key,prefix in [('user_id','u_'),('business_id','r_')]:
            self.history[prefix] = snapshot_events(self.reviews,key,self.date)
            self.history[prefix+'tip_'] = snapshot_events(self.tips,key,self.date,False)
        eligible = self.u.index[self.u.user_review_count>=10]
        self.user_reviews = dict(tuple(self.reviews[self.reviews.user_id.isin(eligible)].groupby('user_id',sort=False)))
        n = len(self.reviews)
        self.prior = (self.reviews.target_like.sum()+1)/(n+2)
        self.prior_stars = (self.reviews.stars.sum()+3)/(n+1)

    def active_users(self):
        active = set(self.reviews.loc[self.reviews.date >= self.date-pd.Timedelta(days=365),'user_id'])
        return sorted(set(self.u.index[self.u.user_review_count >= 10]) & active)

    def pairs(self, user, ids):
        """Build original 78 + engineered 50 features without current outcomes."""
        if user not in self.u.index or self.u.loc[user,'user_review_count'] < 10:
            raise ValueError('Classifier requires at least 10 strictly earlier local restaurant reviews')
        if len(set(ids)) != len(ids) or not set(ids) <= set(self.data.catalog.index):
            raise ValueError('Candidate IDs must be unique catalog restaurants')
        base = self.data.catalog.loc[ids].reset_index(drop=True).copy()
        base['user_id'], base['date'] = user, self.date
        for name,value in self.u.loc[user].items():
            base[name] = value
        for name in self.r:
            base[name] = base.business_id.map(self.r[name])
        base['restaurant_review_count'] = base.restaurant_review_count.fillna(0)
        history = self.user_reviews[user]
        hm = history.business_id.map(self.data.masks).to_numpy(np.int64)
        masks = base.business_id.map(self.data.masks).to_numpy(np.int64)
        count, avg, like = np.zeros(len(base)), np.full(len(base),np.nan), np.full(len(base),np.nan)
        for mask in np.unique(masks):
            matched = (hm & mask) != 0
            take = masks == mask
            count[take] = matched.sum()
            if matched.any():
                avg[take] = history.stars.to_numpy()[matched].mean()
                like[take] = history.target_like.to_numpy()[matched].mean()
        base['user_cuisine_review_count'] = count
        base['user_cuisine_avg_stars'] = np.where(count>0,avg,base.user_avg_stars)
        base['user_cuisine_like_ratio'] = np.where(count>0,like,base.user_like_ratio)
        base['cuisine_preference_missing'] = (count==0).astype(int)
        base['price_difference'] = (base.price_level-base.user_avg_price).abs()
        extra = pd.DataFrame(index=base.index)
        extra['global_prior_like'],extra['global_prior_stars'] = self.prior,self.prior_stars
        for key,prefix in [('user_id','u_'),('business_id','r_')]:
            for tag in [prefix,prefix+'tip_']:
                table = self.history[tag]
                for c in table:
                    if tag==prefix and c=='count':
                        continue
                    values = base[key].map(table[c])
                    if 'count' in c:
                        values = np.log1p(values.fillna(0))
                    extra[tag+c] = values
        for tag,nc,lc,sc in [('user','user_review_count','user_like_ratio','user_avg_stars'),
                             ('restaurant','restaurant_review_count','restaurant_like_ratio','restaurant_avg_stars'),
                             ('cuisine','user_cuisine_review_count','user_cuisine_like_ratio','user_cuisine_avg_stars')]:
            n = base[nc]
            extra[tag+'_log_count'] = np.log1p(n)
            extra[tag+'_smooth_like'] = (n*base[lc].fillna(0)+20*self.prior)/(n+20)
            extra[tag+'_smooth_stars'] = (n*base[sc].fillna(0)+20*self.prior_stars)/(n+20)
        for tag in ['like','stars']:
            extra['recent_user_item_'+tag+'_difference'] = extra['u_'+tag+'_180d']-extra['r_'+tag+'_180d']
            extra['user_recent_'+tag+'_shift'] = extra['u_'+tag+'_180d']-base['user_like_ratio' if tag=='like' else 'user_avg_stars']
        logit = lambda p: np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5)))
        extra['combined_like_logit'] = logit(extra.user_smooth_like)+logit(extra.restaurant_smooth_like)-logit(self.prior)
        extra['user_item_mean_difference'] = extra.user_smooth_stars-extra.restaurant_smooth_stars
        extra['month_sin'] = np.sin(2*np.pi*self.date.month/12)
        extra['month_cos'] = np.cos(2*np.pi*self.date.month/12)
        extra['weekend'] = float(self.date.dayofweek>=5)
        config = load_json('processed_data/dataset_config.json')
        frame = pd.concat([base[config['feature_columns']],extra],axis=1)
        assert frame.columns.is_unique and not np.isinf(frame.to_numpy(float)).any()
        return base,frame

    def candidates(self,user,latitude,longitude,snapshot_open_only=False):
        if not np.isfinite([latitude,longitude]).all() or not -90<=latitude<=90 or not -180<=longitude<=180:
            raise ValueError('A valid explicit origin is required')
        if user not in self.u.index or self.u.loc[user,'user_review_count']<10:
            raise ValueError('Insufficient local history; no personalized classifier prediction is fabricated')
        seen = set(self.user_reviews[user].business_id)
        ids = self.r.index.difference(list(seen)).sort_values()
        meta = self.data.catalog.loc[ids].copy()
        meta = meta[meta.latitude.between(-90,90)&meta.longitude.between(-180,180)]
        if snapshot_open_only:
            meta = meta[meta.is_open.eq(1)]
        if meta.empty:
            return meta,pd.DataFrame()
        meta,features = self.pairs(user,meta.business_id.tolist())
        meta['distance_km'] = distance(latitude,longitude,meta.latitude,meta.longitude)
        meta['historical_stars'] = (meta.restaurant_review_count*meta.restaurant_avg_stars.fillna(0)+20*self.prior_stars)/(meta.restaurant_review_count+20)
        return meta,features


def distance(lat,lon,lat2,lon2):
    a,b = np.radians(lat),np.radians(lat2)
    delta = np.radians(np.asarray(lon2)-lon)
    h = np.sin((b-a)/2)**2+np.cos(a)*np.cos(b)*np.sin(delta/2)**2
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(h,0,1)))


def categories(value):
    return {c.strip().casefold() for c in str(value).split(',') if c.strip()}


def feasible(frame,radius=None,max_price=None,include=(),exclude=()):
    keep = np.ones(len(frame),dtype=bool)
    if radius is not None:
        if radius<0:
            raise ValueError('Radius must be nonnegative')
        keep &= frame.distance_km.le(radius).to_numpy()
    if max_price is not None:
        if max_price not in [1,2,3,4]:
            raise ValueError('Price cap must be an ordinal tier 1â€“4')
        keep &= frame.price_level.le(max_price).to_numpy()  # unknown excluded
    inc,exc = {v.casefold() for v in include},{v.casefold() for v in exclude}
    tags = frame.categories.map(categories)
    if inc:
        keep &= tags.map(lambda c:bool(c&inc)).to_numpy()
    if exc:
        keep &= ~tags.map(lambda c:bool(c&exc)).to_numpy()
    return frame.loc[keep].copy().reset_index(drop=True)


def optimize(frame,k=5,penalty=.02,mode='balanced',min_families=0,coverage_bonus=0.,retention=0.,time_limit=3.):
    started=time.perf_counter()
    if k<1 or k>50 or penalty<0 or coverage_bonus<0 or not 0<=retention<=1 or min_families<0:
        raise ValueError('Invalid list-policy parameters')
    n,take = len(frame),min(k,len(frame))
    if not n:
        return frame.copy(),dict(status='no_candidates',requested=k,returned=0)
    p,d = frame.like_probability.to_numpy(float),frame.distance_km.to_numpy(float)
    utilities = {'balanced':p-penalty*d,'probability':p,'nearest':-d,'rating':frame.historical_stars.to_numpy(float)}
    if mode not in utilities:
        raise ValueError('Unknown policy')
    utility = utilities[mode]
    floor = retention*np.sort(p)[-take:].sum()
    if not min_families and not coverage_bonus and not retention:
        chosen = frame.assign(_u=utility).sort_values(['_u','like_probability','distance_km','business_id'],ascending=[False,False,True,True]).index[:take].to_numpy()
        status,gap = 'optimal_sort',0.
    else:
        m = len(FAMILIES)
        tags = frame.categories.map(categories).tolist()
        matrix = np.array([[bool(c&family) for c in tags] for family in FAMILY_TAGS],dtype=float)
        rows = [np.r_[np.ones(n),np.zeros(m)],np.r_[p,np.zeros(m)],np.r_[np.zeros(n),np.ones(m)]]
        low,high = [take,floor,min_families],[take,np.inf,np.inf]
        for j in range(m):
            row = np.r_[-matrix[j],np.eye(m)[j]]
            rows.append(row); low.append(-np.inf); high.append(0.)
        result = milp(c=-np.r_[utility,np.full(m,coverage_bonus)],integrality=np.ones(n+m),bounds=Bounds(0,1),
                      constraints=LinearConstraint(np.array(rows),low,high),options={'time_limit':time_limit,'mip_rel_gap':1e-8})
        if result.x is None:
            return frame.iloc[:0].copy(),dict(status='infeasible_or_unfinished',solver_status=int(result.status),requested=k,returned=0,seconds=time.perf_counter()-started)
        chosen = np.flatnonzero(result.x[:n]>.5)
        covered = int((matrix[:,chosen].sum(axis=1)>0).sum())
        valid = len(chosen)==take and covered>=min_families and p[chosen].sum()+1e-7>=floor and np.allclose(result.x,np.round(result.x),atol=1e-6)
        if not valid:
            return frame.iloc[:0].copy(),dict(status='rejected_solver_result',requested=k,returned=0)
        status,gap = ('optimal_milp' if result.status==0 else 'feasible_uncertified'),float(result.mip_gap)
    selected = frame.loc[chosen].assign(utility=utility[chosen]).sort_values(['utility','business_id'],ascending=[False,True])
    selected_tags = selected.categories.map(categories).tolist()
    covered = sum(any(c&family for c in selected_tags) for family in FAMILY_TAGS)
    return selected,dict(status=status,requested=k,returned=len(selected),shortlist=len(selected)<k,gap=gap,
                         seconds=time.perf_counter()-started,
                         category_families=int(covered),
                         mean_probability=float(p[chosen].mean()),mean_distance_km=float(d[chosen].mean()),
                         mean_balanced_utility=float((p[chosen]-penalty*d[chosen]).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=Path(os.environ.get('YELP_RAW_DIR',ROOT.parent/'archive')))
    parser.add_argument('--user',required=True); parser.add_argument('--as-of',required=True)
    parser.add_argument('--latitude',type=float,required=True); parser.add_argument('--longitude',type=float,required=True)
    parser.add_argument('--model',choices=['history_xgboost','enhanced_lr','gbdt','xgboost','original_lr_refit','official_frozen'],default='history_xgboost')
    parser.add_argument('--k',type=int,default=5); parser.add_argument('--penalty',type=float,default=.02)
    parser.add_argument('--radius',type=float); parser.add_argument('--max-price',type=int)
    parser.add_argument('--include-category',action='append',default=[]); parser.add_argument('--exclude-category',action='append',default=[])
    parser.add_argument('--min-families',type=int,default=0); parser.add_argument('--coverage-bonus',type=float,default=0.)
    parser.add_argument('--retention',type=float,default=0.); parser.add_argument('--snapshot-open-only',action='store_true')
    args = parser.parse_args()
    verify()
    seal=load_json('final_results/model_seal.json')
    if sha256(artifact('final_results/models.joblib'))!=seal['model_sha256']:
        raise ValueError('Frozen classifier bundle changed')
    if pd.Timestamp(args.as_of)<pd.Timestamp('2019-02-10 21:58:55') or pd.Timestamp(args.as_of)>=pd.Timestamp('2022-01-20'):
        parser.error('Frozen final models support archival queries from their calibration cutoff through 2022-01-19 only')
    snapshot = Data(args.raw,args.as_of).at(args.as_of)
    meta,x = snapshot.candidates(args.user,args.latitude,args.longitude,args.snapshot_open_only)
    if len(meta):
        meta['like_probability'] = score(x,args.model)
        meta = feasible(meta,args.radius,args.max_price,args.include_category,args.exclude_category)
    chosen,status = optimize(meta,args.k,args.penalty,min_families=args.min_families,coverage_bonus=args.coverage_bonus,retention=args.retention)
    print(json.dumps(dict(archival=True,origin='user_supplied',availability='unknown; snapshot status only',
                          probability='positive rating conditional on an observed review; not visitation',policy=status),indent=2))
    if len(chosen):
        print(chosen[['name','categories','price_level','like_probability','distance_km','historical_stars','utility']].to_string(index=False))


if __name__=='__main__':
    main()
