"""Frozen classification reproduction and recommendation evaluation; no fitting/tuning."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .project import ROOT, artifact, sha256, verify, load_json, load_table
from .prepare import rebuild
from .features import engineer
from .recommend import Data, score, feasible, optimize, read_events
from .models import probability, calibrate, metrics, uncertainty


def reproduce(raw,bootstrap=False):
    verify()
    plan=load_json('final_results/protocol.json')
    for name,expected in plan['raw_hashes'].items():
        assert sha256(raw/f'yelp_academic_dataset_{name}.json')==expected,name
    # Same notebook computation and fixed chronology as the sealed runner.
    data,ns=rebuild(raw,plan['release_end'],10)
    data['split']=np.where(data.date.lt(pd.Timestamp(plan['test_start'])),'train','test')
    tips=read_events(raw,'tip',plan['release_end'],set(ns['restaurants'].business_id))
    extra=engineer(data,ns['reviews'],tips)
    x=pd.concat([data[plan['groups']['original']],extra],axis=1)
    assert list(x)==plan['groups']['engineered']
    mask=data.split.eq('test');test=data[mask];xt=x[mask]
    cfg=load_json('processed_data/dataset_config.json')
    assert int(mask.sum())==cfg['test_samples'] and int((~mask).sum())==cfg['train_samples']
    bundle=joblib.load(artifact('final_results/models.joblib'))
    predictions={}
    with threadpool_limits(limits=8):
        for name,item in bundle.items():
            p=probability(item['model'],xt[item['features']])
            if item['calibrator'] is not None:
                predictions[name+'_raw_sensitivity']=np.asarray(p,float)
                p=calibrate(item['calibrator'],p)
            predictions[name]=np.asarray(p,float)
        original=joblib.load(artifact('baseline_results/logistic_regression.joblib'))
        predictions['official_frozen']=original['pipeline'].predict_proba(xt[original['feature_columns']])[:,1]
    prior=load_json('final_results/fit.json')['fit_prevalence']
    predictions.update(fit_prevalence=np.full(len(test),prior),
        user_history=((test.user_review_count*test.user_like_ratio+1)/(test.user_review_count+2)).to_numpy(),
        restaurant_history=((test.restaurant_review_count*test.restaurant_like_ratio+1)/(test.restaurant_review_count+2)).fillna(prior).to_numpy())
    expected=load_json('final_results/results.json')['metrics']
    y=test.target_like.to_numpy();differences={}
    for name,p in predictions.items():
        observed=metrics(y,p)
        for key,value in observed.items():
            if key=='calibration':
                np.testing.assert_allclose(pd.DataFrame(value),pd.DataFrame(expected[name][key]),atol=1e-9,rtol=1e-9)
            else:
                np.testing.assert_allclose(value,expected[name][key],atol=1e-9,rtol=1e-9)
        differences[name]=max(abs(observed[k]-expected[name][k]) for k in observed if k not in ['calibration','confusion_matrix_tn_fp_fn_tp'])
    interval_check=False
    if bootstrap:
        with threadpool_limits(limits=8):absolute,paired=uncertainty(y,predictions,test.user_id,plan)
        for name,records in [('intervals',absolute),('paired_intervals',paired)]:
            actual=pd.DataFrame(records);frozen=load_table('final_results/'+name+'.csv')
            pd.testing.assert_frame_equal(actual,frozen,check_dtype=False,rtol=1e-9,atol=1e-9)
        interval_check=True
    result=dict(no_training=True,no_tuning=True,frozen_outputs_modified=False,test_rows=len(test),
                routes=len(predictions),all_scores_confusion_and_calibration_match=True,
                maximum_scalar_difference=differences,bootstrap_intervals_match=interval_check,
                source_sha256=sha256(Path(__file__)))
    verify()
    print(json.dumps(result,indent=2))

SCENARIOS = {'relevance': dict(radius=None, penalty=0.0), 'radius3_lambda0': dict(radius=3, penalty=0.0), 'radius3_lambda02': dict(radius=3, penalty=0.02), 'radius3_lambda05': dict(radius=3, penalty=0.05), 'radius3_lambda10': dict(radius=3, penalty=0.1), 'radius1': dict(radius=1, penalty=0.02), 'radius5': dict(radius=5, penalty=0.02), 'budget2': dict(radius=3, penalty=0.02, max_price=2), 'italian': dict(radius=3, penalty=0.02, include=['Italian']), 'diverse_budget2': dict(radius=3, penalty=0.02, max_price=2, min_families=3, coverage_bonus=0.02, retention=0.95), 'k3': dict(radius=3, penalty=0.02, k=3), 'k10': dict(radius=3, penalty=0.02, k=10), 'snapshot_open': dict(radius=3, penalty=0.02, snapshot_open=True)}

MODES = ['probability', 'nearest', 'rating', 'balanced', 'official_lr']

def hashed(users, label, n):
    return sorted(users, key=lambda u: hashlib.sha256(f'242|{label}|{u}'.encode()).digest())[:n]

def origins(snapshot, user):
    history = snapshot.user_reviews[user].sort_values(['date', 'review_id'])
    last = snapshot.data.catalog.loc[history.iloc[-1].business_id]
    if not np.isfinite([last.latitude, last.longitude]).all():
        return []
    return [('last_review_proxy', float(last.latitude), float(last.longitude)), ('city_center_scenario', 39.9526, -75.1652)]

def query(snapshot, user, origin, bundle, cohort, targets=(), weight=1.0, coverage=None):
    label, lat, lon = origin
    started = time.perf_counter()
    meta, x = snapshot.candidates(user, lat, lon)
    if len(meta):
        with threadpool_limits(limits=8):
            meta['like_probability'] = score(x, bundle=bundle)
            meta['official_probability'] = score(x, 'official_frozen')
        meta = meta[['business_id', 'categories', 'price_level', 'distance_km', 'historical_stars', 'is_open', 'like_probability', 'official_probability']].copy()
    lookup = meta.set_index('business_id') if len(meta) else meta
    base_ids = set(meta.business_id) if len(meta) else set()
    seen = set(snapshot.user_reviews[user].business_id)
    truth = set(targets)
    rows = []
    for scenario, config in SCENARIOS.items():
        cfg = dict(config)
        pool = feasible(meta, cfg.pop('radius'), cfg.pop('max_price', None), cfg.pop('include', ())) if len(meta) else meta
        if cfg.pop('snapshot_open', False) and len(pool):
            pool = pool[pool.is_open.eq(1)].reset_index(drop=True)
        penalty, k = (cfg.pop('penalty'), cfg.pop('k', 5))
        pool_ids = set(pool.business_id) if len(pool) else set()
        for mode in MODES:
            frame = pool.copy()
            if mode == 'official_lr' and len(frame):
                frame['like_probability'] = frame.official_probability
            coupling = cfg if mode == 'balanced' else {}
            chosen, status = optimize(frame, k, penalty, mode='probability' if mode == 'official_lr' else mode, **coupling)
            ids = set(chosen.business_id) if len(chosen) else set()
            hits = len(ids & truth)
            dcg = sum((1 / np.log2(i + 2) for i, b in enumerate(chosen.business_id) if b in truth)) if truth else 0.0
            ideal = sum((1 / np.log2(i + 2) for i in range(min(k, len(truth)))))
            p = lookup.loc[list(chosen.business_id), 'like_probability'].to_numpy() if len(chosen) else np.array([])
            d = chosen.distance_km.to_numpy() if len(chosen) else np.array([])
            violations = 0
            if len(chosen):
                violations += int(not ids <= pool_ids)
                violations += int(bool(ids & seen))
                if coupling:
                    violations += int(status['category_families'] < coupling.get('min_families', 0))
                    reference = np.sort(pool.like_probability.to_numpy())[-min(k, len(pool)):].sum()
                    violations += int(p.sum() + 1e-06 < coupling.get('retention', 0) * reference)
            row = dict(user=user, date=str(snapshot.date), origin=label, cohort=cohort, scenario=scenario, policy=mode, weight=weight, k=k, candidates=len(meta), feasible=len(pool), returned=len(chosen), fill=len(chosen) / k, status=status['status'], gap=status.get('gap', 0.0), families=status.get('category_families', 0), violations=violations, mean_probability=float(p.mean()) if len(p) else None, mean_distance_km=float(d.mean()) if len(d) else None, mean_utility=float((p - penalty * d).mean()) if len(p) else None, target_count=len(truth), recall=hits / len(truth) if truth else None, hit=float(hits > 0), ndcg=dcg / ideal if ideal else None, solver_seconds=status.get('seconds', 0.0), _ids=tuple(chosen.business_id), base_target_coverage=len(base_ids & truth) / len(truth) if truth else None, feasible_target_coverage=len(pool_ids & truth) / len(truth) if truth else None)
            rows.append(row)
            if coverage is not None:
                coverage.setdefault((scenario, mode), set()).update(ids)
    return (rows, time.perf_counter() - started)

def summarize(rows, coverage):
    frame = pd.DataFrame(rows)
    output = []
    keys = ['cohort', 'origin', 'scenario', 'policy']
    cols = ['fill', 'mean_probability', 'mean_distance_km', 'mean_utility', 'families', 'recall', 'hit', 'ndcg', 'base_target_coverage', 'feasible_target_coverage']
    for key, g in frame.groupby(keys):
        row = dict(zip(keys, key))
        row.update(queries=len(g), weight_total=float(g.weight.sum()), empty=int(g.returned.eq(0).sum()), short=int(g.returned.lt(g.k).sum()), violations=int(g.violations.sum()), uncertified=int(g.status.eq('feasible_uncertified').sum()), infeasible_or_unfinished=int(g.status.eq('infeasible_or_unfinished').sum()), mean_solver_seconds=float(g.solver_seconds.mean()), max_solver_seconds=float(g.solver_seconds.max()), catalog_items=len({bid for values in g['_ids'] for bid in values}))
        for col in cols:
            if key[0] != 'positive' and col in ['recall', 'hit', 'ndcg', 'base_target_coverage', 'feasible_target_coverage']:
                row[col] = None
                continue
            take = g[col].notna()
            row[col] = float(np.average(g.loc[take, col], weights=g.loc[take, 'weight'])) if take.any() else None
        output.append(row)
    return pd.DataFrame(output)

def intervals(rows):
    frame = pd.DataFrame(rows)
    out = []
    for cohort, origin, scenario in [('positive', 'last_review_proxy', 'relevance'), ('audit', 'last_review_proxy', 'radius3_lambda02'), ('audit', 'city_center_scenario', 'radius3_lambda02')]:
        g = frame[(frame.cohort == cohort) & (frame.origin == origin) & (frame.scenario == scenario)]
        for metric in ['recall'] if cohort == 'positive' else ['mean_utility', 'mean_distance_km', 'mean_probability']:
            pivot = g.pivot(index=['user', 'date', 'weight'], columns='policy', values=metric).dropna()
            if pivot.empty:
                continue
            users = pivot.index.get_level_values('user')
            w = pivot.index.get_level_values('weight').to_numpy()
            codes, ids = pd.factorize(users)
            draws = np.random.default_rng(242).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=1000)
            den = draws @ np.bincount(codes, weights=w)
            main = 'probability' if cohort == 'positive' else 'balanced'
            for ref in ['nearest', 'rating', 'official_lr', 'probability']:
                if ref == main:
                    continue
                delta = pivot[main].to_numpy() - pivot[ref].to_numpy()
                boot = draws @ np.bincount(codes, weights=w * delta) / den
                low, high = np.quantile(boot, [0.025, 0.975])
                out.append(dict(cohort=cohort, origin=origin, scenario=scenario, metric=metric, policy=main, reference=ref, delta=float(np.average(delta, weights=w)), low=float(low), high=float(high), clusters=len(ids)))
    return pd.DataFrame(out)

def sample(users,label,n=10):
    return sorted(users,key=lambda u:hashlib.sha256(f'242|{label}|{u}'.encode()).digest())[:n]

def review(raw):
    started=time.perf_counter()
    data=Data(raw,'2022-01-20 00:00:00')
    bundle=joblib.load(artifact('final_results/models.joblib'))
    first=data.reviews.sort_values(['date','review_id']).drop_duplicates(['user_id','business_id'])
    monthly=[];records=[];ranks=[];selected_counts=[];target_counts=[];target_p=[];selected_p=[]
    for at in pd.date_range('2019-03-01','2021-12-01',freq='MS'):
        snap=data.at(at)
        active_counts=snap.reviews.groupby('user_id').size()
        active_recent=set(snap.reviews.loc[snap.reviews.date>=at-pd.Timedelta(days=365),'user_id'])
        active=set(active_counts.index[active_counts>=10])&active_recent
        future=first[(first.date>=at)&(first.date<at+pd.DateOffset(months=1))&first.stars.ge(4)&first.user_id.isin(active)]
        targets={u:set(g.business_id) for u,g in future.groupby('user_id')}
        users=sample(targets,str(at)+'positive')
        monthly.append(dict(month=str(at.date()),scheduled=len(active),positive_queries=len(targets),positive_targets=len(future),positive_sample=len(users)))
        for user in users:
            last=snap.user_reviews[user].sort_values(['date','review_id']).iloc[-1]
            origin=data.catalog.loc[last.business_id]
            table,x=snap.candidates(user,float(origin.latitude),float(origin.longitude))
            with threadpool_limits(limits=8):
                p=np.asarray(score(x,bundle=bundle),float)
                lr=np.asarray(score(x,'official_frozen'),float)
            ids=table.business_id.to_numpy(); d=table.distance_km.to_numpy()
            # Independent NumPy ordering: same documented p/d/ID ties, no call
            # to production optimize(), query(), summarize() or intervals().
            orders={'probability':np.lexsort((ids,d,-p)),
                    'official_lr':np.lexsort((ids,d,-lr)),
                    'nearest':np.lexsort((ids,d*0-p,d)),
                    'rating':np.lexsort((ids,d,-p,-table.historical_stars.to_numpy()))}
            truth=targets[user];pool=set(ids)
            assert not pool&set(snap.user_reviews[user].business_id)
            primary_order=orders['probability']
            rankmap={b:i+1 for i,b in enumerate(ids[primary_order])}
            for b in truth&pool:
                idx=int(np.flatnonzero(ids==b)[0]);ranks.append(rankmap[b]);target_p.append(float(p[idx]));target_counts.append(float(table.restaurant_review_count.iloc[idx]))
            selected_p.extend(p[primary_order[:5]].tolist())
            selected_counts.extend(table.restaurant_review_count.iloc[primary_order[:5]].tolist())
            for policy,order in orders.items():
                chosen=set(ids[order[:5]])
                hits=len(chosen&truth)
                records.append(dict(user=user,month=str(at.date()),policy=policy,weight=len(targets)/len(users),
                                    recall=hits/len(truth),hit=int(hits>0),hits=hits,
                                    coverage=len(pool&truth)/len(truth),candidates=len(pool)))
        print('Audited '+str(at.date()),flush=True)
    m=pd.DataFrame(monthly);original=load_table('recommendation_results/monthly.csv')
    for c in ['month','scheduled','positive_queries','positive_targets','positive_sample']:
        assert m[c].tolist()==original[c].tolist(),c
    frame=pd.DataFrame(records);summary=load_table('recommendation_results/summary.csv')
    comparisons={}
    for policy,g in frame.groupby('policy'):
        expected=summary[(summary.cohort=='positive')&(summary.scenario=='relevance')&(summary.policy==policy)].iloc[0]
        recall=float(np.average(g.recall,weights=g.weight));hit=float(np.average(g.hit,weights=g.weight))
        np.testing.assert_allclose([recall,hit],[expected.recall,expected['hit']],atol=1e-12,rtol=1e-12)
        comparisons[policy]=dict(recall=recall,hit=hit,raw_hit_queries=int(g.hit.sum()),raw_hit_targets=int(g.hits.sum()))
    result=dict(no_fitting_or_tuning=True,frozen_results_modified=False,all_month_cohorts_match=True,
                independent_numpy_top5_matches_frozen_results=True,comparisons=comparisons,
                sampled_positive_queries=340,unique_users=int(frame.user.nunique()),
                mean_candidates=float(frame[frame.policy.eq('probability')].candidates.mean()),
                available_positive_target_rank_quantiles=np.quantile(ranks,[.1,.25,.5,.75,.9]).tolist(),
                mean_candidate_target_probability=float(np.mean(target_p)),mean_selected_probability=float(np.mean(selected_p)),
                median_candidate_target_review_count=float(np.median(target_counts)),median_selected_review_count=float(np.median(selected_counts)),
                seconds=time.perf_counter()-started,source_sha256=sha256(Path(__file__)))
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path(os.environ.get('YELP_RAW_DIR', ROOT.parent/'archive')))
    parser.add_argument('--bootstrap', action='store_true', help='Reproduce the fixed 2,000-draw classification intervals')
    parser.add_argument('--recommendation', action='store_true', help='Read-only independent replay of already-exposed recommendation outcomes')
    args = parser.parse_args()
    if args.recommendation:
        verify()
        review(args.raw)
    else:
        reproduce(args.raw, args.bootstrap)
