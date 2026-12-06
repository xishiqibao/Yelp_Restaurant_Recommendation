"""Shared estimator dispatch, fixed recipes, probability metrics and inference.

Function bodies are mechanically retained from the verified research backup;
see MANIFEST.json and the verified external backup. The CLI never fits an estimator.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'8')
import argparse
import json
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from sklearn.metrics import (accuracy_score,average_precision_score,brier_score_loss,confusion_matrix,
                            f1_score,log_loss,precision_score,recall_score,roc_auc_score)
from .project import ROOT, artifact, load_json, verify
SCORE_NAMES=['roc_auc','pr_auc_average_precision','accuracy','precision','recall','f1','log_loss','brier_score']
def chronological_split(data):
    data = data.sort_values(['date', 'review_id']).reset_index(drop=True)
    cutoff = data.date.iloc[int(len(data) * 0.8)]
    train = data[data.date < cutoff].copy()
    valid = data[data.date >= cutoff].copy()
    if train.empty or valid.empty:
        raise ValueError('Chronological split must contain two nonempty periods')
    assert train.date.max() < valid.date.min()
    return (train, valid, cutoff)

def calibration(y, probability):
    bins = np.minimum((probability * 10).astype(int), 9)
    rows = []
    for index in range(10):
        mask = bins == index
        if mask.any():
            rows.append(dict(lower=index / 10, upper=(index + 1) / 10, count=int(mask.sum()), mean_probability=float(probability[mask].mean()), observed_like_rate=float(y[mask].mean())))
    ece = sum((r['count'] * abs(r['mean_probability'] - r['observed_like_rate']) for r in rows)) / len(y)
    return (rows, float(ece))

def metrics(y, probability):
    probability = np.clip(np.asarray(probability, dtype=float), 1e-15, 1 - 1e-15)
    prediction = probability >= 0.5
    reliability, ece = calibration(y, probability)
    return dict(roc_auc=float(roc_auc_score(y, probability)), pr_auc_average_precision=float(average_precision_score(y, probability)), accuracy=float(accuracy_score(y, prediction)), precision=float(precision_score(y, prediction, zero_division=0)), recall=float(recall_score(y, prediction, zero_division=0)), f1=float(f1_score(y, prediction, zero_division=0)), log_loss=float(log_loss(y, probability)), brier_score=float(brier_score_loss(y, probability)), mean_probability=float(probability.mean()), observed_like_rate=float(y.mean()), ece_10_equal_width_bins=ece, confusion_matrix_tn_fp_fn_tp=confusion_matrix(y, prediction).ravel().tolist(), calibration=reliability)

def describe(data):
    return dict(rows=len(data), users=int(data.user_id.nunique()), restaurants=int(data.business_id.nunique()), start=str(data.date.min()), end=str(data.date.max()), positive=int(data.target_like.sum()), negative=int((data.target_like == 0).sum()), like_ratio=float(data.target_like.mean()))


def estimator(family, params, seed=242, indicators=True):
    """Compatibility dispatcher; family-specific constructors live in named files."""
    if family == 'lr':
        from .logistic_regression import build
        return build(params, seed=seed, indicators=indicators)
    if family == 'gbdt':
        from .gbdt import build
        return build(params, seed=seed)
    from .xgboost_model import build
    return build(params, seed=seed)

def probability(model, x):
    if isinstance(model, xgb.XGBClassifier):
        return model.get_booster().predict(xgb.DMatrix(x, feature_names=list(x.columns)))
    return model.predict_proba(x)[:, 1]

def fit_sigmoid(y, p):
    model = LogisticRegression(C=100.0, solver='lbfgs', max_iter=1000, tol=1e-08)
    model.fit(logit(np.clip(p, 1e-06, 1 - 1e-06)).reshape(-1, 1), y)
    return model

def calibrate(model, p):
    return model.predict_proba(logit(np.clip(p, 1e-06, 1 - 1e-06)).reshape(-1, 1))[:, 1]


def fixed_models():
    selected = load_json('experiment_results/selection.json')['selections']
    result = {'original_lr_refit': dict(family='lr', group='original', params={'C': 1.0}, sigmoid=False, indicators=False)}
    for name, key in [('enhanced_lr', 'engineered/lr'), ('gbdt', 'engineered/gbdt'), ('xgboost', 'engineered/xgboost'), ('history_xgboost', 'history_only/xgboost')]:
        row = selected[key]
        result[name] = {k: row[k] for k in ['family', 'group', 'params', 'sigmoid']}
        result[name]['indicators'] = True
    return result


def score(frame,model='history_xgboost',bundle=None):
    if model=='official_frozen':
        item = joblib.load(artifact('baseline_results/logistic_regression.joblib'))
        return item['pipeline'].predict_proba(frame[item['feature_columns']])[:,1]
    bundle = bundle if bundle is not None else joblib.load(artifact('final_results/models.joblib'))
    item = bundle[model]
    p = probability(item['model'],frame[item['features']])
    return calibrate(item['calibrator'],p) if item['calibrator'] is not None else p


def model_main(variants, default):
    """Print frozen recipes/results or score supplied features, without training."""
    parser = argparse.ArgumentParser(description=f"Frozen classifiers: {', '.join(variants)}. Inspect stored results or score supplied features; no training.")
    parser.add_argument('--variant', choices=variants, default=default)
    parser.add_argument('--features', type=Path, help='Optional CSV of already-built, temporally valid features; prints like probabilities')
    args = parser.parse_args()
    with redirect_stdout(StringIO()):
        verify()
    if args.features is not None:
        with threadpool_limits(limits=8):
            p = score(pd.read_csv(args.features), args.variant)
        print(json.dumps(dict(variant=args.variant, like_probabilities=p.tolist())))
        return
    plan = load_json('final_results/protocol.json')
    if args.variant == 'official_frozen':
        config = dict(family='lr', group='original', params={'C': 1.0}, sigmoid=False, indicators=False)
        checkpoint = artifact('baseline_results/logistic_regression.joblib')
    else:
        config = fixed_models()[args.variant]
        checkpoint = artifact('final_results/models.joblib')
    print(json.dumps(dict(variant=args.variant, selected=args.variant == plan['primary'],
        configuration=config, feature_count=len(plan['groups'][config['group']]),
        checkpoint=checkpoint.relative_to(ROOT).as_posix(),
        evaluation_location=f'results/results.json: classification.results.metrics.{args.variant}',
        frozen_test_metrics=load_json('final_results/results.json')['metrics'][args.variant]), indent=2))

def weighted_draw_metrics(y, p, codes, weights):
    """Exact weighted ROC/AP with ties; sufficient statistics for other scores."""
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    size = weights.shape[1]
    aggregate = lambda a: np.bincount(codes, weights=a, minlength=size)
    n = weights @ aggregate(np.ones(len(y)))
    positive = weights @ aggregate(y)
    negative = n - positive
    pred = p >= 0.5
    tp = weights @ aggregate(y * pred)
    fp = weights @ aggregate((1 - y) * pred)
    fn = positive - tp
    divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    result = dict(accuracy=divide(n - fp - fn, n), precision=divide(tp, tp + fp), recall=divide(tp, positive), f1=divide(2 * tp, 2 * tp + fp + fn), log_loss=divide(weights @ aggregate(-(y * np.log(p) + (1 - y) * np.log1p(-p))), n), brier_score=divide(weights @ aggregate((y - p) ** 2), n))
    order = np.argsort(-p, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(p[order]) != 0), len(y) - 1]
    auc, ap = (np.zeros(len(weights)), np.zeros(len(weights)))
    for start in range(0, len(weights), 32):
        stop = min(start + 32, len(weights))
        w = weights[start:stop, codes[order]]
        tps = np.cumsum(w * y[order], axis=1)[:, ends]
        fps = np.cumsum(w * (1 - y[order]), axis=1)[:, ends]
        tpr = tps / positive[start:stop, None]
        fpr = fps / negative[start:stop, None]
        auc[start:stop] = np.trapezoid(np.c_[np.zeros(stop - start), tpr], np.c_[np.zeros(stop - start), fpr], axis=1)
        precision = np.divide(tps, tps + fps, out=np.zeros_like(tps, dtype=float), where=tps + fps != 0)
        ap[start:stop] = (np.diff(np.c_[np.zeros(stop - start), tpr], axis=1) * precision).sum(axis=1)
    result.update(roc_auc=auc, pr_auc_average_precision=ap)
    return result

def uncertainty(y, predictions, users, plan):
    codes, ids = pd.factorize(users)
    weights = np.random.default_rng(plan['seed']).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=plan['bootstrap_draws'])
    draws, absolute, paired = ({}, [], [])
    for name, p in predictions.items():
        if name.endswith('_raw_sensitivity'):
            continue
        draws[name] = weighted_draw_metrics(y, p, codes, weights)
        for metric in SCORE_NAMES:
            low, high = np.quantile(draws[name][metric], [0.025, 0.975])
            absolute.append(dict(model=name, metric=metric, low=float(low), high=float(high)))
    primary = plan['primary']
    pairs = [(name, ref) for name in plan['models'] if name != 'original_lr_refit' for ref in ['official_frozen', 'original_lr_refit']]
    pairs += [(primary, 'enhanced_lr'), (primary, 'xgboost')]
    for name, ref in pairs:
        a, b = (metrics(y, predictions[name]), metrics(y, predictions[ref]))
        for metric in SCORE_NAMES:
            diff = draws[name][metric] - draws[ref][metric]
            low, high = np.quantile(diff, [0.025, 0.975])
            row = dict(model=name, reference=ref, metric=metric, delta=a[metric] - b[metric], low=float(low), high=float(high))
            if name == primary and ref == 'official_frozen' and (metric in ['log_loss', 'brier_score']):
                lo, hi = np.quantile(diff, [0.0125, 0.9875])
                row.update(primary_adjusted_low=float(lo), primary_adjusted_high=float(hi))
            paired.append(row)
    return (absolute, paired)

def subgroup_scores(data, fitting, predictions, plan):
    cohorts = {}
    for key in ['user_id', 'business_id']:
        seen = data[key].isin(set(fitting[key])).to_numpy()
        cohorts[key + '_seen_in_fit'] = seen
        cohorts[key + '_absent_from_fit'] = ~seen
    cohorts.update(user_history_10_19=data.user_review_count.lt(20).to_numpy(), user_history_20_49=data.user_review_count.between(20, 49).to_numpy(), user_history_50_plus=data.user_review_count.ge(50).to_numpy(), restaurant_history_0=data.restaurant_review_count.eq(0).to_numpy(), restaurant_history_1_19=data.restaurant_review_count.between(1, 19).to_numpy(), restaurant_history_20_plus=data.restaurant_review_count.ge(20).to_numpy(), snapshot_price_missing=data.price_missing.eq(1).to_numpy(), snapshot_price_known=data.price_missing.eq(0).to_numpy())
    for label, values in [('year', data.date.dt.year.astype(str)), ('month', data.date.dt.to_period('M').astype(str))]:
        cohorts.update({label + '_' + v: values.eq(v).to_numpy() for v in sorted(values.unique())})
    y = data.target_like.to_numpy()
    rows, intervals = ([], [])
    for name, mask in cohorts.items():
        n, pos = (int(mask.sum()), int(y[mask].sum()))
        if not n:
            rows.append(dict(cohort=name, model='all', rows=0, positive=0))
            continue
        for model, p in predictions.items():
            if model.endswith('_raw_sensitivity'):
                continue
            scores = metrics(y[mask], p[mask]) if n >= 50 and min(pos, n - pos) >= 10 else dict(log_loss=float(np.mean(-(y[mask] * np.log(np.clip(p[mask], 1e-15, 1 - 1e-15)) + (1 - y[mask]) * np.log1p(-np.clip(p[mask], 1e-15, 1 - 1e-15))))), brier_score=float(np.mean((y[mask] - p[mask]) ** 2)))
            rows.append(dict(cohort=name, model=model, rows=n, positive=pos, like_ratio=pos / n, **{k: v for k, v in scores.items() if k not in ['calibration', 'confusion_matrix_tn_fp_fn_tp']}))
        codes, ids = pd.factorize(data.loc[mask, 'user_id'])
        w = np.random.default_rng(plan['seed']).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=plan['bootstrap_draws'])
        count = np.bincount(codes)
        a, b = [np.clip(predictions[k][mask], 1e-15, 1 - 1e-15) for k in [plan['primary'], 'official_frozen']]
        for metric in ['log_loss', 'brier_score']:
            loss = lambda p: -(y[mask] * np.log(p) + (1 - y[mask]) * np.log1p(-p)) if metric == 'log_loss' else (y[mask] - p) ** 2
            d = loss(a) - loss(b)
            with threadpool_limits(limits=8):
                delta = w @ np.bincount(codes, weights=d) / (w @ count)
            low, high = np.quantile(delta, [0.025, 0.975])
            intervals.append(dict(cohort=name, rows=n, clusters=len(ids), metric=metric, delta=float(d.mean()), low=float(low), high=float(high)))
    return (rows, intervals)
