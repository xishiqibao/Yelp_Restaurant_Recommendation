"""Synthetic temporal, probability, inference and optimization tests; no real-data fitting."""
import itertools,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,brier_score_loss
from src.models import chronological_split,metrics,weighted_draw_metrics,fixed_models
from src.prepare import ROOT,rebuild
from src.project import load_json
from src.features import engineer,global_priors,history_features
from src.recommend import Snapshot,distance,feasible,optimize
class ProtocolTests(unittest.TestCase):

    def test_timestamp_ties_stay_together(self):
        data = pd.DataFrame({'date': pd.to_datetime(['2010-01-01'] * 7 + ['2011-01-01'] * 3), 'review_id': list('abcdefghij')})
        train, valid, cutoff = chronological_split(data)
        self.assertEqual(len(train), 7)
        self.assertEqual(len(valid), 3)
        self.assertEqual(cutoff, pd.Timestamp('2011-01-01'))

    def test_history_ties_repeats_and_future_outcomes(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            attrs = {name: 'True' for name in ['RestaurantsTakeOut', 'BusinessAcceptsCreditCards', 'RestaurantsDelivery', 'RestaurantsReservations', 'OutdoorSeating', 'RestaurantsGoodForGroups', 'HasTV', 'GoodForKids']}
            attrs.update(RestaurantsPriceRange2='2', Alcohol="u'none'", RestaurantsAttire="'casual'", WiFi="'free'", NoiseLevel="'quiet'")
            business = [dict(business_id='b' + str(i), name='fixture', address='', city='Philadelphia', state='PA', postal_code='19100', latitude=40.0, longitude=-75.0, is_open=1, categories='Restaurants, Pizza', attributes=attrs) for i in range(5)]
            path = raw / 'yelp_academic_dataset_business.json'
            path.write_text('\n'.join((json.dumps(r) for r in business)), encoding='utf-8')
            rows = [dict(review_id='r' + str(i), user_id='u', business_id='b' + item, stars=stars, date=date) for i, (item, stars, date) in enumerate([('0', 1, '2010-01-01 00:00:00'), ('1', 5, '2010-01-01 00:00:00'), ('0', 4, '2010-01-02 00:00:00'), ('2', 3, '2010-01-03 00:00:00'), ('3', 5, '2010-01-03 00:00:00'), ('4', 1, '2020-01-01 00:00:00')])]
            path = raw / 'yelp_academic_dataset_review.json'
            path.write_text('\n'.join((json.dumps(r) for r in rows)), encoding='utf-8')
            data, ns = rebuild(raw, '2019-01-01 00:00:00', 2)
            self.assertEqual(set(data.business_id), {'b2', 'b3'})
            self.assertTrue(data.user_review_count.eq(3).all())
            self.assertTrue(data.user_cuisine_review_count.eq(3).all())
            self.assertTrue(data.user_avg_stars.eq(10 / 3).all())
            self.assertTrue(ns['reviews'].iloc[:2].user_review_count.eq(0).all())
            rows[-1]['stars'] = 5
            path.write_text('\n'.join((json.dumps(r) for r in rows)), encoding='utf-8')
            again, _ = rebuild(raw, '2019-01-01 00:00:00', 2)
            pd.testing.assert_frame_equal(data, again)

    def test_constant_baseline_probability_scores(self):
        import numpy as np
        result = metrics(np.array([0, 1, 1, 1]), np.full(4, 0.75))
        self.assertEqual(result['roc_auc'], 0.5)
        self.assertEqual(result['pr_auc_average_precision'], 0.75)
        self.assertEqual(result['brier_score'], 0.1875)
        self.assertEqual(result['ece_10_equal_width_bins'], 0.0)


class FeatureTests(unittest.TestCase):

    def events(self):
        return pd.DataFrame(dict(user_id=['u'] * 5, date=pd.to_datetime(['2014-01-01', '2014-01-01', '2014-06-30', '2014-06-30', '2015-01-01']), stars=[1.0, 5.0, 4.0, 2.0, 1.0], target_like=[0, 1, 1, 0, 0]))

    def test_ties_windows_and_future_mutation(self):
        events = self.events()
        queries = events.iloc[[2, 4]].copy()
        first = history_features(events, queries, 'user_id', 'u_')
        self.assertEqual(first.loc[2, 'u_count'], 2)
        self.assertEqual(first.loc[2, 'u_like_180d'], 0.5)
        self.assertEqual(first.loc[2, 'u_last_timestamp_stars'], 3.0)
        self.assertEqual(first.loc[4, 'u_count'], 4)
        self.assertEqual(first.loc[4, 'u_count_180d'], 0)
        events.loc[events.date >= queries.loc[2, 'date'], 'stars'] = 5.0
        changed = history_features(events, queries.loc[[2]], 'user_id', 'u_')
        pd.testing.assert_frame_equal(first.loc[[2]], changed)

    def test_no_history_and_exact_window_boundary(self):
        events = self.events().iloc[:2]
        q = pd.DataFrame(dict(user_id=['u', 'other', 'u'], date=pd.to_datetime(['2014-01-01', '2014-01-02', '2014-06-30'])))
        hist = history_features(events, q, 'user_id', 'u_')
        self.assertTrue(hist.loc[:1, 'u_count'].eq(0).all())
        self.assertTrue(hist.loc[:1, 'u_like_180d'].isna().all())
        self.assertEqual(hist.loc[2, 'u_count_180d'], 2)
        np.testing.assert_allclose(hist.loc[2, 'u_ew_like'], 0.5)
        tips = history_features(events, q, 'user_id', 'tip_', ratings=False)
        self.assertEqual(tips.loc[2, 'tip_count'], 2)

    def test_global_prior_uses_no_current_outcomes(self):
        events = self.events()
        p, stars = global_priors(events, events)
        self.assertEqual(p[0], 0.5)
        self.assertEqual(p[1], 0.5)
        self.assertEqual(stars[2], 3.0)
        events.loc[4, 'target_like'] = 1
        p2, _ = global_priors(events, events)
        np.testing.assert_array_equal(p, p2)


class FinalTests(unittest.TestCase):

    def test_weighted_metrics_with_tied_scores_and_cluster_repeats(self):
        y = np.array([0, 1, 1, 0, 1, 0, 0, 1])
        codes = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        w = np.array([[1, 1, 1, 1], [2, 0, 1, 1], [0, 1, 3, 0]])
        for p in [np.array([0.1, 0.5, 0.5, 0.7, 0.9, 0.1, 0.2, 0.9]), np.full(8, 0.7)]:
            actual = weighted_draw_metrics(y, p, codes, w)
            for i in range(len(w)):
                sw = w[i, codes]
                for key, fun in [('roc_auc', roc_auc_score), ('pr_auc_average_precision', average_precision_score), ('log_loss', log_loss), ('brier_score', brier_score_loss)]:
                    self.assertAlmostEqual(actual[key][i], fun(y, p, sample_weight=sw), places=12)

    def test_choices_use_recorded_development_selection(self):
        models = fixed_models()
        self.assertEqual(models['history_xgboost']['group'], 'history_only')
        self.assertTrue(models['history_xgboost']['sigmoid'])
        self.assertEqual(models['history_xgboost']['params']['n_estimators'], 500)
        self.assertEqual(models['enhanced_lr']['params']['C'], 10.0)
        self.assertFalse(models['original_lr_refit']['indicators'])


class RecommendationTests(unittest.TestCase):

    def fixture(self):
        config = load_json('processed_data/dataset_config.json')
        static = config['feature_groups']['Restaurant Attributes'] + config['feature_groups']['Restaurant Categories']
        catalog = pd.DataFrame(0.0, index=[f'b{i}' for i in range(14)], columns=static)
        catalog['business_id'] = catalog.index
        catalog['price_level'] = 2.0
        catalog['price_missing'] = 0
        catalog['categories'] = 'Restaurants, Pizza, Italian'
        catalog['latitude'] = 40.0
        catalog['longitude'] = -75.0
        catalog['is_open'] = 1
        catalog['name'] = 'fixture'
        reviews = pd.DataFrame(dict(user_id=['u'] * 11 + ['v'], business_id=[f'b{i}' for i in range(11)] + ['b12'], review_id=[f'r{i}' for i in range(12)], date=pd.to_datetime(['2018-01-01'] * 10 + ['2018-06-01'] * 2), stars=[1.0, 2.0, 3.0, 4.0, 5.0] * 2 + [5.0, 1.0]))
        reviews['target_like'] = (reviews.stars >= 4).astype(int)
        reviews['price_level'] = 2.0
        tips = reviews[['user_id', 'business_id', 'date']].iloc[[0, 10]].copy()
        return SimpleNamespace(catalog=catalog, reviews=reviews, tips=tips, masks={b: 1 for b in catalog.index})

    def test_arbitrary_pair_features_match_frozen_engineering_and_ties(self):
        data = self.fixture()
        at = pd.Timestamp('2018-06-01')
        snap = Snapshot(data, at)
        base, x = snap.pairs('u', ['b10', 'b12', 'b13'])
        self.assertTrue(base.user_review_count.eq(10).all())
        self.assertTrue(base.restaurant_review_count.eq(0).all())
        self.assertTrue(base.user_cuisine_review_count.eq(10).all())
        ref = engineer(base, data.reviews, data.tips)
        np.testing.assert_allclose(x.loc[:1, ref.columns], ref.iloc[:2], rtol=1e-10, atol=1e-10, equal_nan=True)
        self.assertEqual(x.loc[2, 'r_ew_count'], 0.0)
        changed = self.fixture()
        changed.reviews.loc[changed.reviews.date >= at, 'stars'] = 5.0
        changed.reviews['target_like'] = (changed.reviews.stars >= 4).astype(int)
        _, again = Snapshot(changed, at).pairs('u', ['b10', 'b12', 'b13'])
        pd.testing.assert_frame_equal(x, again)
        with self.assertRaises(ValueError):
            snap.pairs('v', ['b10'])

    def test_eligibility_and_missing_price(self):
        data = self.fixture()
        snap = Snapshot(data, pd.Timestamp('2018-06-02'))
        meta, _ = snap.candidates('u', 40.0, -75.0)
        self.assertEqual(set(meta.business_id), {'b12'})
        frame = self.policy_frame()
        frame.loc[0, 'price_level'] = np.nan
        self.assertNotIn('a', set(feasible(frame, max_price=2).business_id))
        self.assertEqual(set(feasible(frame, include=['Italian']).business_id), {'a', 'b'})

    def policy_frame(self):
        return pd.DataFrame(dict(business_id=list('abcd'), like_probability=[0.9, 0.85, 0.84, 0.75], distance_km=[3.0, 1.0, 0.5, 0.1], historical_stars=[4.5, 4.0, 4.2, 3.8], price_level=[2.0, 2.0, 1.0, 3.0], categories=['Italian', 'Pizza, Italian', 'Chinese', 'Indian']))

    def test_milp_matches_enumeration_and_does_not_relax(self):
        frame = self.policy_frame()
        selected, status = optimize(frame, k=2, penalty=0.02, min_families=2, retention=0.95)
        values = []
        for ids in itertools.combinations(range(4), 2):
            subset = frame.iloc[list(ids)]
            if len(set(['italian' if i < 2 else 'asian' if i == 2 else 'indian' for i in ids])) < 2:
                continue
            if subset.like_probability.sum() < 0.95 * (0.9 + 0.85):
                continue
            values.append((subset.like_probability - 0.02 * subset.distance_km).sum())
        self.assertEqual(status['status'], 'optimal_milp')
        self.assertAlmostEqual(selected.utility.sum(), max(values), places=8)
        empty, state = optimize(frame.iloc[:2], k=2, min_families=3)
        self.assertTrue(empty.empty)
        self.assertEqual(state['status'], 'infeasible_or_unfinished')
        chosen, state = optimize(frame.iloc[:2], k=5)
        self.assertEqual(len(chosen), 2)
        self.assertTrue(state['shortlist'])

    def test_distance_and_uncoupled_exact_solution(self):
        self.assertAlmostEqual(float(distance(40.0, -75.0, 40.0, -75.0)), 0.0)
        frame = self.policy_frame()
        chosen, _ = optimize(frame, k=2, penalty=0.1)
        expected = frame.assign(u=frame.like_probability - 0.1 * frame.distance_km).nlargest(2, 'u')
        self.assertEqual(set(chosen.business_id), set(expected.business_id))

if __name__=='__main__':unittest.main()
