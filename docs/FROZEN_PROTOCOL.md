# Frozen evaluation protocols

The two original protocol texts below are retained verbatim. Machine-readable recipes, outcome-access disclosures and original seals are in `results.json`.

<!-- Original: docs/classification_protocol.md -->

# Frozen final classification evaluation protocol

This protocol is specified before opening/scoring the original test partition in
this final-evaluation implementation. The runner seals its machine-readable copy,
source hashes and prior-result identities before model fitting. It then seals all
fitted classifiers/calibrators before loading test outcomes. Original baseline and
comparative artifacts are preserved. No test-guided tuning or replacement is allowed.

## Selection and refitting

Primary classifier: **history-only XGBoost, 54 inputs, sigmoid calibration**.
Development performance is close to the 128-input XGBoost while removing direct
and derived snapshot attribute/price/category channels. Its smaller attribute
dependency is preferred over the small validation-score advantage of the full set.
It still depends on the snapshot for the restaurant universe and is not claimed
completely free of retrospective-selection or revision risks.

Fixed comparisons:

| Name | Features | Configuration | Probability route |
|---|---:|---|---|
| Official frozen LR | Original 78 | Unchanged saved baseline checkpoint | Raw |
| Original LR refit | Original 78 | C=1, fitting medians, scaling, no new indicators | Raw |
| Enhanced LR | Engineered 128 | C=10, fitting medians + missing indicators, scaling | Sigmoid |
| GBDT | Engineered 128 | sklearn histogram GBDT, 200 rounds, 15 leaves, rate .05, minimum leaf 50, L2=10 | Sigmoid |
| XGBoost | Engineered 128 | Depth 3, 500 rounds, rate .05, child weight 20, L2=10, L1=0, row/column sampling .8/.9 | Sigmoid |
| History-only XGBoost (primary) | History-only 54 | Same XGBoost settings | Sigmoid |

All settings come from completed development experiments. Sigmoid choices follow
the earlier 2015/2016 selection record, rather than selecting whichever raw or
calibrated variant did best in the later development assessment. Raw probabilities
of the four calibrated classifiers will be reported only as locked sensitivity
comparisons, never used to switch the primary route after test access.

New classifiers use every eligible development sample dated **before 2018-09-01**.
The disjoint interval **[2018-09-01, 2019-02-10 21:58:55)** fits calibrators only.
The late calibration block is a fixed recency/size compromise chosen using
development chronology; its size is not selected by test performance. It was part
of development model selection, so its fitting scores are not independent evidence.
Calibrators use the existing sigmoid-on-logit implementation (C=100). They are
never fitted on base-model training rows or refitted after test access. No automatic
early stopping, additional search, seed selection or class reweighting is performed.
Seed 242 and eight CPU threads / XGBoost CUDA follow the existing experiments.

The official checkpoint keeps its original pre-May-2017 fitting history. Its refit
comparison isolates the effect of the more recent common fitting period. No official
checkpoint, implementation, validation result or original processed file is changed.
Only one compact bundle of finalized comparison models will be generated.

Naive references: (1) constant positive prevalence in the common final fitting
period (majority-positive at .5); (2) Beta(1,1)-smoothed strictly earlier user like
rate; (3) analogous restaurant like rate, with fitting prevalence as fallback when
no restaurant history exists. These retain the prior project definitions.

## Fixed sample and feedback rules

Original stars>=4 target, first recorded user–restaurant review, at least 10
strictly earlier local restaurant reviews, original feature definitions and
original global test cutoff are retained. Test is the original `test.csv`, including
all its eligible samples. The known release endpoint is 2022-01-20 exclusive.
All sample IDs and original feature values must match a full raw reconstruction.

Histories update from strictly earlier feedback, including earlier test reviews
and tips. Current/same-timestamp/later outcomes cannot enter a query's inputs.
Model weights, imputation/scaling and calibration remain frozen throughout test.
This evaluates sequential posted-review prediction, not an all-at-once forecast
from frozen February 2019 histories, and assumes feedback is available at its date.
Test labels may enter only later histories, never model fitting or calibration.

## Metrics, uncertainty and fixed analyses

All routes use threshold .5. Report ROC-AUC, PR-AUC as average precision, accuracy,
positive-class precision/recall/F1, log loss, Brier score, confusion matrix, mean
probability, observed prevalence and 10 equal-width reliability bins/ECE. Report
specificity as a descriptive complement to positive-class recall. No thresholds,
bins, feature blocks or policies are selected from test scores.

Use 2,000 paired user-cluster bootstrap draws, seed 242, preserving each sampled
user's rows and row-weighted estimands. Report absolute 95% intervals for the eight
requested performance measures and paired differences for new classifiers versus
the official frozen and matched refit LR, plus primary versus enhanced LR and
full-feature XGBoost. Primary probability endpoints are log loss and Brier score
versus official frozen LR; additionally report individual 97.5% intervals for
these two endpoints (Bonferroni family coverage >=95%). Other intervals are
descriptive/unadjusted. No claim of equivalence is based on failure to reject.
Shared-restaurant dependence, model-selection history and fixed fitted-model
uncertainty are not fully captured by user clustering.

Predetermined subgroups: calendar year/month; users/restaurants present or absent
from common fitting samples; user prior-review counts 10–19 / 20–49 / 50+;
restaurant prior-review counts 0 / 1–19 / 20+; and restaurant price known/missing
(diagnostic snapshot characteristic, not a primary-model input). Report all
eligible subgroup sizes, positives, probability scores and classification metrics.
For groups with fewer than 50 rows or fewer than 10 observations in either class,
report counts and probability scores only. Subgroup paired log-loss/Brier intervals
for primary versus official LR are descriptive; no subgroup-driven retraining.

Compare primary raw/calibrated reliability and every classifier's score changes
against the existing validation results. The final chronological period is longer
and different in prevalence/cohort, so temporal improvement/deterioration is not
attributed solely to the model. Calendar 2020/2021 comparisons are descriptive;
no pandemic or causal claim follows from them.

## Exposure and interpretation

The test is reserved from classifier fitting/selection/calibration in this
implementation. It is **not completely unseen data**: the team inspected full
corpus distributions and test missingness/overlap; the initial review read the
exported test for integrity statistics; and separate earlier Yelp research used
overlapping observations. That research is not imported, modified or retuned here,
but its existence precludes calling this globally independent confirmation.

The measured probability concerns a positive observed first review by a user with
substantial local history. It is not demonstrated satisfaction probability for
every unvisited candidate. Snapshot attributes lack historical vintages, review/tip
edits are not fully versioned, and exposure/visit/current-context labels are absent.
Retrospective metrics do not establish live recommendation or utility gains.

The primary classifier is fixed regardless of test ordering. Report contradictions
or weak gains openly; do not search for a new winner. A later recommendation phase
may combine these probabilities with distance and explicit constraints, but no
learning-to-rank, serving or decision-optimization implementation is in this stage.


---

<!-- Original: docs/recommendation_protocol.md -->

# Classification-based recommendation and decision evaluation

Classification models, feature definitions, calibrators and all prior results are
finalized and immutable. This stage never fits a classifier, calibrator or ranking
model. The original proposal specifies top-five choices using like probability
minus distance penalty, nearest/historical-rating comparisons and sensitivity
analysis. The authoritative checkout has teammate preprocessing but no prior
decision module. The separate completed Top-K project is not consulted or modified.

## Queries, eligibility and features

Queries specify user, as-of time and explicit latitude/longitude. At least ten
strictly earlier local restaurant reviews are required; otherwise personalized
scoring refuses with an explanation (no invented profile or extrapolated classifier
probability). Evaluation additionally requires activity in the last 365 days.
Candidate restaurants are Philadelphia, PA Restaurants with a strictly earlier
local review, valid coordinates, and no earlier review by the user of any rating.
This first-seen condition is an existence proxy, not proof of opening status.
Repeated earlier reviews update histories but do not create repeat recommendations.
All eligible candidates are scored: no approximate retrieval, forced future targets
or negative sampling. Runtime features match all 78/128/54 training definitions.
For a completely unobserved catalog entity, zero earlier decayed activity is
encoded as zero, independent of whether a future event exists in the raw file.
The old batch helper leaves this count missing for entities absent from the entire
file; this edge is outside the default previously-observed candidate universe.
All eligible-pair inputs retain exact parity with the frozen definitions.

The frozen final models may be used only at/after their last calibration timestamp
(2019-02-10 21:58:55) and before the known release endpoint (2022-01-20). The default
prototype is explicitly archival, not a current restaurant availability service.
Same-timestamp/current/later reviews and tips are excluded. No current outcome is
required for arbitrary-pair scoring. Names/categories/prices/coordinates come from
the dataset snapshot and carry vintage limitations. Open status is not used in the
default retrospective pool; an explicit snapshot-open-only switch is labeled as
a sensitivity assumption. Unknown prices are permitted without a price constraint
and excluded when a price cap is requested. Unknown/invalid coordinates are
excluded. Category inclusion means ANY supplied exact tag, exclusion means NONE.
Category tags are not verified dietary/allergen guarantees. Price is ordinal tier
1–4, not a dollar budget. There is no fabricated current user location.

## Fixed policies and optimization

Default K=5 and utility u_i=p_i-lambda*d_i, where p is frozen calibrated positive
rating probability and d is straight-line kilometers. Default lambda=.02 means
one extra kilometer costs two probability points. Users can change weights and
constraints; no weight is learned from outcomes. Hard radius, price and category
filters are applied before list selection. Fewer than K eligible candidates yields
an explicitly short list; no hard constraint is silently relaxed.

For uncoupled choices, sorting utility is the exact cardinality-constrained optimum.
Optional binary MILP maximizes sum(u_i*x_i)+gamma*sum(y_g), subject to exactly
min(K,N) selected items; y_g <= sum(category-family incidence*x); at least a
requested number of covered families; and sum(p_i*x_i) >= rho times the best
feasible probability-only list's sum. Seven declared overlapping category families
provide a transparent, imperfect diversity surrogate. Gamma=.02 and rho=.95 are
fixed scenario assumptions, not optimized from outcomes. A three-second solve
budget is used. Certified optima and validated feasible-but-uncertified incumbents
are distinguished; infeasible/invalid/unfinished solves return no fabricated list.
No relaxation of the radius/budget/category rules occurs.

The list is a menu of alternatives for a possible outing, not an itinerary. Its
mean p, distance and utility are model-based list surrogates. Sum of probabilities
is not expected visits, and neither sum nor mean implies a realized user choice.

## Development protocol and fixed evaluation cohorts

Protocol choices and scenarios use the proposal and pre-test data only. A
development simulation is run at the original cutoff using strictly earlier
histories; final classifier fitting/calibration have already ended by that time.
This avoids applying the final calibrator to times before it was available.
No subsequent outcomes are used in this development simulation.

After recording protocol/source/model hashes and completing development parity
checks/simulation, perform exposed-holdout replay at each month start from March
2019 through December 2021 (34 months). This period has already been seen in
classification evaluation and overlaps earlier Yelp research. Results are
retrospective, exposed-holdout analyses, never independent untouched tests.

Two separate query cohorts are retained:

1. Outcome-independent decision audit: ten eligible active users per month chosen
   by SHA-256(seed=242, month, user), independent of subsequent reviews. At the
   development cutoff use 20 active users. Each audit query is simulated with two
   origins: last strictly earlier reviewed restaurant coordinates (a historical
   proxy, not current location), and fixed city-center coordinates 39.9526,-75.1652.
2. Observed-positive replay: schedule all eligible active users from past data;
   identify those with a first-recorded 4/5-star restaurant review during the next
   calendar month; select up to ten per month by the same outcome-independent
   within-cohort hash. This is explicitly outcome-conditioned accuracy sampling,
   not an outcome-independent population success rate. Month weights N_positive/n
   preserve the scheduled positive-query distribution. All their positive targets
   remain in denominators, including targets not yet known or removed by constraints.
   Their origin is the last earlier restaurant proxy. Never force a target into
   the pool. Observed-positive metrics are not visitation or true precision.

Future outcomes are used only to identify/score the second descriptive cohort.
Policy parameters and classifier choices stay fixed. No outcome-conditioned cohort
is used for the outcome-independent utility/coverage audit.

## Fixed comparisons and reported quantities

For each same hard-filter pool, compare probability-only, nearest, historical
smoothed-rating (prior strength 20, causal global star prior) and balanced utility.
An official-frozen-LR probability list provides a classifier sensitivity comparison.
All classifiers remain selectable through the prototype without retraining.

Core scenarios: unrestricted relevance; radius 3 km with lambda 0/.02/.05/.10;
radius 1/5 km at lambda .02; radius 3 km with price cap 2; radius 3 km with Italian
category inclusion; radius 3 km/price 2 plus at least three families, gamma .02 and
rho .95; K=3/10 at radius 3 km/lambda .02; and radius 3 km/lambda .02 restricted to
snapshot-open businesses as a labeled sensitivity. Coupled diversity is separately
reported against its item-feasible probability upper-bound reference, not passed
off as an identical feasible set to unconstrained baselines. Other comparisons
share the exact pool, K and weights. No policy selected after replay is called a
new confirmed winner.

Decision audit: candidate/pool sizes, fill/empty/infeasible/uncertified rates, hard
constraint violations, selected predicted p, distance, p-lambda*d, family coverage,
model agreement, catalog coverage, solver timing and optimality status. Utilities
are evaluated at each scenario's fixed lambda; higher internal utility is an
optimization result under assumptions, not observed uplift. Penalty sensitivities
are a trade-off frontier, not hyperparameter search. Origins/preferences/budgets
in these scenarios are assumptions, not actual recorded user requests.

Observed replay: query-macro observed Recall@K, any-target hit rate and binary
observed NDCG@K; retain all future positives in Recall/ideal-DCG denominators.
Report base/constraint candidate-target coverage. Unreturned/unreviewed pairs are
unobserved, not dislikes; no true Precision@K or false-positive rate is claimed.
Report monthly positive-query and sampled counts. Use 1,000 paired user-cluster
bootstrap draws (seed 242) for primary Recall@5 policy differences and decision
utility/distance contrasts, with month sampling weights for the positive cohort.
Intervals are descriptive and unadjusted; sparse events and shared-item dependence
limit interpretation. Simulated utility and observed-review replay are kept apart.

Preserve only compact protocol/development audit/aggregate results and small
examples, no query-candidate matrices, fitted models, prediction dumps or redundant
datasets. Recheck all frozen classification artifact/source hashes after completion.
Remaining live-system, preference elicitation and final presentation work is
documented in the consolidated recommendation report.


---

