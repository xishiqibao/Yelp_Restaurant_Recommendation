# Final modeling findings and technical review

**History-only XGBoost remains the finalized classifier.** It improves rating
discrimination and probability quality over LR while reducing dependence on
retrospective attributes. Recommendation optimization demonstrates interpretable
trade-offs, but low observed-positive Recall@5 does not demonstrate improved future
restaurant-choice recovery. No estimator, calibrator or policy was tuned in this review.

## Data, chronology and leakage review

The original target remains stars >=4 versus 1–3. Samples are first recorded
user–restaurant **reviews**, with at least ten strictly earlier local restaurant
reviews. Earlier repeats/ratings update history; current and equal-timestamp outcomes
do not. A first recorded review does not prove a first visit. Counts come from
earlier reviews, not full-snapshot business/user totals; IDs/current targets are
never predictors. The original 153,907 development rows previously matched a full
raw reconstruction. Their CSV exports are now preserved privately in backup.

| Stage | Fit / calibration / evaluation rows | Chronology |
|---|---:|---|
| Official LR | 123,125 / none / 30,782 | Fit before May 28, 2017; validate later original-training rows |
| Earlier check 1 | 76,949 / 5,002 / 17,038 | Fit before Sep 2014; calibrate Sep–Dec; check 2015 |
| Earlier check 2 | 93,904 / 5,085 / 16,629 | Fit before Sep 2015; calibrate Sep–Dec; check 2016 |
| Later comparative assessment | 115,618 / 7,507 / 30,782 | Fit before Jan 2017; calibrate to May 28; original validation |
| Final refit/test | 145,524 / 8,383 / 35,845 | Fit before Sep 2018; calibrate to Feb 10, 2019; test to Jan 19, 2022 |

The original test cutoff is 2019-02-10 21:58:55. Test has 4,632 users, 3,445
restaurants and 75.04% positives. Weights, imputation/scaling and calibration stay
fixed, while histories incorporate strictly earlier held-out feedback sequentially.
This assumes availability at posting time; it is not a frozen-history batch forecast
or a logged recommendation-request trial. Ten reviews need not mean ten restaurants.

The test was excluded from classifier fitting/tuning/calibration in this implementation,
but was descriptively examined and overlaps earlier team Yelp research. It is not
a completely unseen or globally independent confirmation dataset. Recommendation
replay explicitly uses these already-exposed outcomes.

Snapshot attributes/prices/categories lack historical vintages. Their direct and
derived channels can leak later metadata into earlier predictions. History-only
features remove these channels but not retrospective restaurant/city selection,
survivorship or unversioned review edits. No claim of complete temporal validity is
made. Downstream snapshot budget/category/open-status filters reintroduce vintage
uncertainty even with the history-only classifier.

## Features, models and development evidence

Original inputs: 27 attributes, 38 category indicators, five user histories, three
restaurant histories and five interactions (78 total). Fifty added inputs produce
128: causal global priors, strength-20 smoothing, log counts, 180/365-day activity/
preferences, recency and 180-day half-life signals, user/item interactions, earlier
tip activity, month/weekend indicators. Current-review text/votes, full-snapshot
user totals and external datasets are excluded. The 54-input history-only set
removes all direct/derived price/category/attribute channels, sacrificing explicit
learned cuisine/price preference in exchange for reduced vintage risk.

Completed development used four configurations per family/input set and two earlier
chronological checks (72 fits). Mean raw log loss selected configurations; sigmoid
was selected only if earlier checks improved log loss by >.0005 without worsening
Brier. No random validation/early-stopping split crossed chronology.

- LR uses fitting-only median fill, scaling, L2/LBFGS. Official C=1 has no added
  missing flags; enhanced LR uses fit-derived indicators and C=10.
- Conventional GBDT is sklearn histogram boosting: native missing handling, 200
  rounds, 15 leaves, rate .05, minimum leaf 50, L2=10.
- XGBoost uses native missing handling, depth 3, 500 rounds, rate .05, child weight
  20, L2=10, L1=0, row/column sampling .8/.9, seed 242 and existing CUDA.
- Enhanced classifiers retain their development-selected sigmoid-on-logit
  calibration. No class weighting, new search or threshold tuning is performed.

In later development assessment, feature engineering reduces raw log loss from
.51684 to .51252 for LR, .51568 to .51103 for GBDT and .51538 to .51018 for XGBoost.
Additional model-complexity gains over enhanced LR are smaller: about .00149 for
GBDT and .00234 for full XGBoost. A same-C LR control confirms a feature gain beyond
regularization. Exploratory fixed-XGBoost ablations worsen log loss by .00317
without recent histories, .00142 without smoothing/interactions, and only about
.00013/.00012 without tips/calendar. Correlated blocks are not additive causal
attributions. Extra seeds vary little; 800 rounds did not improve the earlier-check
average. These are preserved historical results, not new optimization.

## Frozen final classification results

Enhanced rows use their preselected calibrators. PR-AUC is average precision.

| Model | ROC-AUC | PR-AUC | Log loss | Brier |
|---|---:|---:|---:|---:|
| Constant fitting prevalence | .50000 | .75037 | .57739 | .19383 |
| Historical user rate | .68811 | .85877 | .52274 | .17275 |
| Historical restaurant rate | .67699 | .84522 | .52437 | .17204 |
| Official LR | .74609 | .88707 | .48640 | .15836 |
| Original LR refit | .74756 | .88806 | .48532 | .15795 |
| Enhanced LR, 128 | .75447 | .89264 | .48021 | .15623 |
| GBDT, 128 | .75882 | .89493 | .47721 | .15516 |
| XGBoost, 128 | .76014 | .89586 | .47616 | .15485 |
| **History-only XGBoost, 54** | **.75953** | **.89524** | **.47647** | **.15492** |

| Classifier | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Official LR | .77478 | .78933 | .95464 | .86415 |
| Original LR refit | .77503 | .79030 | .95308 | .86409 |
| Enhanced LR | .77771 | .79929 | .93973 | .86384 |
| GBDT | .77841 | .80027 | .93906 | .86413 |
| Full XGBoost | .77905 | .79996 | .94081 | .86468 |
| **History-only XGBoost** | **.77874** | **.79972** | **.94074** | **.86451** |

At .5, primary TN/FP/FN/TP are 2,611/6,337/1,594/25,303. Specificity is only 29.18%:
high recall/F1 partly reflects the positive-heavy cohort. Precision improves but
recall decreases relative to LR; F1 changes little. Probability-score improvement
does not imply uniform threshold-metric improvement.

The 2,000-draw user-cluster bootstrap gives primary ROC-AUC [.75175,.76774], log
loss [.46577,.48689] and Brier [.15068,.15902] absolute 95% intervals. Paired log-loss
improvement is .00993 [.00792,.01198] versus official LR and .00884 [.00692,.01079]
versus matched refit: training recency alone does not explain it. Both predeclared
probability endpoints also favor the primary under the stated Bonferroni adjustment.
Full XGBoost's small advantage is uncertain (primary-minus-full log loss .00031,
interval [-.00019,.00086]); this is not an equivalence proof. History-only selection
remains the pre-test trade-off. Absolute interval overlap is not a paired test.

Gains appear in both seen/absent fitting cohorts, all three history bins and 34/36
months. Partial January 2022 has only 567 rows and an improvement interval including
zero. Cross-year absolute scores cannot isolate drift because cohorts/prevalence
and refitting differ. User clustering does not fully capture shared-item dependence,
training uncertainty, selection or prior exposure; other subgroup comparisons are
descriptive/unadjusted.

Primary mean p is 74.48% versus 75.04% observed; 10-bin ECE is .00732 versus LR's
.01417. Its sigmoid is nearly identity (slope 1.00199, intercept -.00028) and changes
log loss negligibly. Calibration slightly worsens GBDT in test and does not always
improve ECE; routes were not switched afterward. Sparse extreme bins and bin-dependent
ECE preclude perfect-calibration claims. Log loss/Brier also reflect discrimination
and outcome uncertainty. Review-conditioned calibration does not transfer automatically
to every unreviewed candidate or cold user.

## Low Recall@5: independent algorithm review

Underlying algorithms remain independent of any UI: arbitrary eligible pairs,
seen-item exclusion, `p-lambda*distance`, hard filters and optional binary coverage/
retention optimization. No LTR model is fitted. At lambda=.02 in the fixed 3 km
audit, balanced selection reduced mean proxy distance from 1.706 to .898 km for a
.57-percentage-point predicted-like reduction. This is an internal modeled trade-off,
not observed satisfaction or actual travel savings. No returned list violated the
recorded constraints; infeasible cases returned no list.

The exposed replay samples 340 positive user-months over 34 checkpoints, with month
weights. Unrestricted observed Recall@5 is .43% selected, .58% historical rating,
.85% LR and zero nearest. The selected-minus-LR interval [-1.77,+.87] percentage
points is inconclusive. These are conditional recorded-review metrics, not true
precision or visitation rates; unreviewed pairs are unknown, not dislikes.

**Independent audit:** all monthly cohorts and all four Recall/hit aggregates
reproduced using NumPy ordering, independently of the production optimizer/aggregator.
Raw hit-query counts are 1/340 selected, 2/340 rating, 3/340 LR and 0/340 nearest.
Pools average **5,557 candidates**; available future positives have median model
rank **1,168**, with 10th–90th percentiles roughly 186–2,991. Mean p is .780 for
available future positives versus .940 for selected alternatives (unweighted
diagnostics); median prior restaurant review counts are 184 versus 103.

No discrepancy was found in IDs, month windows, cohorts, ties, seen-item exclusion
or the checked metric aggregates. Feature-parity and exhaustive solver tests also
pass. This is evidence against these implementation explanations, not a proof that
all possible edges are error-free. Candidate-target coverage is 98.21%, so broad
retrieval loss is not the main explanation. Five slots cover only about .09% of a
typical pool. Conditional like prediction prioritizes a different outcome from
exposure/choice; catalog concentration, limited taste signals, unobserved context
and sparse observed matches matter. No model/policy was changed from this diagnosis.

## Verification, cleanup and remaining limitations

Before the final structural consolidation, the compact pipeline reproduced **all
13 frozen probability routes, scalar scores, confusion matrices, calibration bins
and 2,000-draw absolute/paired intervals**, with zero scalar differences. The earlier
numerical-equivalence and independent recommendation checks are retained under
`results.json.verification`; their source hashes identify the earlier audited
versions, not newly renamed modules. No test replay or experiment was needed for
the final organization-only cleanup.

The final consolidation retains numerical helper bodies, and verifies all five
final classifiers' predictions against the pre-consolidation helper on synthetic
inputs. All 12 synthetic tests pass, including temporal boundaries, feature parity,
eligibility, weighted metrics and exhaustive constrained-optimization checks.
`MANIFEST.json` records the final verification. All 25 consolidated payloads compare
identically with their source JSON documents or CSV cells; numeric strings from
CSV are retained without rounding. Original seals remain as historical records.
The new manifest verifies current paths; it does not pretend old research paths
remain in the active tree.

The original external backup contains **173 files / 100,910,053 bytes**, including
Git history. A supplementary snapshot in that same backup contains the entire
**67-file / 2,683,882-byte** pre-consolidation deliverable. Both inventories were
SHA-256 verified before removal. `MANIFEST.json` records their locations and hashes;
`project.py verify --backup` verifies every backed-up file and all consolidated
records. Restore original files into a separate workspace, not over the deliverable.

The final layout has **21 files and two subdirectories**, `models/` and `notebooks/`.
Essential code is in ten root Python files, with logistic regression, GBDT and
XGBoost constructors identifiable in their own named modules. Shared inference,
calibration, recipes and metrics remain in `models.py`. Separate result tables/configuration/
audits are consolidated in `results.json`; frozen protocol texts are combined in
`FROZEN_PROTOCOL.md`. Historical search logs, redundant metric exports, individual
audit artifacts, the proposal PDF and redundant figure are archived. This report
is the single historical findings document. The former data-policy document is
consolidated below. Both teammates' notebook files remain byte-identical to their
pre-consolidation versions, with outputs already cleared; preparation code still
uses the original notebook calculations. Authorship and published history remain
intact. The original proposal is recoverable from both external backups.

Exact official/final checkpoints remain in `models/`. Original row-level CSVs,
interim checkpoints, UI/server, older reports and search/freeze/fit drivers remain
recoverable externally. Current execution paths perform verification, controlled
preparation, inference and evaluation; historical fitting can be reproduced from
the archived drivers and retained fixed recipes when separately authorized. No raw
data, environment, separate Top-K project, published commit or branch/remote/tag
ref was changed; nothing was staged, committed or pushed.

`project.py inventory` reports exact live counts and bytes, including ignored local
checkpoints and, separately, preserved Git storage. The largest active file is the
1,668,676-byte final model bundle. The raw archive and external backups are excluded.

Remaining work is teammate review, course presentation and permission review before
publication. If real recommendation effectiveness is required, obtain exposure/
outcome or user-study evidence and reliable catalog/context data. More tuning on
the exposed holdout is not a substitute.

## Distribution policy and unresolved historical exposure

This project does not grant permission to redistribute Yelp data. The downloaded
agreement remains unmodified at `../archive/Dataset_User_Agreement.pdf` (February
16, 2021). An official [Yelp-hosted agreement](https://s3-media3.fl.yelpcdn.com/assets/srv0/engineering_pages/bea5c1e92bf3/assets/vendor/yelp-dataset-agreement.pdf)
is an older February 2020 version, not proof of the latest applicable terms. Both
contain academic/noncommercial limits, data display/distribution restrictions and
public-presentation/publication approval provisions. An exception for certain
academic summaries does not establish unrestricted raw-record or model-sharing
permission. The owner must confirm applicable permission before public release;
no external approval was obtained or assumed here.

- Raw files remain outside the repository. Teammates must obtain/use authorized
  copies; row-level train/test CSVs remain only in private backup and Git history.
- Notebook outputs/counters are absent and verification rejects their return.
  Execution may display restricted records or regenerate CSVs. Use the controlled
  adapter and never upload executed outputs.
- Checkpoints retain original bytes locally but are ignored by Git pending
  permission to share derived artifacts. An approved local team/course transfer
  process is needed; no blanket model license is granted.
- `results.json` contains academic aggregates, protocols, feature definitions and
  verification summaries, with no user IDs, review text or candidate prediction
  dumps. Source hashes and local backup locations are provenance, not public data.

[GitHub's file policy](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
warns above 50 MiB and blocks files above 100 MiB; browser uploads have a 25 MiB
limit. Current files are all below even the warning threshold. The largest
historical train blob is about 57.6 MiB: below the blocking limit but above the
warning threshold. No LFS installation or history migration was performed.

Ignore rules do not untrack files or erase earlier exposure. Published commits
still contain original CSVs and executed notebook outputs. GitHub HEAD has **not**
been cleaned remotely; even a later ordinary removal commit leaves historical data
recoverable. Addressing this requires an owner decision and possibly Yelp/GitHub
coordination or separately authorized history changes. Preserve the private backups;
do not upload them or `.git` wholesale. Size compliance and a clean working tree
do not establish redistribution clearance. Review permissions, historical exposure
and the intended upload before publishing. Cleanup does not rewrite history.
