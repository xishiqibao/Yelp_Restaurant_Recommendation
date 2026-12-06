# Yelp restaurant rating classification

Final course deliverable comparing logistic regression, histogram GBDT and XGBoost.
**History-only XGBoost with its frozen sigmoid calibrator is the selected model.**
Read [REPORT.md](docs/REPORT.md) for findings, uncertainty, limitations, authorship and
sharing restrictions; [FROZEN_PROTOCOL.md](docs/FROZEN_PROTOCOL.md) contains the original
classification and recommendation evaluation protocols.

## Structure

```text
src/
  __init__.py               Package marker
  prepare.py                Team notebook adapter and pre-test integrity checks
  features.py               Temporal feature engineering
  logistic_regression.py    Original baseline/refit and enhanced logistic regression
  gbdt.py                   Conventional histogram GBDT implementation
  xgboost_model.py          Full and selected history-only XGBoost implementations
  models.py                 Shared dispatch, recipes, calibration, inference and metrics
  evaluate.py               Classification reproduction and recommendation evaluation
  recommend.py              Candidate features, inference and constrained optimization
  project.py                Result loading, integrity verification and inventory
tests/
  test_pipeline.py          Synthetic temporal, inference, metric and solver tests
docs/
  REPORT.md                 Comprehensive findings and distribution policy
  FROZEN_PROTOCOL.md        Original frozen protocol texts
results/
  results.json              Frozen evidence, configuration and feature dictionary
models/
  baseline.joblib   Official logistic regression checkpoint (local only)
  final.joblib      Five finalized comparison classifiers (local only)
notebooks/
  data_preparation.ipynb  Essential teammate preprocessing; used by src/prepare.py
  data_exploration.ipynb  Teammate contribution/reference, with outputs cleared
README.md           Usage and file map
MANIFEST.json       Integrity hashes, backup locations and recovery inventory
.gitignore
.gitattributes
```

There are 22 files and six subdirectories, excluding `.git`. No UI, generated
row-level data, historical search logs, separate audit directory or figures are
needed. The report's tables replace the redundant figure. The report and frozen
protocols retain their original contents, including historical layout references;
this README describes the current organization. Run the commands below from the
repository root so Python can resolve the `src` package.

## Verification

Use the existing environment; no installation or environment changes are required:

```powershell
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.project verify
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m unittest discover -s tests -v
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.project recipe
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.project inventory
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.project verify --backup
```

Default verification does not load raw data, fit models or replay outcomes. The
backup check verifies both external inventories and compares all 25 consolidated
records to their original JSON/CSV payloads. Checkpoints and both notebooks retain
their pre-consolidation bytes. `MANIFEST.json` hashes the final deliverable files;
editing those files intentionally requires regenerating their hashes after review.
The manifest's `files` keys use current paths; `layout_reorganization.relocations`
maps the previous layout to this one. Historical `original_path` and earlier audit
references remain unchanged because they identify files in the external backups.
Only load trusted joblib files.

## Model implementations and saved results

Each named module contains its actual estimator constructor (`build`), a frozen
checkpoint inference function (`predict`), and a small CLI. Shared fitting-window
rules, calibration, inference, recipes and evaluation stay centralized. No Random
Forest classifier is implemented in this deliverable; no additional model was added.

| Implementation | Variant / features | Distinction |
|---|---|---|
| `src/logistic_regression.py` | `official_frozen` / original 78 | Official baseline: C=1, median fill, scaling, no added missing flags or sigmoid; original fitting window |
| `src/logistic_regression.py` | `original_lr_refit` / original 78 | Same baseline recipe, historically refit on the final fitting window |
| `src/logistic_regression.py` | `enhanced_lr` / engineered 128 | C=10, missing flags and frozen sigmoid; module default |
| `src/gbdt.py` | `gbdt` / engineered 128 | Histogram GBDT, native missing handling, frozen sigmoid |
| `src/xgboost_model.py` | `xgboost` / engineered 128 | Full-feature XGBoost comparator, frozen sigmoid |
| `src/xgboost_model.py` | `history_xgboost` / history-only 54 | **Selected classifier**; reduced snapshot dependence; module default |

Run a module to print its frozen configuration and existing test scores. These
commands do not fit, calibrate, tune, or rerun evaluation:

```powershell
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.logistic_regression --variant official_frozen
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.logistic_regression --variant enhanced_lr
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.gbdt
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.xgboost_model --variant xgboost
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.xgboost_model --variant history_xgboost
```

`--variant original_lr_refit` selects the matched refit in the LR module. To score
an existing feature table, append `--features path/to/features.csv`; the CLI prints
like probabilities without writing files. This expects already-built, temporally
valid features, not raw reviews or arbitrary IDs. Use `src/prepare.py`/`src/features.py` for
observed rows and `src/recommend.py` for arbitrary eligible user–restaurant pairs.
Missing required columns cause an error rather than silently changing the feature
set. For in-memory inference:

```python
from src.xgboost_model import predict
probabilities = predict(feature_frame)  # Frozen selected model plus its calibrator
```

`build(params, seed=242, ...)` constructs an **unfitted** estimator using a recipe
from `src.models.fixed_models()`; LR also accepts `indicators` to distinguish the
original and enhanced preprocessing. Constructor expressions retain the original
numerical settings. Shared dispatch is available as `src.models.estimator(...)`.

All final scores are in `results/results.json` under
`classification.results.metrics.<variant>` (including `official_frozen`). Absolute
and paired uncertainty are in `classification.intervals`/`paired_intervals`, and
subgroup evidence is in `classification.subgroups`/`subgroup_intervals`. The official
baseline's original validation scores are in `baseline.results.validation`.
Development selection records are in `development.selection`; historical feature
ablations and model comparisons are explained in [REPORT.md](docs/REPORT.md). The final
configuration/feature lists are in `classification.protocol.models`/`groups`.

## Reproduction and inference

The original authorized Yelp archive remains at `../archive/`. Alternatively set
`YELP_RAW_DIR` or pass `--raw`. These optional commands reconstruct in memory and
print diagnostics; they do not fit or save datasets, predictions or new artifacts:

```powershell
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.prepare --raw ../archive
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.evaluate --raw ../archive --bootstrap
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.evaluate --raw ../archive --recommendation
```

The last two access already-exposed outcomes; they are reproduction checks, not
independent tests. Prior completed checks are retained under `verification` in `results/results.json`.
They need not be rerun for review. Full raw scans can take several minutes.

`results/results.json` is organized into `data`, `baseline`, `development`, `classification`,
`recommendation` and `verification`. It retains exact JSON payload values and
original CSV cells as strings; `src.project.load_table` restores the original pandas
CSV type inference. Metrics, calibration bins, absolute/paired intervals, subgroup
evidence, model recipes, outcome-access disclosures and feature ordering are retained.
Historical experimental findings are consolidated in the report. Original source
paths inside frozen records describe the research workspace, not current paths.

The named model modules retain the original estimator/preprocessing constructors;
`src/models.py` retains shared calibration, fixed recipes, inference and evaluation.
`src.features.build(raw)` reconstructs development features. Training
boundaries, versions and seeds are recorded under `classification.protocol`.
Historical search/fitting drivers are archived, not default execution paths. Restore
them to a separate workspace only if historical training reproduction is authorized.
No models were retrained during cleanup.

The CLI exposes the underlying recommendation and decision algorithms without a UI:

```powershell
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.recommend --user ELIGIBLE_USER_ID --as-of '2020-01-01' --latitude 39.9526 --longitude -75.1652 --radius 3 --max-price 2 --penalty .02
```

Use `--model` for finalized comparators; `--min-families 3 --coverage-bonus .02
--retention .95` enables list-level constrained selection. Probabilities concern
positive ratings conditional on a review, not visitation. Queries are archival
after calibration and before 2022-01-20, with explicit cold-user/infeasibility
handling. Snapshot metadata does not establish current availability.

## Recovery and sharing

The existing private external backup is
`D:/Code - VScode/INDENG242/Yelp_Classification_backup_20261205T152407Z/`.
Its original `repository/` contains the complete research workspace and Git history.
The added `compact_snapshot_20261206T005957Z/repository/` contains every file from the
67-file version before this consolidation. Both inventories were SHA-256 verified
before removal. Set `YELP_PROJECT_BACKUP` and, if needed, `YELP_PROJECT_SNAPSHOT` if
they move. Restore separately; do not upload either backup wholesale.

Raw records and row-level outputs are excluded. Both models remain local and
ignored pending permission to distribute derived artifacts. Do not execute and
commit notebook outputs; use the adapter for controlled reproduction. The report
documents unresolved restricted records already present in published Git history.
Nothing was staged, committed, pushed or rewritten. Review permissions before any
public upload; size compliance alone does not confer redistribution permission.
