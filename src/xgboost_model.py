"""XGBoost classifiers: full engineered comparison and selected history-only model.

xgboost: 128 engineered inputs, including snapshot-derived attributes.
history_xgboost: 54 history-only inputs; the final selected classifier, reducing
                reliance on temporally inconsistent restaurant metadata.
Both retain the same frozen depth-3/500-round recipe and their own fitted sigmoid
calibrators. Native missing handling and the original CUDA configuration remain.
"""
import xgboost as xgb

VARIANTS = ('xgboost', 'history_xgboost')
DEFAULT = 'history_xgboost'


def build(params, seed=242):
    """Construct the finalized XGBoost recipe, unfitted; never searches or trains."""
    return xgb.XGBClassifier(**params, objective='binary:logistic', tree_method='hist', device='cuda', n_jobs=8, random_state=seed, eval_metric='logloss')


def predict(frame, variant=DEFAULT):
    """Score already-built features using the unchanged fitted checkpoint."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown XGBoost variant: {variant}')
    from .models import score
    return score(frame, variant)


if __name__ == '__main__':
    from .models import model_main
    model_main(VARIANTS, DEFAULT)
