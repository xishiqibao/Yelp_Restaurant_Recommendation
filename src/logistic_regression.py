"""Logistic regression: official baseline, chronological refit and enhanced model.

official_frozen: 78 original inputs, C=1, no missing-value indicators or calibration;
                the original checkpoint/training window is preserved.
original_lr_refit: same recipe, refit historically on the final fitting window.
enhanced_lr: 128 engineered inputs, C=10, missing indicators and frozen sigmoid.
Recipes and numerical results are read from results/results.json, never reselected here.
"""
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VARIANTS = ('official_frozen', 'original_lr_refit', 'enhanced_lr')
DEFAULT = 'enhanced_lr'


def build(params, seed=242, indicators=True):
    """Construct the original median-fill, scaling and L2/LBFGS pipeline, unfitted.

    Use indicators=False for official/original LR; enhanced LR uses True.
    Pass the corresponding frozen recipe's params; this function never fits.
    """
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=indicators, keep_empty_features=True), StandardScaler(), LogisticRegression(**params, solver='lbfgs', max_iter=2000, tol=1e-06, random_state=seed))


def predict(frame, variant=DEFAULT):
    """Score already-built features using the unchanged fitted checkpoint."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown logistic regression variant: {variant}')
    from .models import score
    return score(frame, variant)


if __name__ == '__main__':
    from .models import model_main
    model_main(VARIANTS, DEFAULT)
