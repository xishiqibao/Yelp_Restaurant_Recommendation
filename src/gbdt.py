"""Conventional histogram GBDT classifier on the 128 engineered features.

The frozen recipe uses 200 rounds, 15 leaves, learning rate .05, minimum leaf 50
and L2=10, with native missing handling and no automatic early stopping. The
existing sigmoid calibrator is applied by shared checkpoint inference.
"""
from sklearn.ensemble import HistGradientBoostingClassifier

VARIANTS = ('gbdt',)
DEFAULT = 'gbdt'


def build(params, seed=242):
    """Construct the finalized GBDT recipe, unfitted; never searches or trains."""
    return HistGradientBoostingClassifier(**params, early_stopping=False, random_state=seed)


def predict(frame, variant=DEFAULT):
    """Score already-built features using the unchanged fitted checkpoint."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown GBDT variant: {variant}')
    from .models import score
    return score(frame, variant)


if __name__ == '__main__':
    from .models import model_main
    model_main(VARIANTS, DEFAULT)
