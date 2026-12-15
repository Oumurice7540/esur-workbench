"""Validation and model-input normalization for training tables."""

from __future__ import annotations

import pandas as pd

from surgery_risk.constants import (
    CATEGORICAL_FEATURES,
    FEATURE_ORDER,
    MISSING_CATEGORY,
    NUMERICAL_FEATURES,
)


class DataValidationError(ValueError):
    """Raised when a training table violates the declared data contract."""


def prepare_catboost_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply only contract-safe, non-fitted CatBoost input normalization."""
    features = frame.loc[:, FEATURE_ORDER].copy()
    for column in NUMERICAL_FEATURES:
        features[column] = features[column].astype(float)
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].fillna(MISSING_CATEGORY).astype(str)
    return features

