"""Leakage-safe five-fold OOF prediction for both milestone models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from surgery_risk.constants import (
    CATEGORICAL_FEATURES,
    MISSING_CATEGORY,
    NUMERICAL_FEATURES,
    RANDOM_SEED,
)


@dataclass(frozen=True)
class OofResult:
    catboost_probabilities: np.ndarray
    logistic_probabilities: np.ndarray
    fold_assignments: np.ndarray
    assignment_counts: np.ndarray
    splits: tuple[tuple[np.ndarray, np.ndarray], ...]
    splitter_name: str


def create_cv_splits(
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray | None,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> tuple[tuple[tuple[np.ndarray, np.ndarray], ...], str]:
    """Create deterministic stratified splits, grouped when IDs are supplied."""
    truth = np.asarray(y, dtype=int)
    placeholder = np.zeros((len(truth), 1), dtype=np.int8)
    if groups is not None:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )
        raw_splits = splitter.split(placeholder, truth, groups=np.asarray(groups))
        splitter_name = "StratifiedGroupKFold"
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        raw_splits = splitter.split(placeholder, truth)
        splitter_name = "StratifiedKFold"
    splits = tuple((train.astype(int), valid.astype(int)) for train, valid in raw_splits)
    _validate_splits(splits, len(truth), None if groups is None else np.asarray(groups))
    return splits, splitter_name


def _validate_splits(
    splits: tuple[tuple[np.ndarray, np.ndarray], ...],
    row_count: int,
    groups: np.ndarray | None,
) -> None:
    counts = np.zeros(row_count, dtype=np.int8)
    for fold_number, (train_index, valid_index) in enumerate(splits, start=1):
        if np.intersect1d(train_index, valid_index).size:
            raise RuntimeError(f"Fold {fold_number} contains overlapping train and validation rows")
        counts[valid_index] += 1
        if groups is not None:
            overlap = set(groups[train_index]).intersection(groups[valid_index])
            if overlap:
                examples = sorted(str(value) for value in overlap)[:5]
                raise RuntimeError(
                    f"Fold {fold_number} leaks patient_id group(s): {examples}"
                )
    if not np.all(counts == 1):
        bad_rows = np.flatnonzero(counts != 1)[:10].tolist()
        raise RuntimeError(f"OOF coverage must be exactly once; invalid row(s): {bad_rows}")


def build_logistic_pipeline(seed: int = RANDOM_SEED) -> Pipeline:
    """Build fold-local preprocessing and Logistic Regression."""
    numerical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numerical, list(NUMERICAL_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "model",
                LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed),
            ),
        ]
    )


def build_catboost_model(
    seed: int = RANDOM_SEED,
    iterations: int = 180,
) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=iterations,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )

