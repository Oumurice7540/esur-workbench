"""Verify native CatBoost SHAP and keep one provenance record per feature."""

from dataclasses import dataclass
import math

import numpy as np

from surgery_risk.prediction import sigmoid

from .contract import MISSING_CATEGORY, feature_origin
from .inference import classify, score_matches


@dataclass(frozen=True)
class Contribution:
    feature: str
    processed: str | float | None
    sources: tuple[tuple[str, str], ...]
    value: float


@dataclass(frozen=True)
class Factor:
    name: str
    value: float
    terms: tuple[Contribution, ...]


@dataclass(frozen=True)
class Explanation:
    reference: float
    total: float
    reconstructed: float
    factors: tuple[Factor, ...]
    narrative: str


def direction(value):
    return "推高" if value > 0 else "拉低" if value < 0 else "零貢獻"


def primary_factors(factors):
    positives = sorted((factor for factor in factors if factor.value > 0), key=lambda factor: -factor.value)[:2]
    negatives = sorted((factor for factor in factors if factor.value < 0), key=lambda factor: factor.value)[:1]
    return positives, negatives


def describe(factors):
    positives, negatives = primary_factors(factors)
    sentences = []
    if positives:
        names = "、".join(factor.name for factor in positives)
        sentences.append(f"這筆資料中，{names}是推高模型分數的主要因素。")
    if negatives:
        if positives:
            sentences.append(f"{negatives[0].name}則是拉低模型分數的主要因素。")
        else:
            sentences.append(f"這筆資料中，{negatives[0].name}是拉低模型分數的主要因素。")
    return "".join(sentences) if sentences else "這筆資料各群組的淨貢獻皆為零。"


def group_contributions(values, panel, fields):
    groups = {}
    for name, value in zip(panel.columns, values, strict=True):
        group, sources = feature_origin(name)
        processed = panel[name].iat[0]
        if processed == MISSING_CATEGORY or (isinstance(processed, float) and math.isnan(processed)):
            processed = None
        term = Contribution(name, processed, tuple((source, fields.get(source, "")) for source in sources), float(value))
        groups.setdefault(group, []).append(term)
    factors = (Factor(group, math.fsum(term.value for term in terms),
                      tuple(sorted(terms, key=lambda term: -abs(term.value)))) for group, terms in groups.items())
    return tuple(sorted(factors, key=lambda factor: -abs(factor.value)))


def explain(loaded, panel, pool, fields, prediction):
    shap = np.asarray(loaded.model.get_feature_importance(pool, type="ShapValues", thread_count=2))
    if shap.shape != (1, len(loaded.feature_order) + 1) or not np.isfinite(shap).all():
        raise ValueError("CatBoost 回傳的 SHAP 欄數或數值無效。")
    values, reference = shap[0, :-1], float(shap[0, -1])
    total = math.fsum(values)
    reconstructed = math.fsum((reference, *values))
    factors = group_contributions(values, panel.loc[:, list(loaded.feature_order)], fields)
    if not score_matches(math.fsum(factor.value for factor in factors), total):
        raise ValueError("分組前後的 SHAP 貢獻總和不一致。")
    # Prefer the original model score for class comparisons. A reconstruction
    # can differ by a rounding unit when the model score equals the threshold.
    if (not score_matches(reconstructed, prediction.raw_score)
            or not score_matches(sigmoid(reconstructed), prediction.score)
            or classify(prediction.score, prediction.provenance.threshold) != prediction.positive):
        raise ValueError("SHAP 加總無法重建本次預測的原始分數與模型分數。")
    return Explanation(reference, total, reconstructed, factors, describe(factors))
