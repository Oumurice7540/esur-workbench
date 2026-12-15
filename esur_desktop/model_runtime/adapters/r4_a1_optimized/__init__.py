"""R4-A1-Optimized modular adapter package."""

from .adapter import R4_ENGINE_NAME, R4A1OptimizedAdapter
from .features import (
    K2_CATEGORICAL,
    K2_CATEGORICAL_INDICES,
    K2_ORDER,
    K4_CATEGORICAL,
    K4_ORDER,
    LAB_FIELDS,
    R4_INPUT_SCHEMA,
    RAW_ORDER,
    RESCUE_BLOCKS,
    k2_feature_order_sha256,
    load_safe_k2_context,
    prepare_r4_panels,
    save_safe_k2_context,
)
from .routing import R4RowDecision, R4Thresholds, evaluate_r4_decisions, optimize_r4_rescue_threshold
from .validation import ValidatedR4Bundle, validate_r4_bundle_static, validate_r4_context

__all__ = [
    "R4_ENGINE_NAME",
    "R4A1OptimizedAdapter",
    "RAW_ORDER",
    "LAB_FIELDS",
    "K2_ORDER",
    "K2_CATEGORICAL",
    "K2_CATEGORICAL_INDICES",
    "K4_ORDER",
    "K4_CATEGORICAL",
    "RESCUE_BLOCKS",
    "R4_INPUT_SCHEMA",
    "R4Thresholds",
    "R4RowDecision",
    "ValidatedR4Bundle",
    "k2_feature_order_sha256",
    "prepare_r4_panels",
    "save_safe_k2_context",
    "load_safe_k2_context",
    "evaluate_r4_decisions",
    "optimize_r4_rescue_threshold",
    "validate_r4_bundle_static",
    "validate_r4_context",
]
