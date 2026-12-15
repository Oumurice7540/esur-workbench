"""Shared constants for the synthetic development contract."""

from __future__ import annotations

RANDOM_SEED = 20260914
TARGET_NAME = "surgery_within_72h"
PATIENT_ID = "patient_id"
MISSING_CATEGORY = "__MISSING__"
CONTRACT_VERSION = "1.0"

NUMERICAL_FEATURES = (
    "age_years",
    "heart_rate_bpm",
    "systolic_bp_mmhg",
    "respiratory_rate_bpm",
    "temperature_c",
    "oxygen_saturation_pct",
    "triage_pain_score",
    "prior_ed_visits_12m",
)

CATEGORICAL_FEATURES = (
    "sex",
    "arrival_mode",
    "triage_level",
    "chief_complaint_group",
)

FEATURE_ORDER = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = (PATIENT_ID,) + FEATURE_ORDER + (TARGET_NAME,)

# These names represent information that is only known after the prediction
# time. The list is a software guardrail, not a complete clinical ontology.
FORBIDDEN_LEAKAGE_COLUMNS = frozenset(
    {
        "surgery_time",
        "operation_time",
        "surgery_code",
        "operation_code",
        "anesthesia_order",
        "anaesthesia_order",
        "surgery_schedule",
        "operating_room_schedule",
        "operating_room_record",
        "or_record",
    }
)

