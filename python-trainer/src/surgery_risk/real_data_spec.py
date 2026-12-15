"""Explicit adaptation policy, separate from the existing synthetic model contract."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal

from surgery_risk.intake_schema import INTAKE_FIELDS, CONFIRMED_REPEAT_VITAL_FIELDS, REPEAT_VITAL_CONFIRMATION

POLICY_VERSION = "real-data-preparation-1.2"
MISSING_MARKERS = frozenset({"na", "n/a", "null", "none", "nan", "."})
MISSING_CATEGORY = "__MISSING__"
PATIENT_COLUMN = "hisnummark"
ENCOUNTER_COLUMN = "hcaseno"
TARGET_COLUMN = "OPwithin72hr"
FEATURE_ROLES = frozenset({
    "baseline_candidate", "first_vital_candidate", "first_lab_available_candidate",
})
NUMERICAL_FEATURES = tuple(
    name for name, field in INTAKE_FIELDS.items() if field.role in FEATURE_ROLES and field.numeric
)
CATEGORICAL_FEATURES = tuple(
    name for name, field in INTAKE_FIELDS.items() if field.role in FEATURE_ROLES and not field.numeric
)
FEATURE_ORDER = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = (PATIENT_COLUMN, ENCOUNTER_COLUMN, TARGET_COLUMN) + FEATURE_ORDER


@dataclass(frozen=True)
class FeatureProfile:
    key: str
    version: str
    numerical_features: tuple[str, ...]
    categorical_features: tuple[str, ...]

    @property
    def feature_order(self):
        return self.numerical_features + self.categorical_features

    @property
    def required_columns(self):
        return (PATIENT_COLUMN, ENCOUNTER_COLUMN, TARGET_COLUMN) + self.feature_order


BASE_PROFILE = FeatureProfile("baseline76", POLICY_VERSION, NUMERICAL_FEATURES, CATEGORICAL_FEATURES)
VITALS_PROFILE = FeatureProfile("vitals130", "real-data-preparation-1.3",
    tuple(name for name in INTAKE_FIELDS if name in NUMERICAL_FEATURES or name in CONFIRMED_REPEAT_VITAL_FIELDS),
    CATEGORICAL_FEATURES)
PROFILES = {p.key: p for p in (BASE_PROFILE, VITALS_PROFILE)}
VITAL_PREFIXES = ("hbp", "lbp", "pulse", "temper", "breathe", "spo2")
SUMMARY_STATS = ("count", "first", "last", "delta", "range")
SUMMARY_FEATURES = tuple(f"summary_{p}_{s}" for p in VITAL_PREFIXES for s in SUMMARY_STATS)
SUMMARY_PROFILE = FeatureProfile("vitals_summary160", "vitals-summary-1.0",
    VITALS_PROFILE.numerical_features + SUMMARY_FEATURES, VITALS_PROFILE.categorical_features)
# Model-only profile: never add derived names to the CSV preparation choices.
MODEL_PROFILES = {**PROFILES, SUMMARY_PROFILE.key: SUMMARY_PROFILE}


def get_profile(value=None):
    if value is None:
        return BASE_PROFILE
    if isinstance(value, FeatureProfile):
        if MODEL_PROFILES.get(value.key) != value:
            raise ValueError("UNSUPPORTED_FEATURE_PROFILE")
        return value
    if value in MODEL_PROFILES:
        return MODEL_PROFILES[value]
    for profile in MODEL_PROFILES.values():
        if value == profile.version:
            return profile
    raise ValueError("UNSUPPORTED_FEATURE_PROFILE")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_BOUND = re.compile(r"(?:<=|>=|<|>|≤|≥)\s*([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)")
FLOAT32_MAX = 3.4028234663852886e38
FLOAT32_MIN_SUBNORMAL = 1.401298464324817e-45


@dataclass(frozen=True)
class ParsedNumber:
    value: float | None
    status: str

    @property
    def accepted(self):
        return self.status in ("number", "blank", "missing_marker")


def is_missing(value: str) -> bool:
    return not value.strip() or value.strip().casefold() in MISSING_MARKERS


def parse_numeric(value: str) -> ParsedNumber:
    text = value.strip()
    if not text:
        return ParsedNumber(None, "blank")
    if text.casefold() in MISSING_MARKERS:
        return ParsedNumber(None, "missing_marker")
    if _BOUND.fullmatch(text):
        return ParsedNumber(None, "censored_bound")
    if not _NUMBER.fullmatch(text):
        return ParsedNumber(None, "unsupported_text")
    numeric = float(text)
    if (numeric == 0 and Decimal(text) != 0) or 0 < abs(numeric) < FLOAT32_MIN_SUBNORMAL:
        return ParsedNumber(None, "numeric_underflow")
    if not math.isfinite(numeric) or abs(numeric) > FLOAT32_MAX:
        return ParsedNumber(None, "nonfinite_or_float32_overflow")
    return ParsedNumber(numeric, "number")


def parse_binary_label(value: str) -> int | None:
    text = value.strip()
    if not _NUMBER.fullmatch(text):
        return None
    label = Decimal(text)
    return int(label) if label in (0, 1) else None


def preparation_schema(profile=BASE_PROFILE):
    profile = get_profile(profile)
    if profile.key not in PROFILES:
        raise ValueError("MODEL_ONLY_PROFILE_NOT_A_PREPARATION_SCHEMA")
    numeric, categorical, order = profile.numerical_features, profile.categorical_features, profile.feature_order
    schema = {
        "preparation_version": profile.version,
        "model_contract": False,
        "identifier_columns": [PATIENT_COLUMN, ENCOUNTER_COLUMN],
        "group_column": PATIENT_COLUMN,
        "target": {"name": TARGET_COLUMN, "allowed_values": [0, 1],
                   "hours_from_arrival": 72, "upper_boundary_inclusive": True},
        "feature_order": list(order),
        "numerical_features": list(numeric),
        "categorical_features": list(categorical),
        "missing_markers_case_insensitive": sorted(MISSING_MARKERS),
        "categorical_value_policy": {
            name: {"mode": "preserve_source_code", "trim_outer_whitespace": True,
                   "case": "preserve", "clinical_score_mapping": None}
            for name in ("etgcse", "etgcsv", "etgcsm")
        },
        "features": [
            {"name": name, "type": "number" if name in numeric else "string",
             "position": i, "source_role": INTAKE_FIELDS[name].role,
             "missing": {"strategy": "nan"} if name in numeric else
                        {"strategy": "constant", "value": MISSING_CATEGORY}}
            for i, name in enumerate(order)
        ],
        "notes": [
            "Candidate features only; cohort prediction-time eligibility is unresolved.",
            "No fitted imputation, scaling, clipping, unit conversion, or feature selection.",
            "Laboratory English column codes are authoritative; units are not inferred.",
        ],
    }
    if profile == VITALS_PROFILE:
        schema["feature_profile"] = profile.key
        schema["repeat_vital_confirmation"] = {
            "source": REPEAT_VITAL_CONFIRMATION, "fields": list(CONFIRMED_REPEAT_VITAL_FIELDS),
            "clinical_score_mapping": None, "diagnoses_procedures_and_teams_not_confirmed": True}
    return schema
