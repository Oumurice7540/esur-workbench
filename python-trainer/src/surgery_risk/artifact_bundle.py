"""Read and validate the version 1.0 offline model contract."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from surgery_risk.constants import CONTRACT_VERSION, TARGET_NAME

ARTIFACT_FILES = (
    "model.cbm", "model_metadata.json", "feature_schema.json",
    "metrics.json", "reference_predictions.csv",
)


class ArtifactError(ValueError):
    """A model bundle is missing, inconsistent, or unsupported."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON field: '{name}'")
        result[name] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def read_json_object(path: str | Path) -> dict[str, Any]:
    """Reject duplicate keys and nonstandard NaN/Infinity JSON values."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig") as handle:
            value = json.load(handle, object_pairs_hook=_unique_object,
                              parse_constant=_invalid_constant)
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        return value
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read '{path.name}': {error}") from error


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactError(message)


def _fields(obj: Any, required: set[str], context: str) -> None:
    _require(isinstance(obj, dict), f"{context} must be a JSON object")
    missing = sorted(name for name in required if name not in obj or obj[name] is None)
    _require(not missing, f"{context}: missing or null required field(s): {missing}")


def _unit_number(value: Any, name: str) -> None:
    _require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
             f"{name} must be a finite JSON number in [0, 1]")


def _names(value: Any, name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    _require(isinstance(value, list) and (allow_empty or len(value) > 0),
             f"{name} must be a list of feature names")
    _require(all(isinstance(item, str) and item.strip() for item in value),
             f"{name} contains a blank or invalid name")
    _require(len(set(value)) == len(value), f"{name} contains duplicate names")
    return tuple(value)


@dataclass(frozen=True)
class Feature:
    name: str
    position: int
    kind: str
    missing_value: str | None = None


@dataclass(frozen=True)
class ArtifactBundle:
    directory: Path
    metadata: dict[str, Any]
    schema: dict[str, Any]
    features: tuple[Feature, ...]
    feature_order: tuple[str, ...]
    numerical_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    identifier_columns: tuple[str, ...]

    @property
    def threshold(self) -> float:
        return float(self.metadata["best_threshold"])


def load_artifacts(directory: str | Path) -> ArtifactBundle:
    directory = Path(directory).resolve()
    for filename in ARTIFACT_FILES:
        _require((directory / filename).is_file(), f"Required artifact is missing: {directory / filename}")
    try:
        metadata = read_json_object(directory / "model_metadata.json")
        schema = read_json_object(directory / "feature_schema.json")
        metrics = read_json_object(directory / "metrics.json")
    except ValueError as error:
        raise ArtifactError(str(error)) from error

    _fields(metadata, {
        "contract_version", "model_version", "target_name", "positive_class",
        "best_threshold", "validation_f1", "random_seed", "numerical_features",
        "categorical_features", "feature_order", "prediction_value_type",
        "probability_transform", "catboost_version", "model_sha256", "created_at",
    }, "model_metadata.json")
    _fields(schema, {"contract_version", "target", "identifier_columns", "feature_order", "features"},
            "feature_schema.json")
    _require(metadata["contract_version"] == schema["contract_version"] == CONTRACT_VERSION,
             "Unsupported contract_version; expected 1.0 in both JSON files")
    _require(metadata["target_name"] == TARGET_NAME, f"Unsupported target_name: {metadata['target_name']}")
    _require(type(metadata["positive_class"]) is int and metadata["positive_class"] == 1,
             "positive_class must be integer 1")
    _require(metadata["prediction_value_type"] == "RawFormulaVal",
             "prediction_value_type must be RawFormulaVal")
    _require(metadata["probability_transform"] == "sigmoid", "probability_transform must be sigmoid")
    _unit_number(metadata["best_threshold"], "best_threshold")
    _unit_number(metadata["validation_f1"], "validation_f1")
    _require(type(metadata["random_seed"]) is int, "random_seed must be an integer")
    for key in ("model_version", "catboost_version", "model_sha256", "created_at"):
        _require(isinstance(metadata[key], str) and bool(metadata[key].strip()), f"{key} must be nonempty")
    try:
        created = datetime.fromisoformat(metadata["created_at"].replace("Z", "+00:00"))
        _require(created.utcoffset() == timedelta(0), "created_at must be a UTC timestamp")
    except ValueError as error:
        raise ArtifactError(f"Invalid created_at: {metadata['created_at']}") from error

    numeric = _names(metadata["numerical_features"], "numerical_features")
    categorical = _names(metadata["categorical_features"], "categorical_features")
    order = _names(metadata["feature_order"], "feature_order")
    schema_order = _names(schema["feature_order"], "schema.feature_order")
    identifiers = _names(schema["identifier_columns"], "identifier_columns", allow_empty=True)
    _require(not set(numeric) & set(categorical), "Numerical and categorical features overlap")
    _require(order == schema_order == numeric + categorical,
             "feature_order must match schema and numerical_features + categorical_features")
    _require(not set(order) & (set(identifiers) | {TARGET_NAME, "reference_id"}),
             "Identifiers and target must not be model features")
    _require(TARGET_NAME not in identifiers, "Target must not be an identifier")
    target = schema["target"]
    _fields(target, {"name", "type", "allowed_values"}, "schema.target")
    _require(target["name"] == TARGET_NAME and target["type"] == "integer"
             and target["allowed_values"] == [0, 1]
             and all(type(v) is int for v in target["allowed_values"]),
             "schema.target must define surgery_within_72h with integer allowed_values [0, 1]")

    definitions = schema["features"]
    _require(isinstance(definitions, list) and len(definitions) == len(order),
             "Schema features count differs from feature_order")
    features = []
    for position, definition in enumerate(definitions):
        _fields(definition, {"name", "position", "type", "required", "missing"}, f"features[{position}]")
        name = order[position]
        _require(definition["name"] == name and type(definition["position"]) is int
                 and definition["position"] == position,
                 f"Feature '{name}' has incorrect name/order/position")
        _require(definition["required"] is True, f"Feature '{name}' must be required")
        missing = definition["missing"]
        _fields(missing, {"strategy"}, f"Feature '{name}'.missing")
        if name in numeric:
            _require(definition["type"] == "number" and missing["strategy"] == "nan",
                     f"Numerical feature '{name}' must use type number and missing strategy nan")
            features.append(Feature(name, position, "number"))
        else:
            _require(definition["type"] == "string" and missing["strategy"] == "constant"
                     and missing.get("value") == "__MISSING__",
                     f"Categorical feature '{name}' must use type string and constant __MISSING__")
            features.append(Feature(name, position, "string", missing["value"]))

    _fields(metrics, {"contract_version", "model_version", "best_threshold", "oof"}, "metrics.json")
    _require(metrics["contract_version"] == metadata["contract_version"]
             and metrics["model_version"] == metadata["model_version"],
             "metrics.json model_version/contract_version differs from metadata")
    _unit_number(metrics["best_threshold"], "metrics.best_threshold")
    _fields(metrics["oof"], {"f1"}, "metrics.oof")
    _unit_number(metrics["oof"]["f1"], "metrics.oof.f1")
    _require(metrics["best_threshold"] == metadata["best_threshold"]
             and metrics["oof"]["f1"] == metadata["validation_f1"],
             "metrics.json threshold/F1 differs from metadata")

    digest = hashlib.sha256()
    with (directory / "model.cbm").open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    _require(digest.hexdigest() == metadata["model_sha256"].lower(), "model.cbm SHA-256 mismatch")
    return ArtifactBundle(directory, metadata, schema, tuple(features), order, numeric, categorical, identifiers)

