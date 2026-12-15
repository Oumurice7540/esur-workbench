"""One offline prediction service shared by the Python CLI and desktop UI."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from surgery_risk.artifact_bundle import ArtifactBundle, ArtifactError, load_artifacts
from surgery_risk.input_numbers import checked_number

@dataclass(frozen=True)
class PredictionResult:
    raw_score: float | None
    probability: float
    threshold: float
    predicted_label: int

    def to_dict(self) -> dict[str, float | int]:
        # Preserve the original single-patient CLI output field names.
        return {"rawScore": self.raw_score, "probability": self.probability,
                "threshold": self.threshold, "predictedLabel": self.predicted_label}


def sigmoid(raw: float) -> float:
    if raw >= 0:
        return 1.0 / (1.0 + math.exp(-raw))
    exponent = math.exp(raw)
    return exponent / (1.0 + exponent)


def prepare_prediction_input(values: Mapping[str, Any], bundle: ArtifactBundle) -> pd.DataFrame:
    if not isinstance(values, Mapping):
        raise ValueError("Prediction input must be an object")
    allowed = set(bundle.feature_order) | set(bundle.identifier_columns) | {"reference_id"}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown prediction input field(s): {sorted(unknown)}")
    row = {}
    for feature in bundle.features:
        name = feature.name
        if name not in values:
            raise ValueError(f"Missing required prediction feature: '{name}'")
        value = values[name]
        if feature.kind == "number":
            if value is None:
                row[name] = np.nan
            else:
                row[name] = float(np.float32(checked_number(value,name)))
        elif value is None:
            row[name] = feature.missing_value
        elif not isinstance(value, str):
            raise ValueError(f"Categorical feature '{name}' must be a string or null")
        else:
            row[name] = value
    return pd.DataFrame([row], columns=bundle.feature_order)


class OfflinePredictor:
    def __init__(self, bundle: ArtifactBundle):
        self.bundle = bundle
        self._lock = threading.Lock()
        self._model: CatBoostClassifier | None = None
        if bundle.metadata["catboost_version"].split(".")[0] != catboost.__version__.split(".")[0]:
            raise ArtifactError("CatBoost major version differs from the model contract")
        model = CatBoostClassifier()
        model.load_model(str(bundle.directory / "model.cbm"), format="cbm")
        if list(model.feature_names_) != list(bundle.feature_order):
            raise ArtifactError("model.cbm feature names/order differ from feature_order")
        expected_cat = [feature.position for feature in bundle.features if feature.kind == "string"]
        if model.get_cat_feature_indices() != expected_cat:
            raise ArtifactError("model.cbm categorical feature positions differ from schema")
        if list(model.classes_) != [0, 1] or model.get_all_params().get("loss_function") != "Logloss":
            raise ArtifactError("Only binary Logloss models with classes [0, 1] are supported")
        self._model = model

    @classmethod
    def load(cls, directory: str | Path) -> OfflinePredictor:
        from surgery_risk.artifact_bundle import read_json_object
        metadata_path = Path(directory) / "model_metadata.json"
        if metadata_path.is_file() and read_json_object(metadata_path).get("contract_version") in ("2.0", "2.1"):
            from surgery_risk.ensemble_artifacts import EnsemblePredictor
            return EnsemblePredictor.load(directory)
        return cls(load_artifacts(directory))

    def predict(self, values: Mapping[str, Any]) -> PredictionResult:
        model_input = prepare_prediction_input(values, self.bundle)
        with self._lock:
            if self._model is None:
                raise RuntimeError("Predictor is closed")
            raw = np.asarray(self._model.predict(
                model_input, prediction_type="RawFormulaVal", thread_count=1
            )).reshape(-1)
        if raw.size != 1 or not np.isfinite(raw[0]):
            raise ArtifactError("Expected one finite raw prediction score")
        raw_score = float(raw[0])
        probability = sigmoid(raw_score)
        threshold = self.bundle.threshold
        return PredictionResult(raw_score, probability, threshold, int(probability >= threshold))

    def close(self) -> None:
        with self._lock:
            # CatBoost's Python object owns and releases the native model.
            self._model = None

    def __enter__(self) -> OfflinePredictor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
