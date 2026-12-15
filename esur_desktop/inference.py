"""Read a bound model bundle and score an already prepared CatBoost row."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import catboost
import numpy as np

from surgery_risk.prediction import sigmoid

from .contract import (
    CONTRACT_VERSION, FEATURE_ORDER, LEVELS, RAW_ORDER, REFERENCE_HASHES, SELECTED_FEATURE_SCHEMA,
    record, select_features, selected_categories,
)


BUNDLE_FILES = ("manifest.json", "model.cbm", "preprocessing.json", "threshold.json")
DEFAULT_BUNDLE = record.PRIVATE / "esur-k4-desktop-v1"


class BundleError(ValueError):
    pass


def missing_bundle_files(directory):
    return tuple(name for name in BUNDLE_FILES if not (directory / name).is_file())


@dataclass(frozen=True)
class Provenance:
    version: str
    threshold: float
    source: str
    fold: int | None = None
    seed: int | None = None
    demo: bool = False
    threshold_version: str | None = None

    @property
    def title(self):
        if self.demo:
            return "人工展示｜" + self.version
        if self.fold is not None:
            return f"外折模型展示｜{self.version}｜分折 {self.seed}，外折 {self.fold}"
        return "模型推論｜" + self.version


@dataclass(frozen=True)
class ValidatedBundleMetadata:
    """Static contract validation result for a K4 bundle without loading CatBoost weights."""

    manifest: dict
    preprocessing: dict
    rule: dict
    known_levels: dict
    provenance: Provenance
    feature_order: tuple[str, ...]
    fit_id: str
    model_sha256: str


@dataclass(frozen=True)
class LoadedModel:
    model: catboost.CatBoostClassifier
    known_levels: dict
    provenance: Provenance
    feature_order: tuple[str, ...] = FEATURE_ORDER


def _json(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise BundleError(f"{path.name} 必須是 JSON 物件。")
    return value


def validate_bundle_metadata(directory: Path) -> ValidatedBundleMetadata:
    """Statically validate K4 bundle files, SHA-256 digests, contract, preprocessing, and threshold.

    Never instantiates CatBoostClassifier or deserializes model.cbm weights.
    """
    missing = missing_bundle_files(directory)
    if missing:
        raise BundleError("缺少 K4 推論產物　" + "、".join(missing) + "。")
    try:
        manifest = _json(directory / "manifest.json")
        if (manifest.get("contract") != CONTRACT_VERSION or manifest.get("kind") not in ("delivery", "outer_fold")
                or manifest.get("catboost_version") != catboost.__version__):
            raise BundleError("模型類型、前處理契約或 CatBoost 版本不符。")
        hashes = manifest.get("sha256")
        if type(hashes) is not dict:
            raise BundleError("K4 清單的 sha256 欄位必須為 JSON 物件。")
        for name in BUNDLE_FILES[1:]:
            expected = hashes.get(name)
            if type(expected) is not str or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                raise BundleError(f"{name} 的 SHA-256 格式無效。")
            target = directory / name
            if name == "model.cbm" and target.stat().st_size <= 0:
                raise BundleError("model.cbm 權重檔案為空。")
            if expected.lower() != record.digest(target).lower():
                raise BundleError(f"{name} 的 SHA-256 與清單不符。")

        preprocessing = _json(directory / "preprocessing.json")
        rule = _json(directory / "threshold.json")
        fit_id = manifest["fit_id"]
        if (not isinstance(fit_id, str) or not re.fullmatch(r"[0-9a-f]{64}", fit_id)
                or any(receipt.get("fit_id") != fit_id or receipt.get("model_sha256") != hashes["model.cbm"]
                       for receipt in (preprocessing, rule))):
            raise BundleError("模型、前處理與門檻的擬合識別或模型 SHA-256 不一致。")
        feature_order = FEATURE_ORDER
        if manifest.get("feature_selection") == SELECTED_FEATURE_SCHEMA:
            feature_order = select_features(preprocessing["feature_order"])
            if preprocessing.get("raw_feature_order") != list(RAW_ORDER):
                raise BundleError("自訂模型套件的原始輸入欄位不符。")
        elif "feature_selection" in manifest:
            raise BundleError("不支援的特徵選擇版本。")
        if (preprocessing.get("feature_order") != list(feature_order)
                or preprocessing.get("categorical_features") != list(selected_categories(feature_order))
                or preprocessing.get("icd_reference_sha256") != REFERENCE_HASHES):
            raise BundleError("特徵、類別欄位順序或 ICD-10-CM 參照版本不符。")
        levels = preprocessing["known_icd_levels"]
        if (not isinstance(levels, dict) or set(levels) != set(LEVELS)
                or any(not isinstance(items, list) or not all(isinstance(item, str) and item for item in items)
                       or len(set(items)) != len(items) for items in levels.values())):
            raise BundleError("缺少有效的擬合期 I1 診斷類別字典。")
        version, source = manifest["model_version"], rule["source"]
        if not all(isinstance(value, str) and value.strip() for value in (version, source)):
            raise BundleError("缺少模型版本或門檻來源。")
        threshold = rule["threshold"]
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1 or rule.get("comparison") != ">=":
            raise BundleError("分類門檻或判定規則無效。")
        fold, seed = manifest.get("outer_fold"), manifest.get("split_seed")
        if manifest["kind"] == "outer_fold":
            if (type(fold) is not int or not 1 <= fold <= 5 or type(seed) is not int or seed <= 0
                    or rule.get("outer_fold") != fold or rule.get("split_seed") != seed
                    or rule.get("selection_scope") != "inner_oof"):
                raise BundleError("外折模式須使用同次分折、同一外折的內層 OOF 凍結門檻。")
            source = "該外折訓練側的內層 OOF｜" + source
        elif (fold is not None or rule.get("outer_fold") is not None
                or rule.get("selection_scope") not in ("delivery_oof", "delivery_validation")):
            raise BundleError("獨立模型須提供交付模型的凍結門檻來源。")

        known_levels = {name: frozenset(values) for name, values in levels.items()}
        provenance = Provenance(
            version,
            float(threshold),
            source,
            fold,
            seed,
            threshold_version=hashes["threshold.json"][:12],
        )
        return ValidatedBundleMetadata(
            manifest=manifest,
            preprocessing=preprocessing,
            rule=rule,
            known_levels=known_levels,
            provenance=provenance,
            feature_order=feature_order,
            fit_id=fit_id,
            model_sha256=hashes["model.cbm"],
        )
    except BundleError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise BundleError("K4 推論產物無法驗證。請檢查檔案格式及來源清單。") from error


def load_bundle(directory: Path):
    """Validate static bundle metadata and then load CatBoost model weights from disk."""
    meta = validate_bundle_metadata(directory)
    try:
        model = catboost.CatBoostClassifier()
        model.load_model(str(directory / "model.cbm"))
        validate_model(model, meta.feature_order)
        return LoadedModel(model, meta.known_levels, meta.provenance, meta.feature_order)
    except BundleError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, catboost.CatBoostError) as error:
        raise BundleError("K4 推論產物無法載入。請檢查檔案格式及來源清單。") from error


def validate_model(model, feature_order=FEATURE_ORDER):
    if (tuple(model.feature_names_) != feature_order or list(model.classes_) != [0, 1]
            or tuple(feature_order[i] for i in model.get_cat_feature_indices()) != selected_categories(feature_order)):
        raise BundleError("CatBoost 模型的特徵、類別欄索引或正負類別順序不符。")


@dataclass(frozen=True)
class Prediction:
    score: float
    raw_score: float
    positive: bool
    provenance: Provenance


def classify(score, threshold):
    if not 0 <= score <= 1 or not 0 <= threshold <= 1:
        raise ValueError("模型分數或門檻超出 0 至 1。")
    return score >= threshold


def score_matches(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-10)


def predict(loaded, panel, *, task_type: str = "CPU"):
    if len(panel) != 1 or tuple(panel) not in (FEATURE_ORDER, loaded.feature_order):
        raise ValueError("推論需要一筆符合模型特徵順序的資料。")
    resolved_task_type = str(task_type or "CPU").upper()
    if resolved_task_type not in ("CPU", "GPU"):
        raise ValueError(f"不支援的 CatBoost 推論裝置：{task_type}")
    panel = panel.loc[:, list(loaded.feature_order)]
    pool = catboost.Pool(panel, cat_features=list(selected_categories(loaded.feature_order)), thread_count=2)
    probabilities = loaded.model.predict_proba(pool, thread_count=2, task_type=resolved_task_type)
    raw = float(np.asarray(loaded.model.predict(pool, prediction_type="RawFormulaVal", thread_count=2, task_type=resolved_task_type)).item())
    score = float(probabilities[0, 1])
    if not math.isfinite(raw) or not score_matches(sigmoid(raw), score):
        raise ValueError("原始分數轉換與 CatBoost 模型分數不一致。")
    positive = classify(score, loaded.provenance.threshold)
    return Prediction(score, raw, positive, loaded.provenance), pool


def predict_batch(loaded, panel, *, task_type: str = "CPU"):
    if len(panel) < 1 or tuple(panel) not in (FEATURE_ORDER, loaded.feature_order):
        raise ValueError("推論需要至少一筆符合模型特徵順序的資料。")
    resolved_task_type = str(task_type or "CPU").upper()
    if resolved_task_type not in ("CPU", "GPU"):
        raise ValueError(f"不支援的 CatBoost 推論裝置：{task_type}")
    panel = panel.loc[:, list(loaded.feature_order)]
    pool = catboost.Pool(panel, cat_features=list(selected_categories(loaded.feature_order)), thread_count=2)
    probabilities = np.asarray(loaded.model.predict_proba(pool, thread_count=2, task_type=resolved_task_type), dtype=float)
    raw_values = np.asarray(loaded.model.predict(pool, prediction_type="RawFormulaVal", thread_count=2, task_type=resolved_task_type), dtype=float).reshape(-1)
    predictions = []
    for index in range(len(panel)):
        raw = float(raw_values[index])
        score = float(probabilities[index, 1])
        if not math.isfinite(raw) or not score_matches(sigmoid(raw), score):
            raise ValueError("原始分數轉換與 CatBoost 模型分數不一致。")
        positive = classify(score, loaded.provenance.threshold)
        predictions.append(Prediction(score, raw, positive, loaded.provenance))
    return predictions
