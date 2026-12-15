"""Comprehensive tests for ESUR Workbench Unified Model Interface (esur_desktop.model_runtime)."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend import Workbench
from esur_desktop import autonomous_training, contract, demo, explanation, inference, k4_data
from esur_desktop.model_runtime import (
    INTERFACE_VERSION,
    UNIFIED_MANIFEST_NAME,
    BatchPredictionOutcome,
    EngineRegistry,
    EnvironmentReport,
    FieldSchema,
    InputSchema,
    ModelAdapter,
    ModelCapabilities,
    ModelMetadata,
    ModelRuntimeError,
    ModelSource,
    ModelStatus,
    PredictionCancelledError,
    PredictionExplanation,
    RuntimeRequirement,
    StageDecision,
    UnifiedPrediction,
    ValidationReport,
    check_runtime_environment,
    sha256_file,
    validate_against_schema,
    validate_unified_manifest,
)


def _make_workbench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str = "workspace") -> Workbench:
    private_dir = tmp_path / name
    monkeypatch.setenv("ESUR_ELECTRON_TEST", "1")
    monkeypatch.setenv("ESUR_ELECTRON_PRIVATE", str(private_dir))
    return Workbench()


def _train_manual_model(wb: Workbench, tmp_path: Path, model_name: str = "手動測試模型") -> str:
    train_csv = tmp_path / "train.csv"
    rows = [
        f"{(i // 2) % 2},P{i // 2},{100 + ((i // 2) % 2) * 40 + (i % 5)},{'A' if i % 3 else 'B'}"
        for i in range(120)
    ]
    train_csv.write_text("outcome,patient_id,reading,category\n" + "\n".join(rows) + "\n", encoding="utf-8")
    wb.manual_inspect({"path": str(train_csv), "encoding": "utf-8-sig", "headerRow": 1})
    wb.manual_clean_apply({
        "mode": "prepared",
        "mapping": {"label": "outcome", "group": "patient_id", "encounter": "", "positive": "1", "negative": "0"},
    })
    wb.manual_split({"holdoutRatio": 0.2, "seed": 20260914})
    wb.manual_train({
        "features": ["reading", "category"],
        "featureTypes": {"reading": "numeric", "category": "categorical"},
        "missingStrategy": "native",
        "hyperparams": {
            "iterations": 30,
            "depth": 4,
            "learningRate": 0.1,
            "classWeight": 1,
            "optimizeThreshold": True,
            "fixedThreshold": 0.5,
        },
    })
    saved = wb.manual_save({"name": model_name, "activate": True})
    return saved["saved"]["id"]


def _build_synthetic_k4_bundle(target_dir: Path) -> Path:
    """Create a valid synthetic K4 bundle compatible with inference.load_bundle() using demo model."""
    import catboost

    loaded = demo.load_demo()
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / "model.cbm"
    loaded.model.save_model(str(model_path))
    model_sha = contract.record.digest(model_path)
    fit_id = "a" * 64

    preprocessing = {
        "fit_id": fit_id,
        "model_sha256": model_sha,
        "feature_order": list(loaded.feature_order),
        "categorical_features": list(contract.selected_categories(loaded.feature_order)),
        "icd_reference_sha256": dict(contract.REFERENCE_HASHES),
        "known_icd_levels": {k: sorted(v) for k, v in loaded.known_levels.items()},
    }
    prep_path = target_dir / "preprocessing.json"
    prep_path.write_text(json.dumps(preprocessing, ensure_ascii=False, indent=2), encoding="utf-8")

    threshold = {
        "fit_id": fit_id,
        "model_sha256": model_sha,
        "threshold": float(loaded.provenance.threshold),
        "comparison": ">=",
        "source": "人工合成 K4 驗收門檻",
        "selection_scope": "delivery_oof",
    }
    thr_path = target_dir / "threshold.json"
    thr_path.write_text(json.dumps(threshold, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "contract": contract.CONTRACT_VERSION,
        "kind": "delivery",
        "catboost_version": catboost.__version__,
        "fit_id": fit_id,
        "model_version": "synthetic-k4-test-v1",
        "is_synthetic": True,
        "created_at": "2026-12-11T00:00:00+08:00",
        "sha256": {
            "model.cbm": model_sha,
            "preprocessing.json": contract.record.digest(prep_path),
            "threshold.json": contract.record.digest(thr_path),
        },
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target_dir


class _SyntheticCompositeAdapter(ModelAdapter):
    """Test-only composite adapter verifying multi-stage, LAB+/LAB- routing, multi-threshold, and rescue logic."""

    engine_name = "synthetic_composite_test_engine"

    def __init__(
        self,
        *,
        model_id: str,
        bundle_root: Path,
        source: ModelSource,
        bundle_format="unified_v1",
        manifest: dict[str, Any] | None = None,
        is_default: bool = False,
        extra_meta: dict[str, Any] | None = None,
        deletable: bool = True,
    ) -> None:
        super().__init__()
        self._model_id = model_id
        self._bundle_root = Path(bundle_root)
        self._source = source
        self._manifest = manifest or json.loads((self._bundle_root / UNIFIED_MANIFEST_NAME).read_text(encoding="utf-8"))
        self._is_default = is_default
        self._deletable = deletable
        self._loaded_cfg: dict[str, Any] | None = None

    def get_model_info(self) -> ModelMetadata:
        thresholds = json.loads((self._bundle_root / self._manifest["thresholds"]).read_text(encoding="utf-8"))
        schema = self.get_input_schema()
        return ModelMetadata(
            model_id=self._model_id,
            name=str(self._manifest["name"]),
            version=str(self._manifest["version"]),
            source=self._source,
            model_type="composite",
            engine=self.engine_name,
            bundle_format="unified_v1",
            target_name="OPwithin72hr",
            feature_count=len(schema.fields),
            threshold=float(thresholds["lab_plus_l2"]),
            thresholds={k: float(v) for k, v in thresholds.items()},
            protocol="人工複合分流測試適配器",
            is_default=self._is_default,
            deletable=self._deletable,
            capabilities=self.get_capabilities(),
            runtime=RuntimeRequirement.from_dict(self._manifest.get("runtime")),
            bundle_path=str(self._bundle_root),
        )

    def get_input_schema(self) -> InputSchema:
        raw = json.loads((self._bundle_root / self._manifest["input_schema"]).read_text(encoding="utf-8"))
        return InputSchema.from_dict(raw)

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities.from_dict(self._manifest.get("capabilities"))

    def check_environment(self) -> EnvironmentReport:
        return check_runtime_environment(RuntimeRequirement.from_dict(self._manifest.get("runtime")))

    def validate_bundle(self) -> ValidationReport:
        report, _ = validate_unified_manifest(self._bundle_root)
        return report

    def load_model(self) -> None:
        self._loaded_cfg = {
            "thresholds": json.loads((self._bundle_root / self._manifest["thresholds"]).read_text(encoding="utf-8")),
            "weights": json.loads((self._bundle_root / self._manifest["weights"][0]).read_text(encoding="utf-8")),
        }

    def unload_model(self) -> None:
        self._loaded_cfg = None
        self._set_status(ModelStatus.UNLOADED)

    def validate_input(self, data: dict[str, Any] | pd.DataFrame, *, strict: bool = False):
        return validate_against_schema(self.get_input_schema(), data, strict_options=strict)

    def _score_row(self, row: dict[str, Any], row_id: int | str, manual: bool = False) -> UnifiedPrediction:
        assert self._loaded_cfg is not None
        thr = self._loaded_cfg["thresholds"]
        wbc_raw = str(row.get("lab_wbc", "")).strip()
        age = float(str(row.get("age_years", "40")).strip() or "40")
        dx = str(row.get("dx_block", "")).strip().upper()

        has_lab = bool(wbc_raw)
        if not has_lab:
            score = min(0.99, max(0.01, age / 120.0))
            t = float(thr["lab_minus"])
            pred = 1 if score >= t else 0
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=str(self._manifest["name"]),
                model_version=str(self._manifest["version"]),
                prediction=pred,
                score=score,
                score_type="probability",
                threshold=t,
                route="LAB_MINUS",
                stages=(StageDecision(name="LAB- Base", score=score, threshold=t, prediction=pred, route="LAB_MINUS"),),
                explanation=PredictionExplanation(kind="decision", method="route", branch="LAB_MINUS", engines=("synthetic_base",)),
                manual=manual,
            )

        wbc = float(wbc_raw)
        l2_score = min(0.99, max(0.01, 0.25 + (wbc - 5.0) * 0.02))
        t_l2 = float(thr["lab_plus_l2"])
        l2_pred = 1 if l2_score >= t_l2 else 0
        stages = [StageDecision(name="L2 Blend", score=l2_score, threshold=t_l2, prediction=l2_pred, route="LAB_PLUS")]

        if l2_pred == 1:
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=str(self._manifest["name"]),
                model_version=str(self._manifest["version"]),
                prediction=1,
                score=l2_score,
                score_type="probability",
                threshold=t_l2,
                route="LAB_PLUS_L2",
                stages=tuple(stages),
                explanation=PredictionExplanation(kind="decision", method="route", branch="LAB_PLUS_L2", engines=("synthetic_l2",)),
                manual=manual,
            )

        # Stage 2 rescue for negative L2 when diagnosis is high-risk surgical block (e.g. K35)
        t_rescue = float(thr["rescue"])
        rescue_score = 0.72 if dx == "K35" else 0.18
        rescue_pred = 1 if rescue_score >= t_rescue else 0
        stages.append(StageDecision(
            name="Stage-2 Rescue",
            score=rescue_score,
            threshold=t_rescue,
            prediction=rescue_pred,
            route="LAB_PLUS_RESCUE",
            note="主診斷救援檢查",
        ))
        # Intentionally return L2 score (< t_l2) while final prediction is rescued to 1 when dx == K35,
        # OR return rescue_score with t_rescue — demonstrating adapter-owned classification!
        return UnifiedPrediction(
            row_id=row_id,
            model_id=self._model_id,
            model_name=str(self._manifest["name"]),
            model_version=str(self._manifest["version"]),
            prediction=rescue_pred,
            score=rescue_score if rescue_pred == 1 else l2_score,
            score_type="rescue_score" if rescue_pred == 1 else "probability",
            threshold=t_rescue if rescue_pred == 1 else t_l2,
            route="LAB_PLUS_RESCUE" if rescue_pred == 1 else "LAB_PLUS_L2",
            stages=tuple(stages),
            explanation=PredictionExplanation(
                kind="decision",
                method="route",
                branch="LAB_PLUS_RESCUE" if rescue_pred == 1 else "LAB_PLUS_L2",
                engines=("synthetic_l2", "synthetic_rescue"),
            ),
            manual=manual,
        )

    def predict(self, record: dict[str, Any], *, row_id: int | str = 0, include_explanation: bool = True, context=None):
        self.ensure_loaded()
        checked = self.validate_input(record)
        if not checked.ok:
            raise ModelRuntimeError(checked.errors[0].message)
        return self._score_row(record, row_id, manual=bool((context or {}).get("manual")))

    def predict_batch(self, frame: pd.DataFrame, *, start_row_id: int = 1, on_progress=None, cancel_event=None, context=None):
        self.ensure_loaded()
        checked = self.validate_input(frame)
        if checked.missing_columns:
            raise ModelRuntimeError("預測資料缺少模型欄位：" + "、".join(checked.missing_columns))
        preds = []
        total = len(frame)
        for idx in range(total):
            if cancel_event is not None and cancel_event.is_set():
                raise PredictionCancelledError("已取消多筆預測。")
            row = frame.iloc[idx].to_dict()
            preds.append(self._score_row(row, start_row_id + idx))
            if on_progress is not None:
                on_progress(idx + 1, total)
        info = self.get_model_info()
        return BatchPredictionOutcome(
            model_id=info.model_id,
            model_name=info.name,
            model_version=info.version,
            predictions=tuple(preds),
            threshold=None,
            supports_shap=False,
            supports_probability=True,
            multiple_thresholds=True,
            preview_columns=("age_years", "lab_wbc", "dx_block"),
        )


def _create_synthetic_composite_bundle(
    target_dir: Path,
    *,
    name: str = "Synthetic Composite Demo",
    version: str = "1.0.0",
    interface_version: str = INTERFACE_VERSION,
    gpu_required: bool = False,
    runtime_id: str = "default",
    corrupt_hash: bool = False,
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    input_schema = {
        "fields": [
            {"name": "age_years", "display_name": "年齡", "type": "numeric", "unit": "歲", "required": True, "allow_missing": False, "min_value": 0, "max_value": 120},
            {"name": "lab_wbc", "display_name": "白血球", "type": "numeric", "unit": "10^3/uL", "required": True, "allow_missing": True},
            {"name": "dx_block", "display_name": "主診斷碼", "type": "categorical", "options": ["K35", "J06", "S00"], "required": True, "allow_missing": True},
        ]
    }
    thresholds = {"lab_plus_l2": 0.50, "lab_minus": 0.45, "rescue": 0.60}
    weights = {"type": "synthetic_rules", "version": 1}
    metrics = {"f1": 0.61, "ap": 0.66, "precision": 0.60, "recall": 0.62, "protocol": "人工複合測試指標"}

    (target_dir / "input_schema.json").write_text(json.dumps(input_schema, ensure_ascii=False, indent=2), encoding="utf-8")
    (target_dir / "thresholds.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    (target_dir / "weights.json").write_text(json.dumps(weights, ensure_ascii=False, indent=2), encoding="utf-8")
    (target_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    hashes = {
        "input_schema.json": sha256_file(target_dir / "input_schema.json"),
        "thresholds.json": sha256_file(target_dir / "thresholds.json"),
        "weights.json": "0" * 64 if corrupt_hash else sha256_file(target_dir / "weights.json"),
        "metrics.json": sha256_file(target_dir / "metrics.json"),
    }
    manifest = {
        "interface_version": interface_version,
        "model_id": "synthetic-composite-test",
        "name": name,
        "version": version,
        "source": "imported",
        "model_type": "composite",
        "engine": _SyntheticCompositeAdapter.engine_name,
        "task": "binary_classification",
        "target": {"name": "OPwithin72hr", "description": "人工複合測試目標"},
        "capabilities": {
            "single_prediction": True,
            "batch_prediction": True,
            "probability": True,
            "explanation": True,
            "explanation_kind": "decision",
            "routing": True,
            "ensemble": True,
            "multiple_thresholds": True,
        },
        "runtime": {"gpu_required": gpu_required, "runtime_id": runtime_id},
        "input_schema": "input_schema.json",
        "thresholds": "thresholds.json",
        "weights": ["weights.json"],
        "metrics": "metrics.json",
        "sha256": hashes,
    }
    (target_dir / UNIFIED_MANIFEST_NAME).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target_dir


# ---------------------------------------------------------------------------
# Tests covering Section 12 Acceptance Criteria
# ---------------------------------------------------------------------------


def test_tabular_parity_lifecycle_and_restart_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Items 2, 4, 5, 9, 10, 15: Tabular adapter matches direct predict_bundle within 1e-12, lifecycle works, persists across restart."""
    wb = _make_workbench(tmp_path, monkeypatch)
    model_id = _train_manual_model(wb, tmp_path, "回歸 parity 模型")

    adapter = wb.model_manager.get_adapter(model_id)
    assert adapter.status == ModelStatus.NOT_LOADED
    assert adapter.validate_bundle().valid is True
    assert adapter.check_environment().ready is True

    # Single prediction vs direct autonomous_training.predict_bundle
    bundle_dir = wb._manual_models_root / model_id / "bundle"
    sample_df = pd.DataFrame([
        {"reading": "142", "category": "A"},
        {"reading": "101", "category": "B"},
        {"reading": "", "category": "A"},
    ])
    direct_scores = autonomous_training.predict_bundle(bundle_dir, sample_df, use_cache=False)

    single = wb.predict_manual({"fields": {"reading": "142", "category": "A"}})
    assert adapter.status == ModelStatus.READY
    assert single["score"] == pytest.approx(float(direct_scores[0]), abs=1e-12)

    # Batch prediction consistency with single & direct scores
    batch_csv = tmp_path / "parity.csv"
    sample_df.to_csv(batch_csv, index=False)
    wb.open({"path": str(batch_csv)})
    batch = wb.predict_batch({})
    for idx in range(len(sample_df)):
        assert batch["rows"][idx]["score"] == pytest.approx(float(direct_scores[idx]), abs=1e-12)
    assert batch["rows"][0]["positive"] == single["positive"]

    # Unload releases model cleanly and reloads on demand
    unloaded = wb.model_unload({"id": model_id})
    assert unloaded["loaded"] is False
    assert adapter.status == ModelStatus.UNLOADED
    single_after = wb.predict_manual({"fields": {"reading": "142", "category": "A"}})
    assert single_after["score"] == pytest.approx(single["score"], abs=1e-12)

    # Restart Workbench against same private workspace
    wb_restarted = _make_workbench(tmp_path, monkeypatch)
    info = wb_restarted.info({})
    assert info["activeModel"] == model_id
    assert any(m["id"] == model_id and m["source"] == "manual_training" for m in info["models"])


def test_k4_adapter_import_parity_shap_and_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Items 3, 5, 6, 9, 10, 11: K4 compatible bundle imports cleanly, preserves SHAP & exact parity."""
    k4_src = _build_synthetic_k4_bundle(tmp_path / "k4-src")
    wb = _make_workbench(tmp_path, monkeypatch)

    refreshed = wb.import_model({"path": str(k4_src)})
    assert len(refreshed["models"]) == 1
    k4_id = refreshed["models"][0]["id"]
    assert refreshed["models"][0]["engine"] == "k4_catboost"
    assert refreshed["models"][0]["capabilities"]["explanationKind"] == "shap"
    assert refreshed["activeModel"] == k4_id

    # Direct reference computation
    loaded = inference.load_bundle(k4_src)
    sample_fields = demo.example_fields()
    prepared = contract.prepare_rows([contract.parse_input(sample_fields)], loaded.known_levels)
    direct_pred, direct_pool = inference.predict(loaded, prepared)
    direct_shap = explanation.explain(loaded, prepared, direct_pool, sample_fields, direct_pred)

    # Unified adapter single prediction
    unified = wb.predict_manual({"fields": sample_fields, "standalone": True})
    assert unified["score"] == pytest.approx(direct_pred.score, abs=1e-12)
    assert unified["positive"] == direct_pred.positive
    assert unified["reference"] == pytest.approx(direct_shap.reference, abs=1e-12)
    assert unified["reconstructed"] == pytest.approx(direct_shap.reconstructed, abs=1e-12)
    assert len(unified["groups"]) == len(direct_shap.factors)

    # Batch prediction via CSV matches single prediction & exports in row order
    rows = [
        sample_fields,
        dict(sample_fields, hage_y="68", LAB_WBC="18"),
        dict(sample_fields, hage_y="24", TRI_triageid="4"),
    ]
    k4_csv = tmp_path / "k4_cases.csv"
    pd.DataFrame(rows, columns=list(contract.RAW_ORDER)).to_csv(k4_csv, index=False, encoding="utf-8-sig")
    wb.open({"path": str(k4_csv)})
    compat = wb.predict_check_compatibility({})
    assert compat["compatible"] is True
    assert compat["missingColumns"] == []

    batch = wb.predict_batch({})
    assert batch["supportsShap"] is True
    assert batch["total"] == 3
    assert batch["rows"][0]["score"] == pytest.approx(unified["score"], abs=1e-12)
    assert batch["rows"][0]["positive"] == unified["positive"]

    # AI Assistant predict_rows works seamlessly through unified interface
    markdown = wb.predict_rows(1, 2)
    assert "第 **1–2 筆**預測" in markdown

    out_csv = tmp_path / "k4_out.csv"
    wb.export_batch_prediction({"path": str(out_csv)})
    exported = pd.read_csv(out_csv, encoding="utf-8-sig")
    assert list(exported["row_number"]) == [1, 2, 3]
    assert list(exported["predicted_positive"]) == [1 if r["positive"] else 0 for r in batch["rows"]]


def test_input_validation_distinguishes_missing_columns_from_null_values_and_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Items 7, 8: Missing required columns vs column exists with nulls vs invalid numeric format."""
    wb = _make_workbench(tmp_path, monkeypatch)
    _train_manual_model(wb, tmp_path)

    # 1. File missing required column 'category'
    missing_col_csv = tmp_path / "missing_col.csv"
    missing_col_csv.write_text("reading\n120\n130\n", encoding="utf-8")
    wb.open({"path": str(missing_col_csv)})
    compat1 = wb.predict_check_compatibility({})
    assert compat1["compatible"] is False
    assert compat1["missingColumns"] == ["category"]

    # 2. File has all columns, but row 2 has empty cell (allowed!)
    null_cell_csv = tmp_path / "null_cell.csv"
    null_cell_csv.write_text("reading,category\n120,A\n,B\n", encoding="utf-8")
    wb.open({"path": str(null_cell_csv)})
    compat2 = wb.predict_check_compatibility({})
    assert compat2["compatible"] is True
    assert compat2["missingColumns"] == []
    assert compat2["missingValueCells"] == 1

    # 3. File has invalid text in numeric column 'reading'
    bad_type_csv = tmp_path / "bad_type.csv"
    bad_type_csv.write_text("reading,category\nabc,A\n", encoding="utf-8")
    wb.open({"path": str(bad_type_csv)})
    compat3 = wb.predict_check_compatibility({})
    assert compat3["compatible"] is False
    assert compat3["missingColumns"] == []
    assert any(err["code"] == "invalid_numeric" and err["field"] == "reading" for err in compat3["errors"])


def test_composite_adapter_routing_multi_stage_multi_threshold_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Items 6, 7, 11, 14: Registered composite adapter handles LAB+/LAB- routing, Stage 2 rescue, and distinct thresholds."""
    EngineRegistry.register(_SyntheticCompositeAdapter.engine_name, _SyntheticCompositeAdapter)
    try:
        bundle_dir = _create_synthetic_composite_bundle(tmp_path / "composite-v1", name="複合測試模型", version="1.0.0")
        wb = _make_workbench(tmp_path, monkeypatch)
        refreshed = wb.import_model({"path": str(bundle_dir)})
        comp_id = refreshed["activeModel"]
        model_meta = next(m for m in refreshed["models"] if m["id"] == comp_id)
        assert model_meta["capabilities"]["routing"] is True
        assert model_meta["capabilities"]["multipleThresholds"] is True
        assert model_meta["version"] == "1.0.0"

        # Import same model name with a new version -> must not overwrite existing model
        bundle_v2 = _create_synthetic_composite_bundle(tmp_path / "composite-v2", name="複合測試模型", version="2.0.0")
        refreshed2 = wb.import_model({"path": str(bundle_v2)})
        assert len(refreshed2["models"]) == 2
        names = {m["name"] for m in refreshed2["models"]}
        assert "複合測試模型" in names
        assert any("2.0.0" in n for n in names)

        # Switch back to v1 and test 3 distinct routes
        wb.model({"id": comp_id})

        # Case 1: LAB- (empty lab_wbc, age 60 -> 60/120 = 0.50 >= 0.45 -> positive)
        r_lab_minus = wb.predict_manual({"fields": {"age_years": "60", "lab_wbc": "", "dx_block": "S00"}})
        assert r_lab_minus["route"] == "LAB_MINUS"
        assert r_lab_minus["threshold"] == pytest.approx(0.45)
        assert r_lab_minus["positive"] is True

        # Case 2: LAB+ Stage 1 L2 negative (wbc=8 -> 0.31 < 0.50), rescued by Stage 2 (dx=K35 -> 0.72 >= 0.60 -> positive!)
        r_rescue = wb.predict_manual({"fields": {"age_years": "35", "lab_wbc": "8", "dx_block": "K35"}})
        assert r_rescue["route"] == "LAB_PLUS_RESCUE"
        assert r_rescue["scoreType"] == "rescue_score"
        assert r_rescue["threshold"] == pytest.approx(0.60)
        assert r_rescue["positive"] is True
        assert len(r_rescue["stages"]) == 2
        assert r_rescue["stages"][0]["prediction"] == 0
        assert r_rescue["stages"][1]["prediction"] == 1

        # Case 3: Batch prediction & CSV export preserves row order, distinct routes, distinct thresholds, and adapter predictions
        batch_csv = tmp_path / "composite_batch.csv"
        batch_csv.write_text(
            "case_id,age_years,lab_wbc,dx_block\n"
            "R1,60,,S00\n"
            "R2,35,8,K35\n"
            "R3,35,8,J06\n",
            encoding="utf-8",
        )
        wb.open({"path": str(batch_csv)})
        batch = wb.predict_batch({})
        assert batch["multipleThresholds"] is True
        assert [r["route"] for r in batch["rows"]] == ["LAB_MINUS", "LAB_PLUS_RESCUE", "LAB_PLUS_L2"]
        assert [r["positive"] for r in batch["rows"]] == [True, True, False]
        assert batch["rows"][0]["threshold"] == pytest.approx(0.45)
        assert batch["rows"][1]["threshold"] == pytest.approx(0.60)
        assert batch["rows"][2]["threshold"] == pytest.approx(0.50)

        out_csv = tmp_path / "composite_export.csv"
        wb.export_batch_prediction({"path": str(out_csv)})
        df_out = pd.read_csv(out_csv, encoding="utf-8-sig")
        assert list(df_out["case_id"]) == ["R1", "R2", "R3"]
        assert list(df_out["route"]) == ["LAB_MINUS", "LAB_PLUS_RESCUE", "LAB_PLUS_L2"]
        assert list(df_out["predicted_positive"]) == [1, 1, 0]
    finally:
        EngineRegistry.unregister(_SyntheticCompositeAdapter.engine_name)


def test_broken_incompatible_unsafe_and_env_not_ready_bundles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Items 5, 12: Missing weights, hash corruption, version mismatch, forbidden .py/.pkl, GPU/env not ready, atomic rollback."""
    EngineRegistry.register(_SyntheticCompositeAdapter.engine_name, _SyntheticCompositeAdapter)
    try:
        wb = _make_workbench(tmp_path, monkeypatch)

        # 1. Corrupted SHA-256 hash rejected cleanly with zero leftover files
        bad_hash_dir = _create_synthetic_composite_bundle(tmp_path / "bad-hash", corrupt_hash=True)
        with pytest.raises(ValueError, match="SHA-256"):
            wb.import_model({"path": str(bad_hash_dir)})
        assert wb.info({})["models"] == []

        # 2. Incompatible interface_version rejected cleanly
        bad_ver_dir = _create_synthetic_composite_bundle(tmp_path / "bad-ver", interface_version="9.9")
        with pytest.raises(ValueError, match="介面版本不相容"):
            wb.import_model({"path": str(bad_ver_dir)})
        assert wb.info({})["models"] == []

        # 3. Security guard: reject .py script or .pkl inside bundle
        unsafe_dir = _create_synthetic_composite_bundle(tmp_path / "unsafe")
        (unsafe_dir / "hook.py").write_text("print('pwn')", encoding="utf-8")
        with pytest.raises(ValueError, match="安全限制"):
            wb.import_model({"path": str(unsafe_dir)})
        assert wb.info({})["models"] == []

        # 4. Valid bundle requiring unconfigured external runtime -> imported as ENV_NOT_READY, clearly reported, blocked from selection
        env_dir = _create_synthetic_composite_bundle(
            tmp_path / "needs-env",
            name="獨立環境模型",
            runtime_id="tabpfn-gpu-env",
            gpu_required=True,
        )
        refreshed = wb.import_model({"path": str(env_dir)})
        assert len(refreshed["models"]) == 1
        env_model = refreshed["models"][0]
        assert env_model["status"] == "env_not_ready"
        assert env_model["usable"] is False
        assert "執行環境" in env_model["statusDetail"]
        with pytest.raises(ValueError, match="執行環境"):
            wb.model({"id": env_model["id"]})

        # 5. Simulate missing weight file on an already-installed manual model -> surfaced as missing_files
        manual_id = _train_manual_model(wb, tmp_path, "權重遺失測試")
        weight_path = wb._manual_models_root / manual_id / "bundle" / "model-0.cbm"
        weight_path.unlink()
        after = wb.refresh({})
        broken = next(m for m in after["models"] if m["id"] == manual_id)
        assert broken["status"] == "missing_files"
        assert broken["usable"] is False
        assert "model-0.cbm" in broken["statusDetail"]
    finally:
        EngineRegistry.unregister(_SyntheticCompositeAdapter.engine_name)


def test_batch_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Item 13: Cancelling an in-flight batch prediction stops cleanly via cancel_event."""
    class _SlowAdapter(_SyntheticCompositeAdapter):
        engine_name = "synthetic_slow_test_engine"

        def predict_batch(self, frame, *, start_row_id=1, on_progress=None, cancel_event=None, context=None):
            self.ensure_loaded()
            for idx in range(len(frame)):
                if cancel_event is not None and cancel_event.is_set():
                    raise PredictionCancelledError("已取消多筆預測。")
                time.sleep(0.02)
                if on_progress is not None:
                    on_progress(idx + 1, len(frame))
            return super().predict_batch(frame, start_row_id=start_row_id)

    EngineRegistry.register(_SlowAdapter.engine_name, _SlowAdapter)
    try:
        bundle_dir = _create_synthetic_composite_bundle(tmp_path / "slow-bundle", name="慢速取消測試")
        manifest = json.loads((bundle_dir / UNIFIED_MANIFEST_NAME).read_text(encoding="utf-8"))
        manifest["engine"] = _SlowAdapter.engine_name
        (bundle_dir / UNIFIED_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

        wb = _make_workbench(tmp_path, monkeypatch)
        wb.import_model({"path": str(bundle_dir)})

        csv_path = tmp_path / "slow.csv"
        rows = [f"{30 + (i % 40)},10,K35" for i in range(60)]
        csv_path.write_text("age_years,lab_wbc,dx_block\n" + "\n".join(rows) + "\n", encoding="utf-8")
        wb.open({"path": str(csv_path)})

        errors: list[Exception] = []

        def worker():
            try:
                wb.predict_batch({})
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        time.sleep(0.08)
        assert wb.predict_batch_cancel({}) == {"cancelled": True}
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert errors and isinstance(errors[0], PredictionCancelledError)
    finally:
        EngineRegistry.unregister(_SlowAdapter.engine_name)
