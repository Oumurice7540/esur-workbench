"""Unified Model Adapter for legacy K4 CatBoost bundles and the built-in K4 synthetic demo model."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import threading
from time import perf_counter
from typing import Any

import pandas as pd

from ..revision import verified
from ... import contract, demo, explanation, inference
from ..base import ModelAdapter, ModelRuntimeError, PredictionCancelledError, ProgressCallback
from ..result import (
    BatchPredictionOutcome,
    PredictionExplanation,
    ShapGroup,
    ShapTerm,
    UnifiedPrediction,
)
from ..schema import (
    INTERFACE_VERSION,
    BundleFormat,
    EnvironmentReport,
    FieldSchema,
    InputSchema,
    InputValidationIssue,
    InputValidationResult,
    ModelCapabilities,
    ModelMetadata,
    ModelSource,
    ModelStatus,
    RuntimeRequirement,
    ValidationReport,
)
from ..validation import (
    check_runtime_environment,
    map_input_columns,
    merge_adapter_packages,
    read_json_object,
    validate_unified_manifest,
)


_K4_CATEGORY_OPTIONS: dict[str, tuple[str, ...]] = {
    "psex": ("1", "2"),
    "TRI_triageid": ("1", "2", "3", "4", "5"),
}

_K4_FIELD_UNITS: dict[str, str] = {
    "hage_y": "歲",
}


def _k4_unit(name: str) -> str:
    if name in _K4_FIELD_UNITS:
        return _K4_FIELD_UNITS[name]
    if name.startswith("VS_hbp") or name.startswith("VS_lbp"):
        return "mmHg"
    if name.startswith("VS_pulse"):
        return "次/分"
    if name.startswith("VS_temper"):
        return "°C"
    if name.startswith("VS_breathe"):
        return "次/分"
    if name.startswith("VS_spo2"):
        return "%"
    return ""


def build_k4_input_schema() -> InputSchema:
    fields: list[FieldSchema] = []
    for name in contract.RAW_ORDER:
        if name in contract.NUMERICAL:
            ftype = "numeric"
            options: tuple[str, ...] = ()
        elif name in contract.BINARY:
            ftype = "binary"
            options = ("0", "1")
        else:
            ftype = "categorical"
            options = _K4_CATEGORY_OPTIONS.get(name, ())
        fields.append(
            FieldSchema(
                name=name,
                display_name=contract.field_label(name),
                type=ftype,  # type: ignore[arg-type]
                unit=_k4_unit(name),
                required=True,
                allow_missing=True,
                options=options,
                group=contract.raw_group(name),
            )
        )
    return InputSchema(fields=tuple(fields), uses_legacy_k4_form=True)


_K4_SCHEMA = build_k4_input_schema()


def _finite_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


class K4ModelAdapter(ModelAdapter):
    """Adapter integrating verified K4 CatBoost bundles (contract, feature engineering, threshold, SHAP)."""

    engine_name = "k4_catboost"
    supports_cpu_fallback = True
    supports_gpu_switching = False

    def __init__(
        self,
        *,
        model_id: str,
        bundle_root: Path,
        source: ModelSource = ModelSource.IMPORTED,
        bundle_format: BundleFormat = "legacy_k4",
        manifest: dict[str, Any] | None = None,
        is_default: bool = False,
        extra_meta: dict[str, Any] | None = None,
        deletable: bool = True,
    ) -> None:
        super().__init__()
        self._model_id = model_id
        self._bundle_root = Path(bundle_root)
        self._source = source
        self._bundle_format: BundleFormat = bundle_format
        self._manifest = manifest
        self._is_default = is_default
        self._extra_meta = dict(extra_meta or {})
        self._deletable = deletable
        self._loaded: inference.LoadedModel | None = None

    def _k4_dir(self) -> Path:
        if self._bundle_format == "unified_v1" and (self._bundle_root / "k4" / "manifest.json").is_file():
            return self._bundle_root / "k4"
        return self._bundle_root

    def _runtime_requirement(self) -> RuntimeRequirement:
        if self._bundle_format == "unified_v1" and isinstance(self._manifest, dict):
            base = RuntimeRequirement.from_dict(self._manifest.get("runtime"))
            return replace(
                base,
                python_packages=merge_adapter_packages(base.python_packages, ("catboost",)),
            )
        return RuntimeRequirement(python_packages=("catboost",))

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            single_prediction=True,
            batch_prediction=True,
            probability=True,
            explanation=True,
            explanation_kind="shap",
            routing=False,
            ensemble=False,
            multiple_thresholds=False,
        )

    def get_input_schema(self) -> InputSchema:
        return _K4_SCHEMA

    def get_model_info(self) -> ModelMetadata:
        entry = self._extra_meta.get("registry_entry")
        if entry is not None:
            metrics = entry.metrics or {}
            return ModelMetadata(
                model_id=self._model_id,
                name=entry.name,
                version=entry.name,
                source=self._source,
                model_type="single",
                engine="k4_catboost",
                bundle_format=self._bundle_format,
                task="binary_classification",
                target_name="OPwithin72hr",
                target_description="到院後 72 小時內是否接受手術",
                created_at=entry.created_at,
                feature_count=len(entry.feature_order),
                threshold=float(entry.threshold),
                thresholds={"default": float(entry.threshold)},
                protocol=entry.evaluation_protocol,
                f1=_finite_float(metrics.get("f1")),
                ap=_finite_float(metrics.get("ap")),
                precision=_finite_float(metrics.get("precision")),
                recall=_finite_float(metrics.get("recall")),
                metrics=metrics if metrics else None,
                is_default=self._is_default,
                demo=bool(entry.is_synthetic),
                deletable=self._deletable,
                interface_version=INTERFACE_VERSION,
                bundle_path=str(self._bundle_root),
                capabilities=self.get_capabilities(),
                runtime=self._runtime_requirement(),
            )

        k4_dir = self._k4_dir()
        manifest = read_json_object(k4_dir / "manifest.json")
        rule = read_json_object(k4_dir / "threshold.json")
        prep = read_json_object(k4_dir / "preprocessing.json")
        threshold = float(rule["threshold"])
        name = str(
            (self._manifest or {}).get("name")
            or self._extra_meta.get("name")
            or manifest.get("model_version")
            or self._model_id
        )
        version = str((self._manifest or {}).get("version") or manifest.get("model_version") or "1.0.0")
        feature_order = prep.get("feature_order") or list(contract.FEATURE_ORDER)
        return ModelMetadata(
            model_id=self._model_id,
            name=name,
            version=version,
            source=self._source,
            model_type="single",
            engine="k4_catboost",
            bundle_format=self._bundle_format,
            task="binary_classification",
            target_name="OPwithin72hr",
            target_description="到院後 72 小時內是否接受手術",
            created_at=str(manifest.get("created_at") or ""),
            feature_count=len(feature_order),
            threshold=threshold,
            thresholds={"default": threshold},
            protocol=str(self._extra_meta.get("protocol") or rule.get("source") or "K4 相容模型套件"),
            is_default=self._is_default,
            demo=bool(manifest.get("is_synthetic")),
            deletable=self._deletable,
            interface_version=str((self._manifest or {}).get("interface_version") or INTERFACE_VERSION),
            bundle_path=str(self._bundle_root),
            capabilities=self.get_capabilities(),
            runtime=self._runtime_requirement(),
        )

    def check_environment(self) -> EnvironmentReport:
        return check_runtime_environment(
            self._runtime_requirement(),
            context_check=self.check_context(),
            adapter_supports_cpu_fallback=self.supports_cpu_fallback,
            adapter_supports_gpu_switching=self.supports_gpu_switching,
        )

    @verified
    def validate_bundle(self) -> ValidationReport:
        verified = 0
        iface_version = INTERFACE_VERSION
        if self._bundle_format == "unified_v1":
            report, _ = validate_unified_manifest(self._bundle_root)
            if not report.valid:
                return report
            verified = report.verified_hashes
            iface_version = report.interface_version

        k4_dir = self._k4_dir()
        missing = inference.missing_bundle_files(k4_dir)
        if missing:
            return ValidationReport(
                valid=False,
                status=ModelStatus.MISSING_FILES,
                bundle_format=self._bundle_format,
                interface_version=iface_version,
                missing_files=missing,
                errors=(f"缺少 K4 模型檔案：{'、'.join(missing)}。",),
            )
        try:
            inference.validate_bundle_metadata(k4_dir)
        except inference.BundleError as exc:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format=self._bundle_format,
                interface_version=iface_version,
                errors=(str(exc),),
            )
        return ValidationReport(
            valid=True,
            status=ModelStatus.READY,
            bundle_format=self._bundle_format,
            interface_version=iface_version,
            verified_hashes=max(verified, len(inference.BUNDLE_FILES) - 1),
        )

    def load_model(self) -> None:
        with self._lock:
            self._loaded = inference.load_bundle(self._k4_dir())

    def warm_references(self):
        contract.warm_references()

    def unload_model(self) -> None:
        with self._lock:
            self._prepared_row = None
            self._loaded = None
            self._set_status(ModelStatus.UNLOADED)

    def validate_input(
        self,
        data: dict[str, Any] | pd.DataFrame,
        *,
        strict: bool = False,
    ) -> InputValidationResult:
        if isinstance(data, dict):
            unknown = sorted(set(data) - set(contract.RAW_ORDER))
            errors: list[InputValidationIssue] = [
                InputValidationIssue(field=name, code="unknown_field", message="此欄位不在原始輸入契約中。")
                for name in unknown
            ]
            fields = {name: "" if data.get(name) is None else str(data.get(name)) for name in contract.RAW_ORDER}
            checked = contract.inspect_input(fields)
            missing_cells = 0
            missing_by_col: dict[str, int] = {}
            for name, parsed in checked.items():
                if parsed.error:
                    errors.append(InputValidationIssue(field=name, code="invalid_value", message=parsed.error, value=fields[name][:40]))
                elif parsed.value is None:
                    missing_cells += 1
                    missing_by_col[name] = 1
            return InputValidationResult(
                ok=len(errors) == 0,
                total_rows=1,
                mapped_columns={name: name for name in contract.RAW_ORDER},
                missing_value_cells=missing_cells,
                missing_value_columns=missing_by_col,
                errors=tuple(errors[:50]),
            )

        if not isinstance(data, pd.DataFrame):
            raise ValueError("輸入資料必須是單筆欄位字典或資料表。")
        mapped, missing_req, missing_opt = map_input_columns(_K4_SCHEMA, list(data.columns))
        errors = [
            InputValidationIssue(field=col, code="missing_column", message=f"檔案缺少必要 K4 欄位：{col}。")
            for col in missing_req
        ]
        if len(data) == 0:
            errors.append(InputValidationIssue(field="", code="empty_table", message="預測資料沒有資料列。"))
            return InputValidationResult(
                ok=False,
                total_rows=0,
                missing_columns=tuple(missing_req),
                optional_missing_columns=tuple(missing_opt),
                mapped_columns=mapped,
                errors=tuple(errors),
            )

        missing_cells = 0
        missing_by_col = {}
        for name in contract.RAW_ORDER:
            src_col = mapped.get(name)
            if src_col is None:
                continue
            col_missing = 0
            for row_idx, val in enumerate(data[src_col].tolist(), start=1):
                parsed = contract.parse_field(name, "" if val is None else val)
                if parsed.error:
                    if len(errors) < 50:
                        errors.append(InputValidationIssue(
                            field=name,
                            code="invalid_value",
                            message=f"第 {row_idx} 列「{contract.field_label(name)}」：{parsed.error}",
                            row=row_idx,
                            value=str(val)[:40],
                        ))
                elif parsed.value is None:
                    col_missing += 1
            if col_missing:
                missing_cells += col_missing
                missing_by_col[name] = col_missing

        return InputValidationResult(
            ok=len(errors) == 0,
            total_rows=len(data),
            missing_columns=tuple(missing_req),
            optional_missing_columns=tuple(missing_opt),
            mapped_columns=mapped,
            missing_value_cells=missing_cells,
            missing_value_columns=missing_by_col,
            errors=tuple(errors),
        )

    def _to_explanation(self, shap: explanation.ShapExplanation, feature_order: tuple[str, ...], raw_score: float) -> PredictionExplanation:
        return PredictionExplanation(
            kind="shap",
            summary=shap.narrative,
            raw_score=float(raw_score),
            reference=float(shap.reference),
            reconstructed=float(shap.reconstructed),
            feature_order=tuple(feature_order),
            narrative=shap.narrative,
            groups=tuple(
                ShapGroup(
                    name=factor.name,
                    value=float(factor.value),
                    terms=tuple(ShapTerm(feature=term.feature, value=float(term.value)) for term in factor.terms),
                )
                for factor in shap.factors
            ),
        )

    def predict(
        self,
        record: dict[str, Any],
        *,
        row_id: int | str = 0,
        include_explanation: bool = True,
        context: dict[str, Any] | None = None,
    ) -> UnifiedPrediction:
        self.ensure_loaded(context=context)
        device, env_warnings = self.resolve_execution_device()
        if device != "cpu":
            raise ModelRuntimeError("K4 模型適配器僅支援 CPU 推論，禁止以未支援裝置執行。")
        assert self._loaded is not None
        unknown = set(record) - set(contract.RAW_ORDER)
        if unknown:
            raise contract.InputError(dict.fromkeys(sorted(unknown), "此欄位不在原始輸入契約中。"))
        fields = {name: "" if record.get(name) is None else str(record.get(name)) for name in contract.RAW_ORDER}

        started = perf_counter()
        with self._lock:
            self._set_status(ModelStatus.PREDICTING)
            try:
                loaded = self._loaded
                key = tuple(fields.values())
                cached = getattr(self, "_prepared_row", None)
                if cached and cached[0] is loaded and cached[1] == key:
                    prepared = cached[2]
                else:
                    prepared = contract.prepare_rows([contract.parse_input(fields)], loaded.known_levels)
                    if sum(map(len, key)) <= 65536:
                        self._prepared_row = loaded, key, prepared
                result, pool = inference.predict(loaded, prepared, task_type="CPU")
                shap_obj = explanation.explain(loaded, prepared, pool, fields, result) if include_explanation else None
            finally:
                if self._loaded is not None:
                    self._set_status(ModelStatus.READY)
        elapsed_ms = (perf_counter() - started) * 1000.0

        info = self.get_model_info()
        expl = self._to_explanation(shap_obj, loaded.feature_order, result.raw_score) if shap_obj is not None else None
        ctx = context or {}
        if ctx.get("capture_shap_out") is not None and isinstance(ctx["capture_shap_out"], dict):
            ctx["capture_shap_out"]["result"] = result
            ctx["capture_shap_out"]["shap"] = shap_obj
            if not include_explanation and ctx.get("defer_shap"):
                ctx["capture_shap_out"]["prepared"] = (loaded, prepared, pool, fields)
        score = float(result.score)
        thr = float(result.provenance.threshold)
        delta = score - thr
        decision_reason = (
            f"K4 CatBoost 機率分數 {score:.6f} {'達到' if result.positive else '低於'}凍結門檻 {thr:.6f}"
            f"（差值 {delta:+.4f}），判定為{'陽性' if result.positive else '陰性'}。"
        )
        return UnifiedPrediction(
            row_id=row_id,
            model_id=info.model_id,
            model_name=result.provenance.version,
            model_version=result.provenance.version,
            prediction=1 if result.positive else 0,
            score=score,
            score_type="probability",
            threshold=thr,
            route="k4_catboost",
            route_label="K4 CatBoost",
            decision_method="single",
            decision_reason=decision_reason,
            final_stage="K4 CatBoost",
            selected_engines=("catboost",),
            explanation=expl,
            warnings=env_warnings,
            elapsed_ms=elapsed_ms,
            manual=bool(ctx.get("manual", False)),
            source_label=ctx.get("source_label"),
        )

    def finish_shap(self, capture):
        loaded, prepared, pool, fields = capture["prepared"]
        with self._lock:
            if self._loaded is not loaded or not self.is_loaded or not self.validate_bundle().valid:
                raise ModelRuntimeError("模型已變更，請重新預測。")
            result = capture["result"]
            shap = explanation.explain(loaded, prepared, pool, fields, result)
            return self._to_explanation(shap, loaded.feature_order, result.raw_score), shap

    def predict_batch(
        self,
        frame: pd.DataFrame,
        *,
        start_row_id: int = 1,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        context: dict[str, Any] | None = None,
    ) -> BatchPredictionOutcome:
        self.ensure_loaded(context=context)
        device, env_warnings = self.resolve_execution_device()
        if device != "cpu":
            raise ModelRuntimeError("K4 模型適配器僅支援 CPU 推論，禁止以未支援裝置執行。")
        assert self._loaded is not None
        if frame.empty:
            raise ModelRuntimeError("預測資料沒有資料列。")

        mapped, missing_req, _ = map_input_columns(_K4_SCHEMA, list(frame.columns))
        if missing_req:
            raise ModelRuntimeError("預測資料缺少 K4 必要欄位：" + "、".join(missing_req[:10]))

        loaded = self._loaded
        info = self.get_model_info()
        total = len(frame)
        chunk_size = 500
        started = perf_counter()
        all_preds: list[UnifiedPrediction] = []

        with self._lock:
            self._set_status(ModelStatus.PREDICTING)
            try:
                for offset in range(0, total, chunk_size):
                    if cancel_event is not None and cancel_event.is_set():
                        raise PredictionCancelledError("已取消多筆預測。")
                    end = min(offset + chunk_size, total)
                    chunk = frame.iloc[offset:end]
                    chunk_start = perf_counter()
                    records = [
                        {name: "" if row[mapped[name]] is None else str(row[mapped[name]]) for name in contract.RAW_ORDER}
                        for _, row in chunk.iterrows()
                    ]
                    parsed = [contract.parse_input(rec) for rec in records]
                    prepared = contract.prepare_rows(parsed, loaded.known_levels)
                    preds = inference.predict_batch(loaded, prepared, task_type="CPU")
                    per_row_ms = ((perf_counter() - chunk_start) * 1000.0) / max(1, len(preds))
                    for idx, item in enumerate(preds):
                        item_score = float(item.score)
                        item_thr = float(item.provenance.threshold)
                        item_reason = (
                            f"K4 CatBoost 機率分數 {item_score:.6f} {'達到' if item.positive else '低於'}凍結門檻 {item_thr:.6f}"
                            f"（差值 {item_score - item_thr:+.4f}），判定為{'陽性' if item.positive else '陰性'}。"
                        )
                        all_preds.append(
                            UnifiedPrediction(
                                row_id=start_row_id + offset + idx,
                                model_id=info.model_id,
                                model_name=item.provenance.version,
                                model_version=item.provenance.version,
                                prediction=1 if item.positive else 0,
                                score=item_score,
                                score_type="probability",
                                threshold=item_thr,
                                route="k4_catboost",
                                route_label="K4 CatBoost",
                                decision_method="single",
                                decision_reason=item_reason,
                                final_stage="K4 CatBoost",
                                selected_engines=("catboost",),
                                warnings=env_warnings,
                                elapsed_ms=per_row_ms,
                            )
                        )
                    if on_progress is not None:
                        on_progress(end, total)
            finally:
                if self._loaded is not None:
                    self._set_status(ModelStatus.READY)

        return BatchPredictionOutcome(
            model_id=info.model_id,
            model_name=loaded.provenance.version,
            model_version=loaded.provenance.version,
            predictions=tuple(all_preds),
            threshold=float(loaded.provenance.threshold),
            supports_shap=True,
            supports_probability=True,
            multiple_thresholds=False,
            warnings=env_warnings,
            elapsed_ms=(perf_counter() - started) * 1000.0,
            preview_columns=("hage_y", "TRI_triageid", contract.DX),
        )


class K4DemoAdapter(K4ModelAdapter):
    """Built-in synthetic K4 demo model adapter (reuses esur_desktop.demo.load_demo)."""

    engine_name = "k4_demo"

    def __init__(self) -> None:
        super().__init__(
            model_id="demo",
            bundle_root=Path("."),
            source=ModelSource.BUILTIN,
            bundle_format="builtin_demo",
            is_default=False,
            deletable=False,
        )

    def get_model_info(self) -> ModelMetadata:
        return ModelMetadata(
            model_id="demo",
            name="人工示範模型",
            version=demo.DEMO.version,
            source=ModelSource.BUILTIN,
            model_type="single",
            engine="k4_demo",
            bundle_format="builtin_demo",
            task="binary_classification",
            target_name="OPwithin72hr",
            target_description="人工資料展示用預測目標",
            feature_count=len(contract.FEATURE_ORDER),
            threshold=float(demo.DEMO.threshold),
            thresholds={"default": float(demo.DEMO.threshold)},
            protocol="人工資料展示",
            is_default=False,
            demo=True,
            deletable=False,
            interface_version=INTERFACE_VERSION,
            capabilities=self.get_capabilities(),
            runtime=RuntimeRequirement(python_packages=("catboost",)),
        )

    def validate_bundle(self) -> ValidationReport:
        return ValidationReport(
            valid=True,
            status=ModelStatus.READY,
            bundle_format="builtin_demo",
            interface_version=INTERFACE_VERSION,
        )

    def load_model(self) -> None:
        with self._lock:
            self._loaded = demo.load_demo()
