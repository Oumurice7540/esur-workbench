"""Unified Model Adapter for ESUR R4-A1-Optimized (CatBoost K4 + TabPFN-3.5-Fast K2 + Causilo 1.5.1 K2)."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import threading
from time import perf_counter
from typing import Any

import pandas as pd

from ...revision import verified, file_revision
from .... import contract
from ...base import ModelAdapter, ModelRuntimeError, PredictionCancelledError, ProgressCallback
from ...result import (
    BatchPredictionOutcome,
    StageDecision,
    StageStatus,
    UnifiedPrediction,
)
from ...runtime_registry import RuntimeRegistry, in_workspace
from ...schema import (
    INTERFACE_VERSION,
    BundleFormat,
    ContextCheckResult,
    EnvironmentReport,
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
from ...validation import (
    check_runtime_environment,
    map_input_columns,
    merge_adapter_packages,
    read_json_object,
)
from ...r4_diagnostics import stage, stage_sink
from ...worker_client import ExternalWorkerClient, R4_SINGLE_TIMEOUT
from .features import LAB_FIELDS, R4_INPUT_SCHEMA, RAW_ORDER
from .inference import LoadedR4Runtime, load_r4_models, score_r4_records
from .routing import R4RowDecision, decision_to_unified_prediction
from .validation import ValidatedR4Bundle, validate_r4_bundle_static, validate_r4_context, resolve_r4_context_dir


R4_ENGINE_NAME = "r4_a1_optimized"


def _finite_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _deserialize_worker_decision(raw: dict[str, Any]) -> R4RowDecision:
    stages = tuple(
        StageDecision(
            stage_id=str(s.get("stage_id") or ""),
            name=str(s.get("name") or ""),
            status=StageStatus(str(s.get("status") or "executed")),
            route=s.get("route"),
            score=_finite_float(s.get("score")),
            score_type=s.get("score_type"),
            threshold=_finite_float(s.get("threshold")),
            prediction=int(s["prediction"]) if s.get("prediction") is not None else None,
            selected_engine=s.get("selected_engine"),
            weight=_finite_float(s.get("weight")),
            reason=str(s.get("reason") or ""),
            note=str(s.get("note") or ""),
        )
        for s in (raw.get("stages") or [])
    )
    return R4RowDecision(
        has_lab=bool(raw["has_lab"]),
        icd_block=raw.get("icd_block"),
        catboost_score=_finite_float(raw.get("catboost_score")),
        tabpfn_score=_finite_float(raw.get("tabpfn_score")),
        l2_score=_finite_float(raw.get("l2_score")),
        causilo_score=_finite_float(raw.get("causilo_score")),
        base_prediction=int(raw["base_prediction"]),
        rescue_eligible=bool(raw["rescue_eligible"]),
        rescue_triggered=bool(raw["rescue_triggered"]),
        final_prediction=int(raw["final_prediction"]),
        score=float(raw["score"]),
        score_type=str(raw["score_type"]),
        threshold=float(raw["threshold"]),
        route=str(raw["route"]),
        route_label=str(raw["route_label"]),
        decision_method=str(raw["decision_method"]),
        final_stage=str(raw["final_stage"]),
        selected_engines=tuple(str(e) for e in (raw.get("selected_engines") or [])),
        stages=stages,
        decision_reason=str(raw.get("decision_reason") or ""),
    )


class R4A1OptimizedAdapter(ModelAdapter):
    """Formal ESUR Workbench ModelAdapter for R4-A1-Optimized."""

    engine_name = R4_ENGINE_NAME

    def __init__(
        self,
        *,
        model_id: str,
        bundle_root: Path,
        source: ModelSource = ModelSource.IMPORTED,
        bundle_format: BundleFormat = "unified_v1",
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
        self._manifest = manifest or read_json_object(self._bundle_root / "model_manifest.json")
        self._is_default = is_default
        self._extra_meta = dict(extra_meta or {})
        self._deletable = deletable

        self._context_cache = self._worker_key = None
        self._validated_cache: ValidatedR4Bundle | None = None
        self._local_runtime: LoadedR4Runtime | None = None
        self._worker_client: ExternalWorkerClient | None = None
        self._last_worker_info: dict[str, Any] = {}
        self._loaded_context_dir: Path | None = None
        self._active_call_context: dict[str, Any] | None = None

    @property
    def backend_mode(self) -> str:
        r4_cfg = self._manifest.get("r4_config") if isinstance(self._manifest.get("r4_config"), dict) else {}
        return str(r4_cfg.get("backend_mode") or "real_r4").strip()

    @property
    def supports_gpu_switching(self) -> bool:  # type: ignore[override]
        # Real R4 runs TabPFN-3.5-Fast and Causilo 1.5.1 directly on PyTorch CUDA;
        # synthetic_r4 uses CatBoost CPU surrogates and does not claim GPU switching.
        return self.backend_mode == "real_r4"

    @property
    def supports_cpu_fallback(self) -> bool:  # type: ignore[override]
        return True

    @property
    def last_worker_info(self) -> dict[str, Any]:
        return dict(self._last_worker_info)

    def _get_validated(self) -> ValidatedR4Bundle:
        report = self.validate_bundle()
        validated = self._validated_cache
        if not report.valid or validated is None:
            raise ModelRuntimeError("；".join(report.errors) or report.status.label)
        return validated

    def _runtime_requirement(self) -> RuntimeRequirement:
        base = RuntimeRequirement.from_dict(self._manifest.get("runtime"))
        if self.backend_mode == "real_r4":
            extra = ("catboost", "torch", "tabpfn", "causilo", "safetensors")
        else:
            extra = ("catboost",)
        return replace(
            base,
            python_packages=merge_adapter_packages(base.python_packages, extra),
        )

    def get_capabilities(self) -> ModelCapabilities:
        if isinstance(self._manifest.get("capabilities"), dict):
            return ModelCapabilities.from_dict(self._manifest.get("capabilities"))
        return ModelCapabilities(
            single_prediction=True,
            batch_prediction=True,
            probability=True,
            explanation=True,
            explanation_kind="decision",
            routing=True,
            ensemble=True,
            multiple_thresholds=True,
        )

    def get_input_schema(self) -> InputSchema:
        return R4_INPUT_SCHEMA

    def get_model_info(self) -> ModelMetadata:
        thresholds_dict: dict[str, float] = {}
        structure = None
        primary_threshold: float | None = None
        metrics: dict[str, Any] | None = None
        protocol = str(self._extra_meta.get("protocol") or "")
        provenance: dict[str, Any] = {}
        try:
            validated = self._validated_cache or self._get_validated()
            thresholds_dict["l2"] = float(validated.thresholds.l2)
            thresholds_dict["lab_minus_causilo"] = float(validated.thresholds.lab_minus_causilo)
            if validated.thresholds.rescue_causilo is not None:
                thresholds_dict["rescue_causilo"] = float(validated.thresholds.rescue_causilo)
            primary_threshold = float(validated.thresholds.l2)
            structure = {
                "kind": "r4_a1_optimized",
                "labCount": len(LAB_FIELDS),
                "rescueBlocks": sorted(validated.thresholds.rescue_blocks),
                "weights": {
                    "catboost_k4": validated.thresholds.l2_weight_catboost,
                    "tabpfn_fast_k2": validated.thresholds.l2_weight_tabpfn,
                },
            }
            metrics = validated.metrics
            provenance = validated.provenance
        except Exception:
            pass

        if isinstance(metrics, dict) and not protocol:
            protocol = str(metrics.get("protocol") or metrics.get("evaluation_protocol") or "")
        if not protocol:
            protocol = (
                "R4-A1-Optimized 人工驗收模型（非正式研究成績）"
                if self.backend_mode == "synthetic_r4"
                else "R4-A1-Optimized（20260914 開發資料交付門檻；非獨立外部驗證）"
            )

        target = self._manifest.get("target") if isinstance(self._manifest.get("target"), dict) else {}
        enriched_metrics: dict[str, Any] = dict(metrics) if isinstance(metrics, dict) else {}
        if provenance:
            enriched_metrics.setdefault("provenance", provenance)
        enriched_metrics.setdefault(
            "components",
            [
                {"name": "CatBoost K4", "panel": "K4 (182 欄)", "role": "LAB+ Stage-1 L2 (50%)"},
                {"name": "TabPFN-3.5-Fast K2", "panel": "K2 (175 欄)", "role": "LAB+ Stage-1 L2 (50%)"},
                {"name": "Causilo 1.5.1 K2", "panel": "K2 (175 欄)", "role": "LAB− 主模型 & LAB+ 外傷救援 (S00-S09 / S20-S29 / T07)"},
            ],
        )
        enriched_metrics.setdefault("backend_mode", self.backend_mode)

        return ModelMetadata(
            model_id=self._model_id,
            name=str(self._manifest.get("name") or self._extra_meta.get("name") or self._model_id),
            version=str(self._manifest.get("version") or "1.0.0"),
            source=self._source,
            model_type="composite",
            engine=R4_ENGINE_NAME,
            bundle_format=self._bundle_format,
            task=str(self._manifest.get("task") or "binary_classification"),
            target_name=str(target.get("name") or "OPwithin72hr"),
            target_description=str(target.get("description") or "到院後 72 小時內是否接受手術"),
            created_at=str(self._manifest.get("created_at") or ""),
            feature_count=len(RAW_ORDER),
            threshold=primary_threshold,
            thresholds=thresholds_dict,
            inference_structure=structure,
            protocol=protocol,
            f1=_finite_float(metrics.get("f1")) if isinstance(metrics, dict) else None,
            ap=_finite_float(metrics.get("ap")) if isinstance(metrics, dict) else None,
            precision=_finite_float(metrics.get("precision")) if isinstance(metrics, dict) else None,
            recall=_finite_float(metrics.get("recall")) if isinstance(metrics, dict) else None,
            metrics=enriched_metrics,
            is_default=self._is_default,
            demo=(self.backend_mode == "synthetic_r4"),
            deletable=self._deletable,
            interface_version=str(self._manifest.get("interface_version") or INTERFACE_VERSION),
            bundle_path=str(self._bundle_root),
            capabilities=self.get_capabilities(),
            runtime=self._runtime_requirement(),
        )

    def _context(self, context):
        req = self._runtime_requirement()
        if not req.context_required:
            return validate_r4_context(self._model_id, self._validated_cache, context_required=False)
        directory = resolve_r4_context_dir(self._model_id, self._bundle_root, context_arg=context)
        def version():
            if directory is None:
                return None
            try:
                return (directory.resolve(), file_revision(directory/"context_manifest.json"),
                        file_revision(directory/"context_k2.npz"))
            except OSError:
                return None
        key = version()
        if key is not None and self._context_cache and key == self._context_cache[0]:
            return self._context_cache[1]
        if self.is_loaded:
            self.unload_model()
        with stage("context_validation"):
            result = validate_r4_context(self._model_id, self._validated_cache,
                                         context_required=True, context_arg=context)
        if key is not None and result[0].ready:
            if version() != key:
                raise ModelRuntimeError("上下文在驗證期間變更。")
            self._context_cache = key, result
        return result

    @in_workspace
    def check_context(self, context=None):
        with self._lock:
            if self._validated_cache is None and not self.validate_bundle().valid:
                return super().check_context(context)
            return self._context(context if context is not None else self._active_call_context)[0]

    def _environment_for_load(self):
        if self._worker_client and self._worker_client.is_running and self.is_loaded and self._last_env_report:
            return self._last_env_report
        return self.check_environment()

    @in_workspace
    def ensure_loaded(self, *, context=None):
        with self._lock:
            if self._managed_call and self.is_loaded:
                return
            prev_ctx = self._active_call_context
            self._active_call_context = context
            try:
                if self._use_external_worker():
                    trusted = RuntimeRegistry.get(self._runtime_requirement().runtime_id)
                    try:
                        key = (trusted, file_revision(trusted.python_executable)) if trusted else None
                    except OSError:
                        key = None
                    if self._worker_client and (not self._worker_client.is_running or
                                                not self.is_loaded or key is None or key != self._worker_key):
                        self.unload_model()
                    self._worker_key = key
                if self.is_loaded:
                    self._context(context)
                super().ensure_loaded(context=context)
            except Exception:
                if self._worker_client or self._local_runtime:
                    self.unload_model()
                raise
            finally:
                self._active_call_context = prev_ctx

    @in_workspace
    def check_environment(self) -> EnvironmentReport:
        return check_runtime_environment(
            self._runtime_requirement(),
            context_check=self.check_context(),
            adapter_supports_cpu_fallback=self.supports_cpu_fallback,
            adapter_supports_gpu_switching=self.supports_gpu_switching,
        )

    @verified
    def validate_bundle(self) -> ValidationReport:
        report, validated = validate_r4_bundle_static(self._bundle_root)
        if report.valid and validated is not None:
            self._validated_cache = validated
        return report

    def _use_external_worker(self) -> bool:
        rid = (self._runtime_requirement().runtime_id or "default").strip() or "default"
        return rid != "default"

    def load_model(self) -> None:
        with self._lock:
            validated = self._get_validated()
            device, _ = self.resolve_execution_device()
            req = self._runtime_requirement()
            ctx_res, ctx_dir = self._context(self._active_call_context)
            if not ctx_res.ready:
                raise ModelRuntimeError(ctx_res.detail or ctx_res.status.label)

            if self._use_external_worker():
                rid = (req.runtime_id or "r4-a1-optimized").strip()
                trusted = RuntimeRegistry.get(rid)
                if trusted is None:
                    raise ModelRuntimeError(f"找不到已授權的執行環境「{rid}」。")
                if self._worker_client is None or not self._worker_client.is_running:
                    self._worker_client = ExternalWorkerClient(
                        runtime_id=rid,
                        python_executable=trusted.python_executable,
                        engine=R4_ENGINE_NAME,
                        on_diagnostic=stage_sink.get(),
                    )
                    init_info = self._worker_client.start(timeout=60.0)
                    self._last_worker_info = dict(init_info)
                load_resp = self._worker_client.load_model(
                    model_id=self._model_id,
                    bundle_root=self._bundle_root,
                    effective_device=device,
                    context_dir=ctx_dir,
                    timeout=600.0,
                )
                self._last_worker_info.update(load_resp)
                self._loaded_context_dir = ctx_dir
                self._local_runtime = None
            else:
                self._local_runtime = load_r4_models(
                    validated,
                    effective_device=device,
                    context_dir=ctx_dir,
                )
                self._loaded_context_dir = ctx_dir
                self._last_worker_info = {
                    "in_process": True,
                    "backend_mode": self._local_runtime.backend_mode,
                    "effective_device": self._local_runtime.effective_device,
                    "context_rows": self._local_runtime.context_rows,
                    "load_seconds": round(self._local_runtime.load_seconds, 4),
                    "component_versions": self._local_runtime.component_versions or {},
                }

    def warm_references(self):
        with self._lock:
            if self._worker_client:
                self._worker_client.call("warm_references", timeout=60.0)
            else:
                contract.warm_references(self._validated_cache.reference_dir)

    def unload_model(self) -> None:
        with self._lock:
            if self._local_runtime is not None:
                try:
                    self._local_runtime.release()
                finally:
                    self._local_runtime = None
            if self._worker_client is not None:
                try:
                    self._worker_client.unload_model(timeout=15.0)
                except Exception:
                    pass
                try:
                    self._worker_client.shutdown(timeout=10.0)
                finally:
                    self._worker_client = None
            self._context_cache = None
            self._loaded_context_dir = None
            self._set_status(ModelStatus.UNLOADED)

    def validate_input(
        self,
        data: dict[str, Any] | pd.DataFrame,
        *,
        strict: bool = False,
    ) -> InputValidationResult:
        if isinstance(data, dict):
            unknown = sorted(set(data) - set(RAW_ORDER))
            errors: list[InputValidationIssue] = [
                InputValidationIssue(field=name, code="unknown_field", message="此欄位不在 R4 原始輸入契約中。")
                for name in unknown
            ]
            fields = {name: "" if data.get(name) is None else str(data.get(name)) for name in RAW_ORDER}
            checked = contract.inspect_input(fields)
            missing_cells = 0
            missing_by_col: dict[str, int] = {}
            for name, parsed in checked.items():
                if parsed.error:
                    errors.append(
                        InputValidationIssue(
                            field=name,
                            code="invalid_value",
                            message=parsed.error,
                            value=fields[name][:40],
                        )
                    )
                elif parsed.value is None:
                    missing_cells += 1
                    missing_by_col[name] = 1
            return InputValidationResult(
                ok=len(errors) == 0,
                total_rows=1,
                mapped_columns={name: name for name in RAW_ORDER},
                missing_value_cells=missing_cells,
                missing_value_columns=missing_by_col,
                errors=tuple(errors[:50]),
            )

        if not isinstance(data, pd.DataFrame):
            raise ValueError("輸入資料必須是單筆欄位字典或資料表。")
        mapped, missing_req, missing_opt = map_input_columns(R4_INPUT_SCHEMA, list(data.columns))
        errors = [
            InputValidationIssue(field=col, code="missing_column", message=f"檔案缺少 R4 必要欄位：{col}。")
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
        for name in RAW_ORDER:
            src_col = mapped.get(name)
            if src_col is None:
                continue
            col_missing = 0
            for row_idx, val in enumerate(data[src_col].tolist(), start=1):
                parsed = contract.parse_field(name, "" if val is None else val)
                if parsed.error:
                    if len(errors) < 50:
                        errors.append(
                            InputValidationIssue(
                                field=name,
                                code="invalid_value",
                                message=f"第 {row_idx} 列「{contract.field_label(name)}」：{parsed.error}",
                                row=row_idx,
                                value=str(val)[:40],
                            )
                        )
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

    def _normalize_single_record(self, record: dict[str, Any]) -> dict[str, str]:
        unknown = set(record) - set(RAW_ORDER)
        if unknown:
            raise contract.InputError(dict.fromkeys(sorted(unknown), "此欄位不在 R4 原始輸入契約中。"))
        return {name: "" if record.get(name) is None else str(record.get(name)) for name in RAW_ORDER}

    def predict(
        self,
        record: dict[str, Any],
        *,
        row_id: int | str = 0,
        include_explanation: bool = True,
        context: dict[str, Any] | None = None,
    ) -> UnifiedPrediction:
        self.ensure_loaded(context=context)
        _device, env_warnings = self.resolve_execution_device()
        fields = self._normalize_single_record(record)
        # The scoring process validates the exact normalized fields once.

        info = self.get_model_info()
        started = perf_counter()
        with self._lock:
            self._set_status(ModelStatus.PREDICTING)
            try:
                if self._use_external_worker():
                    if self._worker_client is None or not self._worker_client.is_running:
                        raise ModelRuntimeError("外部推論 Worker 未就緒。")
                    resp = self._worker_client.predict(fields, timeout=R4_SINGLE_TIMEOUT)
                    decisions = [_deserialize_worker_decision(d) for d in resp["decisions"]]
                else:
                    if self._local_runtime is None:
                        raise ModelRuntimeError("R4 模型尚未載入記憶體。")
                    decisions = score_r4_records(self._local_runtime, [fields], chunk_size=1)
            finally:
                if self._local_runtime is not None or (self._worker_client is not None and self._worker_client.is_running):
                    self._set_status(ModelStatus.READY)
        elapsed_ms = (perf_counter() - started) * 1000.0
        ctx = context or {}
        return decision_to_unified_prediction(
            decisions[0],
            row_id=row_id,
            model_id=info.model_id,
            model_name=info.name,
            model_version=info.version,
            elapsed_ms=elapsed_ms,
            warnings=env_warnings,
            manual=bool(ctx.get("manual", False)),
            source_label=ctx.get("source_label"),
        )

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
        _device, env_warnings = self.resolve_execution_device()
        if frame.empty:
            raise ModelRuntimeError("預測資料沒有資料列。")

        mapped, missing_req, _ = map_input_columns(R4_INPUT_SCHEMA, list(frame.columns))
        if missing_req:
            raise ModelRuntimeError("預測資料缺少 R4 必要欄位：" + "、".join(missing_req[:10]))

        # Build normalized raw records preserving exact input row order
        records: list[dict[str, str]] = []
        col_lists = {name: frame[mapped[name]].tolist() for name in RAW_ORDER}
        total = len(frame)
        for row_i in range(total):
            if row_i % 128 == 0 and cancel_event and cancel_event.is_set():
                raise PredictionCancelledError("已取消多筆預測。")
            rec = {}
            for name in RAW_ORDER:
                val = col_lists[name][row_i]
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    rec[name] = ""
                else:
                    rec[name] = str(val)
            records.append(rec)

        info = self.get_model_info()
        chunk_size = 64 if self.backend_mode == "real_r4" else 500
        started = perf_counter()

        with self._lock:
            self._set_status(ModelStatus.PREDICTING)
            try:
                if self._use_external_worker():
                    if self._worker_client is None or not self._worker_client.is_running:
                        raise ModelRuntimeError("外部推論 Worker 未就緒。")
                    resp = self._worker_client.predict_batch(
                        records,
                        calibration=(context or {}).get("calibration") is True,
                        chunk_size=chunk_size,
                        on_progress=on_progress,
                        cancel_event=cancel_event,
                    )
                    decisions = [_deserialize_worker_decision(d) for d in resp["decisions"]]
                else:
                    if self._local_runtime is None:
                        raise ModelRuntimeError("R4 模型尚未載入記憶體。")
                    try:
                        decisions = score_r4_records(
                            self._local_runtime,
                            records,
                            calibration=(context or {}).get("calibration") is True,
                            chunk_size=chunk_size,
                            on_progress=on_progress,
                            cancel_event=cancel_event,
                        )
                    except InterruptedError as exc:
                        raise PredictionCancelledError("已取消多筆預測。") from exc
            finally:
                if self._local_runtime is not None or (self._worker_client is not None and self._worker_client.is_running):
                    self._set_status(ModelStatus.READY)

        elapsed_ms = (perf_counter() - started) * 1000.0
        per_row_ms = elapsed_ms / max(1, len(decisions))

        predictions = tuple(
            decision_to_unified_prediction(
                dec,
                row_id=start_row_id + idx,
                model_id=info.model_id,
                model_name=info.name,
                model_version=info.version,
                elapsed_ms=per_row_ms,
                warnings=env_warnings,
            )
            for idx, dec in enumerate(decisions)
        )

        # Compute transparent branch & rescue summary counts
        route_counts: dict[str, int] = {}
        rescue_eligible_count = sum(1 for d in decisions if d.rescue_eligible)
        rescue_triggered_count = sum(1 for d in decisions if d.rescue_triggered)
        lab_plus_count = sum(1 for d in decisions if d.has_lab)
        lab_minus_count = total - lab_plus_count
        for d in decisions:
            route_counts[d.route] = route_counts.get(d.route, 0) + 1

        return BatchPredictionOutcome(
            model_id=info.model_id,
            model_name=info.name,
            model_version=info.version,
            predictions=predictions,
            threshold=None,
            supports_shap=False,
            supports_probability=True,
            multiple_thresholds=True,
            warnings=env_warnings,
            elapsed_ms=elapsed_ms,
            preview_columns=("hage_y", "TRI_triageid", contract.DX),
            metadata={
                "preserveScorePrecision": self.backend_mode == "real_r4",
                "routeCounts": route_counts,
                "labPlusCount": lab_plus_count,
                "labMinusCount": lab_minus_count,
                "rescueEligibleCount": rescue_eligible_count,
                "rescueTriggeredCount": rescue_triggered_count,
                "workerInfo": dict(self._last_worker_info),
            },
        )
