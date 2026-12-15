"""Unified Model Adapter for general tabular models (CatBoost, LightGBM, XGBoost, Logistic, blend & route)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import math
from pathlib import Path
import threading
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from ..revision import verified
from ... import autonomous_training, exploration_features, prepared_training
from ..base import ModelAdapter, ModelRuntimeError, PredictionCancelledError, ProgressCallback
from ..result import (
    BatchPredictionOutcome,
    PredictionExplanation,
    StageDecision,
    StageStatus,
    UnifiedPrediction,
)
from ..schema import (
    INTERFACE_VERSION,
    BundleFormat,
    EnvironmentReport,
    FieldSchema,
    InputSchema,
    InputValidationResult,
    ModelCapabilities,
    ModelMetadata,
    ModelSource,
    ModelStatus,
    ModelType,
    RuntimeRequirement,
    ValidationReport,
)
from ..validation import (
    align_dataframe_to_schema,
    check_runtime_environment,
    merge_adapter_packages,
    read_json_object,
    resolve_manifest_section,
    safe_relative_path,
    validate_against_schema,
    validate_unified_manifest,
)


ENGINE_SUFFIXES: dict[str, str] = {
    "catboost": "cbm",
    "lightgbm": "txt",
    "xgboost": "ubj",
    "logistic": "json",
}

_ENGINE_PACKAGES: dict[str, str] = {
    "catboost": "catboost",
    "lightgbm": "lightgbm",
    "xgboost": "xgboost",
    "logistic": "scipy",
}


def _finite_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _iso_from_timestamp(ts: Any, fallback_path: Path) -> str:
    if isinstance(ts, str) and ts.strip():
        return ts.strip()
    if isinstance(ts, (int, float)) and math.isfinite(ts) and ts > 0:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone().isoformat(timespec="seconds")
    try:
        mtime = fallback_path.stat().st_mtime
        return datetime.fromtimestamp(mtime, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
    except OSError:
        return ""


class TabularModelAdapter(ModelAdapter):
    """Adapter wrapping existing ESUR tabular bundles (manual, autonomous, imported, and v1 unified)."""

    engine_name = "tabular_bundle"
    supports_cpu_fallback = True
    supports_gpu_switching = False

    def __init__(
        self,
        *,
        model_id: str,
        bundle_root: Path,
        source: ModelSource,
        bundle_format: BundleFormat = "legacy_tabular",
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
        self._loaded_bundle: dict[str, Any] | None = None
        self._loaded_models: list[Any] | None = None
        self._bundle_spec_cache: dict[str, Any] | None = None

    def _tabular_dir(self) -> Path:
        if self._bundle_format == "unified_v1" and isinstance(self._manifest, dict):
            weights = self._manifest.get("weights")
            if isinstance(weights, dict) and isinstance(weights.get("bundle"), str):
                return safe_relative_path(self._bundle_root, weights["bundle"]).parent
            if isinstance(weights, str) and weights.strip():
                target = safe_relative_path(self._bundle_root, weights)
                return target.parent if target.suffix.lower() == ".json" else target
            if (self._bundle_root / "bundle" / "bundle.json").is_file():
                return self._bundle_root / "bundle"
        return self._bundle_root

    def _read_bundle_spec(self) -> dict[str, Any]:
        if self._bundle_spec_cache is not None:
            return self._bundle_spec_cache
        spec_path = self._tabular_dir() / "bundle.json"
        if not spec_path.is_file():
            raise ModelRuntimeError("缺少模型套件設定檔 bundle.json。")
        spec = read_json_object(spec_path)
        self._bundle_spec_cache = spec
        return spec

    def _engines_in_bundle(self) -> tuple[str, ...]:
        try:
            spec = self._read_bundle_spec()
            members = spec.get("members") or []
            return tuple(str(m.get("engine", "unknown")) for m in members if isinstance(m, dict))
        except Exception:
            return ()

    def _runtime_requirement(self) -> RuntimeRequirement:
        if self._bundle_format == "unified_v1" and isinstance(self._manifest, dict):
            base = RuntimeRequirement.from_dict(self._manifest.get("runtime"))
        else:
            base = RuntimeRequirement()
        extra_pkgs = tuple(
            pkg
            for engine in self._engines_in_bundle()
            if (pkg := _ENGINE_PACKAGES.get(engine)) is not None
        )
        return replace(
            base,
            python_packages=merge_adapter_packages(base.python_packages, extra_pkgs),
        )

    def get_capabilities(self) -> ModelCapabilities:
        if self._bundle_format == "unified_v1" and isinstance(self._manifest, dict) and "capabilities" in self._manifest:
            return ModelCapabilities.from_dict(self._manifest.get("capabilities"))
        try:
            spec = self._read_bundle_spec()
        except Exception:
            return ModelCapabilities(explanation=True, explanation_kind="decision")
        members = spec.get("members") or []
        action = str(spec.get("action") or ("fit" if len(members) <= 1 else "blend"))
        return ModelCapabilities(
            single_prediction=True,
            batch_prediction=True,
            probability=True,
            explanation=True,
            explanation_kind="decision",
            routing=(action == "route" and len(members) > 1),
            ensemble=(action == "blend" and len(members) > 1),
            multiple_thresholds=False,
        )

    def get_input_schema(self) -> InputSchema:
        if self._bundle_format == "unified_v1" and isinstance(self._manifest, dict):
            raw_schema = resolve_manifest_section(self._bundle_root, self._manifest.get("input_schema"))
            if isinstance(raw_schema, dict) and raw_schema.get("fields"):
                return InputSchema.from_dict(raw_schema)

        spec = self._read_bundle_spec()
        features = list(spec.get("features") or [])
        feature_types = spec.get("feature_types") if isinstance(spec.get("feature_types"), dict) else None
        members = spec.get("members") or []
        fields: list[FieldSchema] = []
        for idx, name in enumerate(features, start=1):
            if feature_types is not None:
                ftype = str(feature_types.get(name, "numeric"))
            else:
                inferred = {
                    "categorical" if f"feature_{idx}" in item.get("categorical", []) else "numeric"
                    for item in members
                    if isinstance(item, dict)
                }
                ftype = next(iter(inferred)) if len(inferred) == 1 else "mixed"
            if ftype not in ("numeric", "categorical", "binary", "mixed", "text"):
                ftype = "text"
            fields.append(
                FieldSchema(
                    name=str(name),
                    display_name=str(name),
                    type=ftype,  # type: ignore[arg-type]
                    required=True,
                    allow_missing=True,
                )
            )
        return InputSchema(fields=tuple(fields), uses_legacy_k4_form=False)

    def get_model_info(self) -> ModelMetadata:
        spec = self._read_bundle_spec()
        members = spec.get("members") or []
        engines = [str(m.get("engine", "model")) for m in members if isinstance(m, dict)]
        action = str(spec.get("action") or ("fit" if len(members) <= 1 else "blend"))
        model_type: ModelType = (
            "routed" if (action == "route" and len(members) > 1)
            else "ensemble" if (action == "blend" and len(members) > 1)
            else "single"
        )

        threshold = _finite_float(spec.get("threshold"))
        thresholds_dict: dict[str, float] = {"default": threshold} if threshold is not None else {}

        metrics: dict[str, Any] | None = None
        protocol = str(self._extra_meta.get("protocol") or "")
        name = str(self._extra_meta.get("name") or "")
        version = str(self._extra_meta.get("version") or "1.0.0")
        created_at = _iso_from_timestamp(self._extra_meta.get("created"), self._tabular_dir() / "bundle.json")
        target_name = ""
        target_desc = ""
        iface_version = INTERFACE_VERSION

        if isinstance(spec.get("mapping"), dict):
            target_name = str(spec["mapping"].get("label") or "")

        if self._bundle_format == "unified_v1" and isinstance(self._manifest, dict):
            name = str(self._manifest.get("name") or name or self._model_id)
            version = str(self._manifest.get("version") or version)
            iface_version = str(self._manifest.get("interface_version") or INTERFACE_VERSION)
            created_at = str(self._manifest.get("created_at") or created_at)
            target = self._manifest.get("target")
            if isinstance(target, dict):
                target_name = str(target.get("name") or target_name)
                target_desc = str(target.get("description") or "")
            raw_metrics = resolve_manifest_section(self._bundle_root, self._manifest.get("metrics"))
            if isinstance(raw_metrics, dict):
                metrics = raw_metrics
                protocol = str(raw_metrics.get("protocol") or raw_metrics.get("metric_source") or protocol)
            raw_thresholds = resolve_manifest_section(self._bundle_root, self._manifest.get("thresholds"))
            if isinstance(raw_thresholds, dict):
                parsed_t = {
                    str(k): float(v)
                    for k, v in raw_thresholds.items()
                    if isinstance(v, (int, float)) and math.isfinite(v)
                }
                if parsed_t:
                    thresholds_dict = parsed_t
                    if threshold is None:
                        threshold = next(iter(parsed_t.values()))
        else:
            holdout = self._extra_meta.get("holdout")
            if isinstance(holdout, dict):
                metrics = holdout

        if not name:
            algos = "＋".join(engines) if engines else "tabular"
            if self._model_id.startswith("autonomous-"):
                name = f"{algos} · {self._model_id[11:19]}"
            else:
                name = f"{algos} · {self._model_id[:12]}"

        if not protocol:
            if self._source == ModelSource.MANUAL_TRAINING:
                protocol = "手動訓練 · 病患分組保留集"
            elif self._source == ModelSource.AUTONOMOUS_TRAINING:
                protocol = "病患分組保留集（重複評估）" if self._extra_meta.get("holdout_reused") else "病患分組保留集"
            else:
                protocol = "已匯入模型套件"

        return ModelMetadata(
            model_id=self._model_id,
            name=name,
            version=version,
            source=self._source,
            model_type=model_type,
            engine="tabular_bundle" if len(engines) != 1 else f"tabular:{engines[0]}",
            bundle_format=self._bundle_format,
            task="binary_classification",
            target_name=target_name,
            target_description=target_desc,
            created_at=created_at,
            feature_count=len(spec.get("features") or []),
            threshold=threshold,
            thresholds=thresholds_dict,
            protocol=protocol,
            f1=_finite_float(metrics.get("f1")) if isinstance(metrics, dict) else None,
            ap=_finite_float(metrics.get("ap")) if isinstance(metrics, dict) else None,
            precision=_finite_float(metrics.get("precision")) if isinstance(metrics, dict) else None,
            recall=_finite_float(metrics.get("recall")) if isinstance(metrics, dict) else None,
            metrics=metrics,
            is_default=self._is_default,
            demo=False,
            deletable=self._deletable,
            interface_version=iface_version,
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
        verified_hashes = 0
        iface_version = INTERFACE_VERSION
        if self._bundle_format == "unified_v1":
            report, _ = validate_unified_manifest(self._bundle_root)
            if not report.valid:
                return report
            verified_hashes = report.verified_hashes
            iface_version = report.interface_version

        tabular_dir = self._tabular_dir()
        bundle_path = tabular_dir / "bundle.json"
        if not bundle_path.is_file():
            return ValidationReport(
                valid=False,
                status=ModelStatus.MISSING_FILES,
                bundle_format=self._bundle_format,
                interface_version=iface_version,
                missing_files=("bundle.json",),
                errors=("缺少模型套件設定檔 bundle.json。",),
            )
        try:
            spec = read_json_object(bundle_path)
        except ValueError as exc:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format=self._bundle_format,
                interface_version=iface_version,
                errors=(str(exc),),
            )

        members = spec.get("members")
        features = spec.get("features")
        threshold = spec.get("threshold")
        if not isinstance(members, list) or not members or not isinstance(features, list) or not features:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format=self._bundle_format,
                interface_version=iface_version,
                errors=("模型套件 bundle.json 缺少有效的特徵清單或成員模型設定。",),
            )
        if type(threshold) not in (int, float) or not math.isfinite(threshold):
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format=self._bundle_format,
                interface_version=iface_version,
                errors=("模型套件 bundle.json 缺少有效的分類門檻。",),
            )

        missing: list[str] = []
        errors: list[str] = []
        for idx, member in enumerate(members):
            engine = member.get("engine") if isinstance(member, dict) else None
            suffix = ENGINE_SUFFIXES.get(str(engine))
            if not suffix:
                errors.append(f"不支援的表格模型引擎：{engine}。")
                continue
            model_file = tabular_dir / f"model-{idx}.{suffix}"
            if not model_file.is_file():
                missing.append(model_file.name)
        if missing:
            return ValidationReport(
                valid=False,
                status=ModelStatus.MISSING_FILES,
                bundle_format=self._bundle_format,
                interface_version=iface_version,
                missing_files=tuple(missing),
                errors=(f"缺少模型權重檔：{'、'.join(missing)}。", *errors),
            )
        if errors:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format=self._bundle_format,
                interface_version=iface_version,
                errors=tuple(errors),
            )
        self._bundle_spec_cache = spec
        return ValidationReport(
            valid=True,
            status=ModelStatus.READY,
            bundle_format=self._bundle_format,
            interface_version=iface_version,
            verified_hashes=verified_hashes,
        )

    def load_model(self) -> None:
        with self._lock:
            bundle, models = autonomous_training._load_bundle_models(self._tabular_dir(), use_cache=True)
            self._loaded_bundle = bundle
            self._loaded_models = models
            self._bundle_spec_cache = bundle

    def unload_model(self) -> None:
        with self._lock:
            self._loaded_bundle = None
            self._loaded_models = None
            self._set_status(ModelStatus.UNLOADED)

    def validate_input(
        self,
        data: dict[str, Any] | pd.DataFrame,
        *,
        strict: bool = False,
    ) -> InputValidationResult:
        schema = self.get_input_schema()
        return validate_against_schema(
            schema,
            data,
            strict_options=strict,
            allow_missing_keys_in_dict=True,
        )

    def _score_members(self, aligned: pd.DataFrame, *, device: str = "cpu") -> tuple[list[np.ndarray], np.ndarray]:
        """Compute per-member probabilities and combined score reusing existing preprocessing & combine rules."""
        if device != "cpu":
            raise ModelRuntimeError("一般表格模型適配器僅支援 CPU 推論，禁止以未支援裝置執行。")
        assert self._loaded_bundle is not None and self._loaded_models is not None
        bundle = self._loaded_bundle
        models = self._loaded_models
        features = tuple(bundle["features"])
        raw = aligned.loc[:, list(features)].fillna("").astype(str).apply(lambda col: col.str.strip())

        member_scores: list[np.ndarray] = []
        for member, model in zip(bundle["members"], models, strict=True):
            choices = {
                name: "categorical" if f"feature_{i}" in member["categorical"] else "numeric"
                for i, name in enumerate(features, 1)
            }
            view, _ = prepared_training.feature_view(
                SimpleNamespace(frame=raw, categorical=()),
                features,
                np.arange(len(raw)),
                np.empty(0, dtype=int),
                choices,
            )
            view = exploration_features.apply_transform(view, member["categorical"], member.get("transform"))
            if member["engine"] == "catboost":
                member_scores.append(np.asarray(model.predict_proba(view, task_type="CPU")[:, 1], dtype=float))
            elif member["engine"] == "logistic":
                from scipy.special import expit

                design, _ = exploration_features.logistic_design(
                    view,
                    [name for name in member["categorical"] if name in view],
                    member["linear"],
                )
                coef, intercept = model
                member_scores.append(np.asarray(expit(design @ coef + intercept), dtype=float))
            else:
                for name, levels in member["vocabulary"].items():
                    view[name] = pd.Categorical(view[name], categories=levels)
                if member["engine"] == "xgboost":
                    member_scores.append(np.asarray(model.predict_proba(view)[:, 1], dtype=float))
                else:
                    member_scores.append(np.asarray(model.predict(view), dtype=float))

        combined = np.asarray(
            exploration_features.combine(member_scores, bundle.get("action", "blend"), raw),
            dtype=float,
        )
        return member_scores, combined

    def _build_predictions(
        self,
        aligned: pd.DataFrame,
        member_scores: list[np.ndarray],
        combined: np.ndarray,
        *,
        row_ids: list[int | str],
        elapsed_ms_total: float,
        manual: bool = False,
        source_label: str | None = None,
        warnings: tuple[str, ...] = (),
    ) -> list[UnifiedPrediction]:
        assert self._loaded_bundle is not None
        bundle = self._loaded_bundle
        info = self.get_model_info()
        features = list(bundle["features"])
        engines = tuple(str(member["engine"]) for member in bundle["members"])
        method = "single" if len(engines) == 1 else str(bundle.get("action", "blend"))
        branches = (
            exploration_features.missing_route(aligned.loc[:, features])
            if method == "route"
            else [None] * len(aligned)
        )
        threshold = float(bundle["threshold"])
        per_row_ms = elapsed_ms_total / max(1, len(aligned))

        results: list[UnifiedPrediction] = []
        for idx in range(len(aligned)):
            score = float(combined[idx])
            pred = 1 if score >= threshold else 0
            delta = score - threshold
            branch_flag = branches[idx]
            branch_label = None if branch_flag is None else ("missing" if branch_flag else "complete")
            route = branch_label or method

            stages: list[StageDecision] = []
            selected_engines: tuple[str, ...]
            route_label: str
            final_stage: str
            decision_reason: str

            if method == "route" and len(engines) >= 2:
                chosen_idx = 1 if branch_flag else 0
                chosen_engine = engines[chosen_idx]
                selected_engines = (chosen_engine,)
                route_label = "缺失資料分支" if branch_flag else "完整資料分支"
                final_stage = f"{route_label}（{chosen_engine}）"
                for m_idx, eng in enumerate(engines):
                    m_score = float(member_scores[m_idx][idx])
                    branch_name = "complete" if m_idx == 0 else "missing" if m_idx == 1 else f"branch_{m_idx}"
                    active_branch = m_idx == chosen_idx
                    stages.append(
                        StageDecision(
                            stage_id=f"branch_{m_idx}",
                            name=f"{'完整資料分支' if m_idx == 0 else '缺失資料分支'} · {eng}",
                            status=StageStatus.EXECUTED if active_branch else StageStatus.SKIPPED,
                            route=branch_name,
                            score=m_score if active_branch else None,
                            score_type="probability" if active_branch else None,
                            threshold=threshold if active_branch else None,
                            prediction=(1 if m_score >= threshold else 0) if active_branch else None,
                            selected_engine=eng,
                            reason="採用此分支進行判定" if active_branch else "此筆資料未走此分支",
                        )
                    )
                decision_reason = (
                    f"依資料完整性分流至「{route_label}」（{chosen_engine}），"
                    f"機率分數 {score:.6f} {'達到' if pred == 1 else '低於'}門檻 {threshold:.6f}"
                    f"（差值 {delta:+.4f}），判定為{'陽性' if pred == 1 else '陰性'}。"
                )
            elif method == "blend" and len(engines) > 1:
                selected_engines = engines
                route_label = f"多模型融合（{len(engines)} 個成員）"
                final_stage = "等權融合輸出"
                weight = 1.0 / len(engines)
                for m_idx, eng in enumerate(engines):
                    m_score = float(member_scores[m_idx][idx])
                    stages.append(
                        StageDecision(
                            stage_id=f"member_{m_idx}",
                            name=f"成員 {m_idx + 1} · {eng}",
                            status=StageStatus.EXECUTED,
                            route="blend",
                            score=m_score,
                            score_type="probability",
                            threshold=threshold,
                            prediction=1 if m_score >= threshold else 0,
                            selected_engine=eng,
                            weight=weight,
                            note=f"權重 {weight * 100:.1f}%",
                        )
                    )
                decision_reason = (
                    f"由 {' + '.join(engines)} 等權融合輸出機率分數 {score:.6f}，"
                    f"{'達到' if pred == 1 else '低於'}門檻 {threshold:.6f}"
                    f"（差值 {delta:+.4f}），判定為{'陽性' if pred == 1 else '陰性'}。"
                )
            else:
                selected_engines = engines[:1]
                eng = engines[0] if engines else "tabular"
                route_label = f"單一表格模型（{eng}）"
                final_stage = eng
                decision_reason = (
                    f"模型（{eng}）機率分數 {score:.6f} "
                    f"{'達到' if pred == 1 else '低於'}門檻 {threshold:.6f}"
                    f"（差值 {delta:+.4f}），判定為{'陽性' if pred == 1 else '陰性'}。"
                )

            expl = PredictionExplanation(
                kind="decision",
                summary=decision_reason,
                method=method,
                branch=branch_label,
                engines=selected_engines,
            )
            results.append(
                UnifiedPrediction(
                    row_id=row_ids[idx],
                    model_id=info.model_id,
                    model_name=info.name,
                    model_version=info.version,
                    prediction=pred,
                    score=score,
                    score_type="probability",
                    threshold=threshold,
                    route=route,
                    route_label=route_label,
                    decision_method=method,
                    decision_reason=decision_reason,
                    final_stage=final_stage,
                    selected_engines=selected_engines,
                    stages=tuple(stages),
                    explanation=expl,
                    warnings=warnings,
                    elapsed_ms=per_row_ms,
                    manual=manual,
                    source_label=source_label,
                )
            )
        return results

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
            raise ModelRuntimeError("一般表格模型適配器僅支援 CPU 推論，禁止以未支援裝置執行。")
        schema = self.get_input_schema()
        unknown = set(record) - set(schema.field_names)
        # Allow aliases if supplied
        alias_map = {alias: field.name for field in schema.fields for alias in field.aliases}
        normalized: dict[str, str] = {}
        for key, value in record.items():
            target = key if key in schema.field_names else alias_map.get(key)
            if target is None:
                raise ModelRuntimeError("手動輸入含選定模型未定義的欄位。")
            if value is None:
                normalized[target] = ""
            elif isinstance(value, str):
                normalized[target] = value
            else:
                normalized[target] = str(value)
        frame = pd.DataFrame([{name: normalized.get(name, "") for name in schema.field_names}], columns=list(schema.field_names))
        validation = self.validate_input(normalized)
        if not validation.ok:
            raise ModelRuntimeError(validation.errors[0].message)

        started = perf_counter()
        with self._lock:
            self._set_status(ModelStatus.PREDICTING)
            try:
                member_scores, combined = self._score_members(frame, device=device)
            finally:
                if self._loaded_models is not None:
                    self._set_status(ModelStatus.READY)
        elapsed_ms = (perf_counter() - started) * 1000.0
        manual = bool((context or {}).get("manual", False))
        source_label = (context or {}).get("source_label")
        return self._build_predictions(
            frame,
            member_scores,
            combined,
            row_ids=[row_id],
            elapsed_ms_total=elapsed_ms,
            manual=manual,
            source_label=source_label,
            warnings=env_warnings,
        )[0]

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
            raise ModelRuntimeError("一般表格模型適配器僅支援 CPU 推論，禁止以未支援裝置執行。")
        if frame.empty:
            raise ModelRuntimeError("預測資料沒有資料列。")
        schema = self.get_input_schema()
        aligned = align_dataframe_to_schema(schema, frame)

        info = self.get_model_info()
        total = len(aligned)
        chunk_size = 1000
        started = perf_counter()
        all_preds: list[UnifiedPrediction] = []

        with self._lock:
            self._set_status(ModelStatus.PREDICTING)
            try:
                for offset in range(0, total, chunk_size):
                    if cancel_event is not None and cancel_event.is_set():
                        raise PredictionCancelledError("已取消多筆預測。")
                    end = min(offset + chunk_size, total)
                    chunk = aligned.iloc[offset:end].reset_index(drop=True)
                    chunk_start = perf_counter()
                    member_scores, combined = self._score_members(chunk, device=device)
                    chunk_ms = (perf_counter() - chunk_start) * 1000.0
                    row_ids = list(range(start_row_id + offset, start_row_id + end))
                    all_preds.extend(
                        self._build_predictions(
                            chunk,
                            member_scores,
                            combined,
                            row_ids=row_ids,
                            elapsed_ms_total=chunk_ms,
                            warnings=env_warnings,
                        )
                    )
                    if on_progress is not None:
                        on_progress(end, total)
            finally:
                if self._loaded_models is not None:
                    self._set_status(ModelStatus.READY)

        elapsed_ms = (perf_counter() - started) * 1000.0
        return BatchPredictionOutcome(
            model_id=info.model_id,
            model_name=info.name,
            model_version=info.version,
            predictions=tuple(all_preds),
            threshold=info.threshold,
            supports_shap=False,
            supports_probability=True,
            multiple_thresholds=False,
            warnings=env_warnings,
            elapsed_ms=elapsed_ms,
            preview_columns=schema.field_names[:4],
        )
