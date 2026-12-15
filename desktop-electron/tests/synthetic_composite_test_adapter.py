"""Test-only synthetic composite model adapters (NEVER shipped in release or user builds).

Covers:
- Single-stage, multi-stage (2+ stages with EXECUTED / SKIPPED / NOT_TRIGGERED)
- Conditional routing (LAB_MINUS, LAB_PLUS_L2, LAB_PLUS_RESCUE, SAFETY_VETO)
- Distinct thresholds per route, no-threshold models, no-probability models, classification-only models
- 3+ member weighted (non-equal) ensembles
- Adapter-owned final classification that intentionally differs from `score >= threshold`
- Context-required verification
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from esur_desktop.model_runtime import (
    INTERFACE_VERSION,
    UNIFIED_MANIFEST_NAME,
    BatchPredictionOutcome,
    ContextCheckResult,
    ContextStatus,
    EngineRegistry,
    EnvironmentReport,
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
    StageStatus,
    UnifiedPrediction,
    ValidationReport,
    check_runtime_environment,
    sha256_file,
    validate_against_schema,
    validate_unified_manifest,
)


SYNTHETIC_COMPOSITE_ENGINE = "synthetic_composite_test_engine"


class SyntheticCompositeAdapter(ModelAdapter):
    """Test-only multi-mode synthetic adapter exercising every unified interface capability."""

    engine_name = SYNTHETIC_COMPOSITE_ENGINE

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
        self._manifest = manifest or json.loads(
            (self._bundle_root / UNIFIED_MANIFEST_NAME).read_text(encoding="utf-8")
        )
        self._is_default = is_default
        self._deletable = deletable
        self._cfg: dict[str, Any] | None = None

    def _runtime_req(self) -> RuntimeRequirement:
        return RuntimeRequirement.from_dict(self._manifest.get("runtime"))

    def _read_weights(self) -> dict[str, Any]:
        weights = self._manifest.get("weights") or ["weights.json"]
        rel = weights[0] if isinstance(weights, list) else str(weights)
        return json.loads((self._bundle_root / rel).read_text(encoding="utf-8"))

    def _read_thresholds(self) -> dict[str, float]:
        ref = self._manifest.get("thresholds")
        if not ref:
            return {}
        data = ref if isinstance(ref, dict) else json.loads((self._bundle_root / ref).read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))}

    def get_model_info(self) -> ModelMetadata:
        thresholds = self._read_thresholds()
        schema = self.get_input_schema()
        caps = self.get_capabilities()
        default_threshold: float | None = None
        if not caps.multiple_thresholds and thresholds:
            default_threshold = next(iter(thresholds.values()))
        elif caps.multiple_thresholds and thresholds:
            default_threshold = thresholds.get("lab_plus_l2") or next(iter(thresholds.values()))

        metrics_ref = self._manifest.get("metrics")
        metrics = None
        if isinstance(metrics_ref, str) and (self._bundle_root / metrics_ref).is_file():
            metrics = json.loads((self._bundle_root / metrics_ref).read_text(encoding="utf-8"))

        return ModelMetadata(
            model_id=self._model_id,
            name=str(self._manifest["name"]),
            version=str(self._manifest["version"]),
            source=self._source,
            model_type=str(self._manifest.get("model_type") or "composite"),  # type: ignore[arg-type]
            engine=self.engine_name,
            bundle_format="unified_v1",
            target_name=str((self._manifest.get("target") or {}).get("name") or "OPwithin72hr"),
            target_description=str((self._manifest.get("target") or {}).get("description") or ""),
            feature_count=len(schema.fields),
            threshold=default_threshold,
            thresholds=thresholds,
            protocol=str((metrics or {}).get("protocol") or "人工複合測試適配器"),
            f1=float(metrics["f1"]) if isinstance(metrics, dict) and isinstance(metrics.get("f1"), (int, float)) else None,
            ap=float(metrics["ap"]) if isinstance(metrics, dict) and isinstance(metrics.get("ap"), (int, float)) else None,
            metrics=metrics,
            is_default=self._is_default,
            deletable=self._deletable,
            capabilities=caps,
            runtime=self._runtime_req(),
            bundle_path=str(self._bundle_root),
        )

    def get_input_schema(self) -> InputSchema:
        ref = self._manifest["input_schema"]
        raw = ref if isinstance(ref, dict) else json.loads((self._bundle_root / ref).read_text(encoding="utf-8"))
        return InputSchema.from_dict(raw)

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities.from_dict(self._manifest.get("capabilities"))

    def check_context(self, context: dict[str, Any] | None = None) -> ContextCheckResult:
        req = self._runtime_req()
        if not req.context_required:
            return ContextCheckResult(status=ContextStatus.NOT_REQUIRED, ready=True, detail="不需要額外推論上下文。")
        # Context may be supplied via explicit predict(..., context=...) OR a local context file in bundle
        ctx_file = self._bundle_root / "context.json"
        if context and "reference_stats" in context:
            stats = context["reference_stats"]
            if isinstance(stats, dict) and stats.get("version") == "1.0":
                return ContextCheckResult(status=ContextStatus.READY, ready=True, detail="推論上下文已驗證就緒。", required_keys=("reference_stats",))
            return ContextCheckResult(status=ContextStatus.INVALID, ready=False, detail="推論上下文版本不相容（需要 1.0）。", required_keys=("reference_stats",))
        if ctx_file.is_file():
            try:
                loaded = json.loads(ctx_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("version") == "1.0":
                    return ContextCheckResult(status=ContextStatus.READY, ready=True, detail="本機上下文資料已驗證就緒。", required_keys=("reference_stats",))
                return ContextCheckResult(status=ContextStatus.INVALID, ready=False, detail="本機上下文資料格式不相容。", required_keys=("reference_stats",))
            except Exception:
                return ContextCheckResult(status=ContextStatus.INVALID, ready=False, detail="無法解析本機上下文資料。", required_keys=("reference_stats",))
        return ContextCheckResult(
            status=ContextStatus.MISSING,
            ready=False,
            detail="缺少必要推論上下文（reference_stats），禁止執行預測。",
            required_keys=("reference_stats",),
        )

    def check_environment(self) -> EnvironmentReport:
        return check_runtime_environment(self._runtime_req(), context_check=self.check_context())

    def validate_bundle(self) -> ValidationReport:
        report, _ = validate_unified_manifest(self._bundle_root)
        return report

    def load_model(self) -> None:
        self._cfg = {
            "thresholds": self._read_thresholds(),
            "weights": self._read_weights(),
        }

    def unload_model(self) -> None:
        self._cfg = None
        self._set_status(ModelStatus.UNLOADED)

    def validate_input(self, data: dict[str, Any] | pd.DataFrame, *, strict: bool = False):
        return validate_against_schema(self.get_input_schema(), data, strict_options=strict)

    def _score_row(self, row: dict[str, Any], row_id: int | str, manual: bool = False) -> UnifiedPrediction:
        assert self._cfg is not None
        cfg = self._cfg["weights"]
        thr = self._cfg["thresholds"]
        mode = str(cfg.get("mode") or "composite_routed")
        name = str(self._manifest["name"])
        version = str(self._manifest["version"])

        age = float(str(row.get("age_years", "40")).strip() or "40")
        wbc_raw = str(row.get("lab_wbc", "")).strip()
        dx = str(row.get("dx_block", "")).strip().upper()

        # Mode 1: Classification-only (no score, no threshold, no probability)
        if mode == "classification_only":
            pred = 1 if (dx == "K35" or age >= 65) else 0
            reason = (
                "依臨床規則（主診斷 K35 或年齡 ≥ 65 歲）直接判定為陽性（本模型不輸出機率分數與門檻）。"
                if pred == 1
                else "未符合臨床高風險規則，直接判定為陰性（本模型不輸出機率分數與門檻）。"
            )
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=name,
                model_version=version,
                prediction=pred,
                score=None,
                score_type="none",
                threshold=None,
                route="RULE_ONLY",
                route_label="規則分類",
                decision_method="rule",
                decision_reason=reason,
                final_stage="臨床規則判定",
                selected_engines=("rule_classifier",),
                stages=(StageDecision(
                    stage_id="rule",
                    name="臨床規則引擎",
                    status=StageStatus.EXECUTED,
                    prediction=pred,
                    selected_engine="rule_classifier",
                    reason=reason,
                ),),
                explanation=PredictionExplanation(kind="none"),
                manual=manual,
            )

        # Mode 2: Risk score without threshold (no probability, no threshold)
        if mode == "risk_score_no_threshold":
            risk = round(age * 0.8 + (float(wbc_raw) * 2.5 if wbc_raw else 0.0), 4)
            pred = 1 if risk >= 60.0 else 0
            reason = f"風險評分為 {risk:.2f}（非機率值，未設定單一機率門檻），依內建風險分層判定為{'陽性' if pred == 1 else '陰性'}。"
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=name,
                model_version=version,
                prediction=pred,
                score=risk,
                score_type="risk_score",
                threshold=None,
                route="RISK_STRATA",
                route_label="風險分層",
                decision_method="risk_scoring",
                decision_reason=reason,
                final_stage="風險評分引擎",
                selected_engines=("risk_scorer",),
                explanation=PredictionExplanation(kind="decision", summary=reason, method="risk_scoring", engines=("risk_scorer",)),
                manual=manual,
            )

        # Mode 3: 3+ base models weighted (non-equal) ensemble
        if mode == "weighted_ensemble_3":
            member_weights = cfg.get("member_weights", {"catboost_a": 0.5, "lightgbm_b": 0.3, "logistic_c": 0.2})
            wbc = float(wbc_raw) if wbc_raw else 8.0
            s1 = min(0.99, max(0.01, age / 100.0))
            s2 = min(0.99, max(0.01, wbc / 25.0))
            s3 = 0.80 if dx == "K35" else 0.20
            scores_map = {"catboost_a": s1, "lightgbm_b": s2, "logistic_c": s3}
            t_ens = float(thr.get("ensemble", 0.50))
            blended = sum(scores_map[k] * float(w) for k, w in member_weights.items())
            pred = 1 if blended >= t_ens else 0
            stages = tuple(
                StageDecision(
                    stage_id=f"m_{k}",
                    name=f"基礎模型 {k}",
                    status=StageStatus.EXECUTED,
                    route="WEIGHTED_ENSEMBLE",
                    score=scores_map[k],
                    score_type="probability",
                    threshold=t_ens,
                    prediction=1 if scores_map[k] >= t_ens else 0,
                    selected_engine=k,
                    weight=float(w),
                    reason=f"加權貢獻 {scores_map[k] * float(w):.4f}",
                )
                for k, w in member_weights.items()
            )
            weights_desc = "、".join(f"{k} ({float(w) * 100:.0f}%)" for k, w in member_weights.items())
            reason = (
                f"三模型非等權融合（{weights_desc}）加權分數為 {blended:.6f}，"
                f"{'達到' if pred == 1 else '低於'}門檻 {t_ens:.6f}，判定為{'陽性' if pred == 1 else '陰性'}。"
            )
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=name,
                model_version=version,
                prediction=pred,
                score=blended,
                score_type="probability",
                threshold=t_ens,
                route="WEIGHTED_ENSEMBLE",
                route_label="三模型加權融合",
                decision_method="weighted_ensemble",
                decision_reason=reason,
                final_stage="加權融合輸出",
                selected_engines=tuple(member_weights.keys()),
                stages=stages,
                explanation=PredictionExplanation(kind="decision", summary=reason, method="weighted_ensemble", engines=tuple(member_weights.keys())),
                manual=manual,
            )

        # Mode 4: Single-stage simple model
        if mode == "single_stage":
            t_single = float(thr.get("default", 0.5))
            score = min(0.99, max(0.01, age / 100.0))
            pred = 1 if score >= t_single else 0
            reason = f"單階段模型分數 {score:.6f} {'達到' if pred == 1 else '低於'}門檻 {t_single:.6f}，判定為{'陽性' if pred == 1 else '陰性'}。"
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=name,
                model_version=version,
                prediction=pred,
                score=score,
                score_type="probability",
                threshold=t_single,
                route="SINGLE",
                route_label="單一階段",
                decision_method="single",
                decision_reason=reason,
                final_stage="單階段基礎模型",
                selected_engines=("single_base",),
                stages=(StageDecision(
                    stage_id="stage_1",
                    name="單階段基礎模型",
                    status=StageStatus.EXECUTED,
                    score=score,
                    score_type="probability",
                    threshold=t_single,
                    prediction=pred,
                    selected_engine="single_base",
                ),),
                explanation=PredictionExplanation(kind="decision", summary=reason, method="single", engines=("single_base",)),
                manual=manual,
            )

        # Mode 5 (default): Full multi-stage composite routed model with:
        # - LAB_MINUS route (threshold = lab_minus, e.g. 0.45)
        # - LAB_PLUS_L2 route (threshold = lab_plus_l2, e.g. 0.50)
        # - LAB_PLUS_RESCUE route (Stage 1 score = 0.32 < 0.50, Stage 2 rescue => prediction = 1,
        #   preserving Stage 1 score = 0.32 and threshold = 0.50 to prove adapter-owned override!)
        # - SAFETY_VETO route (Stage 1 score = 0.80 >= 0.50, Stage 2 veto => prediction = 0,
        #   preserving score = 0.80 and threshold = 0.50 to prove reverse adapter-owned override!)
        if dx == "RESCUE_CASE":
            t_l2 = float(thr.get("lab_plus_l2", 0.50))
            t_rescue = float(thr.get("rescue", 0.60))
            s_l2 = 0.32
            s_rescue = 0.72
            reason = (
                "第一階段 L2 融合模型分數 0.3200 未達門檻 0.5000（陰性），"
                "但第二階段 Rescue 分數 0.7200 達到救援門檻 0.6000，依第二階段結果判定為陽性。"
            )
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=name,
                model_version=version,
                prediction=1,
                score=s_l2,  # Intentionally keep Stage-1 score (0.32 < 0.50) while final prediction = 1!
                score_type="probability",
                threshold=t_l2,
                route="LAB_PLUS_RESCUE",
                route_label="LAB+ 第二階段救援",
                decision_method="multi_stage_rescue",
                decision_reason=reason,
                final_stage="Stage 2 Rescue",
                selected_engines=("synthetic_l2_blend", "synthetic_rescue"),
                stages=(
                    StageDecision(
                        stage_id="l2",
                        name="L2 融合模型",
                        status=StageStatus.EXECUTED,
                        route="LAB_PLUS",
                        score=s_l2,
                        score_type="probability",
                        threshold=t_l2,
                        prediction=0,
                        selected_engine="synthetic_l2_blend",
                        reason="未達 L2 門檻，進入第二階段救援判定",
                    ),
                    StageDecision(
                        stage_id="rescue",
                        name="Stage 2 Rescue",
                        status=StageStatus.EXECUTED,
                        route="LAB_PLUS_RESCUE",
                        score=s_rescue,
                        score_type="rescue_score",
                        threshold=t_rescue,
                        prediction=1,
                        selected_engine="synthetic_rescue",
                        reason="達救援門檻，覆寫為陽性",
                    ),
                ),
                explanation=PredictionExplanation(kind="decision", summary=reason, method="multi_stage_rescue", branch="LAB_PLUS_RESCUE", engines=("synthetic_l2_blend", "synthetic_rescue")),
                manual=manual,
            )

        if dx == "VETO_CASE":
            t_l2 = float(thr.get("lab_plus_l2", 0.50))
            s_l2 = 0.80
            reason = (
                "第一階段 L2 分數 0.8000 雖高於門檻 0.5000，但第二階段排除規則（Safety Veto）成立，"
                "依第二階段結果覆寫判定為陰性。"
            )
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=name,
                model_version=version,
                prediction=0,
                score=s_l2,  # Intentionally keep score = 0.80 > 0.50 while final prediction = 0!
                score_type="probability",
                threshold=t_l2,
                route="SAFETY_VETO",
                route_label="安全排除覆寫",
                decision_method="multi_stage_veto",
                decision_reason=reason,
                final_stage="Stage 2 Safety Veto",
                selected_engines=("synthetic_l2_blend", "synthetic_veto_rule"),
                stages=(
                    StageDecision(
                        stage_id="l2",
                        name="L2 融合模型",
                        status=StageStatus.EXECUTED,
                        route="LAB_PLUS",
                        score=s_l2,
                        score_type="probability",
                        threshold=t_l2,
                        prediction=1,
                        selected_engine="synthetic_l2_blend",
                        reason="達第一階段門檻，進入第二階段排除確認",
                    ),
                    StageDecision(
                        stage_id="veto",
                        name="Stage 2 Safety Veto",
                        status=StageStatus.EXECUTED,
                        route="SAFETY_VETO",
                        score=0.10,
                        score_type="risk_score",
                        threshold=0.50,
                        prediction=0,
                        selected_engine="synthetic_veto_rule",
                        reason="排除條件成立，覆寫為陰性",
                    ),
                ),
                explanation=PredictionExplanation(kind="decision", summary=reason, method="multi_stage_veto", branch="SAFETY_VETO", engines=("synthetic_l2_blend", "synthetic_veto_rule")),
                manual=manual,
            )

        if not wbc_raw:
            t_minus = float(thr.get("lab_minus", 0.45))
            score = min(0.99, max(0.01, age / 120.0))
            pred = 1 if score >= t_minus else 0
            reason = (
                f"缺少檢驗值，分流至 LAB− 分支（門檻 {t_minus:.4f}），"
                f"機率分數 {score:.4f} {'達到' if pred == 1 else '低於'}門檻，判定為{'陽性' if pred == 1 else '陰性'}。"
            )
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=name,
                model_version=version,
                prediction=pred,
                score=score,
                score_type="probability",
                threshold=t_minus,
                route="LAB_MINUS",
                route_label="LAB− 分支",
                decision_method="route",
                decision_reason=reason,
                final_stage="LAB− 基礎模型",
                selected_engines=("synthetic_lab_minus",),
                stages=(
                    StageDecision(
                        stage_id="lab_minus",
                        name="LAB− 基礎模型",
                        status=StageStatus.EXECUTED,
                        route="LAB_MINUS",
                        score=score,
                        score_type="probability",
                        threshold=t_minus,
                        prediction=pred,
                        selected_engine="synthetic_lab_minus",
                        reason="無檢驗值，採用 LAB− 分支",
                    ),
                    StageDecision(
                        stage_id="rescue",
                        name="Stage 2 Rescue",
                        status=StageStatus.NOT_APPLICABLE,
                        route="LAB_PLUS_RESCUE",
                        reason="LAB− 分支不適用第二階段救援",
                    ),
                ),
                explanation=PredictionExplanation(kind="decision", summary=reason, method="route", branch="LAB_MINUS", engines=("synthetic_lab_minus",)),
                manual=manual,
            )

        # LAB+ path
        wbc = float(wbc_raw)
        t_l2 = float(thr.get("lab_plus_l2", 0.50))
        l2_score = min(0.99, max(0.01, 0.25 + (wbc - 5.0) * 0.02))
        l2_pred = 1 if l2_score >= t_l2 else 0
        if l2_pred == 1:
            reason = (
                f"具備檢驗值分流至 LAB+，第一階段 L2 分數 {l2_score:.4f} 達到門檻 {t_l2:.4f}，"
                "無須觸發第二階段救援，直接判定為陽性。"
            )
            return UnifiedPrediction(
                row_id=row_id,
                model_id=self._model_id,
                model_name=name,
                model_version=version,
                prediction=1,
                score=l2_score,
                score_type="probability",
                threshold=t_l2,
                route="LAB_PLUS_L2",
                route_label="LAB+ L2 融合",
                decision_method="multi_stage_l2",
                decision_reason=reason,
                final_stage="L2 融合模型",
                selected_engines=("synthetic_l2_blend",),
                stages=(
                    StageDecision(
                        stage_id="l2",
                        name="L2 融合模型",
                        status=StageStatus.EXECUTED,
                        route="LAB_PLUS",
                        score=l2_score,
                        score_type="probability",
                        threshold=t_l2,
                        prediction=1,
                        selected_engine="synthetic_l2_blend",
                        reason="第一階段已達門檻",
                    ),
                    StageDecision(
                        stage_id="rescue",
                        name="Stage 2 Rescue",
                        status=StageStatus.NOT_TRIGGERED,
                        route="LAB_PLUS_RESCUE",
                        reason="第一階段已為陽性，未觸發救援",
                    ),
                ),
                explanation=PredictionExplanation(kind="decision", summary=reason, method="multi_stage_l2", branch="LAB_PLUS_L2", engines=("synthetic_l2_blend",)),
                manual=manual,
            )

        # Stage 2 rescue check on L2-negative
        t_rescue = float(thr.get("rescue", 0.60))
        rescue_score = 0.72 if dx == "K35" else 0.18
        rescue_pred = 1 if rescue_score >= t_rescue else 0
        if rescue_pred == 1:
            reason = (
                f"第一階段 L2 分數 {l2_score:.4f} 未達門檻 {t_l2:.4f}，第二階段 Rescue 分數 {rescue_score:.4f} "
                f"達到救援門檻 {t_rescue:.4f}，最終依第二階段判定為陽性。"
            )
            final_route = "LAB_PLUS_RESCUE"
            final_route_label = "LAB+ 第二階段救援"
            final_stage = "Stage 2 Rescue"
            final_score = rescue_score
            final_score_type = "rescue_score"
            final_thr = t_rescue
        else:
            reason = (
                f"第一階段 L2 分數 {l2_score:.4f} 未達門檻 {t_l2:.4f}，第二階段 Rescue 分數 {rescue_score:.4f} "
                f"亦未達救援門檻 {t_rescue:.4f}，最終判定為陰性。"
            )
            final_route = "LAB_PLUS_L2"
            final_route_label = "LAB+ L2 融合"
            final_stage = "Stage 2 Rescue"
            final_score = l2_score
            final_score_type = "probability"
            final_thr = t_l2

        return UnifiedPrediction(
            row_id=row_id,
            model_id=self._model_id,
            model_name=name,
            model_version=version,
            prediction=rescue_pred,
            score=final_score,
            score_type=final_score_type,
            threshold=final_thr,
            route=final_route,
            route_label=final_route_label,
            decision_method="multi_stage_rescue",
            decision_reason=reason,
            final_stage=final_stage,
            selected_engines=("synthetic_l2_blend", "synthetic_rescue"),
            stages=(
                StageDecision(
                    stage_id="l2",
                    name="L2 融合模型",
                    status=StageStatus.EXECUTED,
                    route="LAB_PLUS",
                    score=l2_score,
                    score_type="probability",
                    threshold=t_l2,
                    prediction=0,
                    selected_engine="synthetic_l2_blend",
                    reason="第一階段未達門檻",
                ),
                StageDecision(
                    stage_id="rescue",
                    name="Stage 2 Rescue",
                    status=StageStatus.EXECUTED,
                    route="LAB_PLUS_RESCUE",
                    score=rescue_score,
                    score_type="rescue_score",
                    threshold=t_rescue,
                    prediction=rescue_pred,
                    selected_engine="synthetic_rescue",
                    reason="達救援門檻" if rescue_pred == 1 else "未達救援門檻",
                ),
            ),
            explanation=PredictionExplanation(kind="decision", summary=reason, method="multi_stage_rescue", branch=final_route, engines=("synthetic_l2_blend", "synthetic_rescue")),
            manual=manual,
        )

    def predict(self, record: dict[str, Any], *, row_id: int | str = 0, include_explanation: bool = True, context=None):
        self.ensure_loaded(context=context)
        checked = self.validate_input(record)
        if not checked.ok:
            raise ModelRuntimeError(checked.errors[0].message)
        return self._score_row(record, row_id, manual=bool((context or {}).get("manual")))

    def predict_batch(self, frame: pd.DataFrame, *, start_row_id: int = 1, on_progress=None, cancel_event=None, context=None):
        self.ensure_loaded(context=context)
        checked = self.validate_input(frame)
        if checked.missing_columns:
            raise ModelRuntimeError("預測資料缺少模型欄位：" + "、".join(checked.missing_columns))
        preds = []
        total = len(frame)
        for idx in range(total):
            if cancel_event is not None and cancel_event.is_set():
                raise PredictionCancelledError("已取消多筆預測。")
            preds.append(self._score_row(frame.iloc[idx].to_dict(), start_row_id + idx))
            if on_progress is not None:
                on_progress(idx + 1, total)
        info = self.get_model_info()
        caps = self.get_capabilities()
        return BatchPredictionOutcome(
            model_id=info.model_id,
            model_name=info.name,
            model_version=info.version,
            predictions=tuple(preds),
            threshold=None if caps.multiple_thresholds else info.threshold,
            supports_shap=False,
            supports_probability=caps.probability,
            multiple_thresholds=caps.multiple_thresholds,
            preview_columns=("age_years", "lab_wbc", "dx_block"),
        )


def create_synthetic_composite_bundle(
    target_dir: Path,
    *,
    name: str = "人工複合測試模型",
    version: str = "1.0.0",
    mode: str = "composite_routed",
    interface_version: str = INTERFACE_VERSION,
    runtime: dict[str, Any] | None = None,
    capabilities: dict[str, Any] | None = None,
    thresholds: dict[str, float] | None = None,
    weights_extra: dict[str, Any] | None = None,
    corrupt_hash: bool = False,
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    input_schema = {
        "fields": [
            {"name": "age_years", "display_name": "年齡", "type": "numeric", "unit": "歲", "required": True, "allow_missing": False, "min_value": 0, "max_value": 120},
            {"name": "lab_wbc", "display_name": "白血球", "type": "numeric", "unit": "10^3/uL", "required": True, "allow_missing": True},
            {"name": "dx_block", "display_name": "主診斷碼", "type": "categorical", "options": ["K35", "J06", "S00", "RESCUE_CASE", "VETO_CASE"], "required": True, "allow_missing": True},
        ]
    }
    weights_payload = {"mode": mode, **(weights_extra or {})}
    metrics = {"f1": 0.61, "ap": 0.66, "precision": 0.60, "recall": 0.62, "protocol": "人工複合測試指標"}

    (target_dir / "input_schema.json").write_text(json.dumps(input_schema, ensure_ascii=False, indent=2), encoding="utf-8")
    (target_dir / "weights.json").write_text(json.dumps(weights_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (target_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    hashes = {
        "input_schema.json": sha256_file(target_dir / "input_schema.json"),
        "weights.json": "0" * 64 if corrupt_hash else sha256_file(target_dir / "weights.json"),
        "metrics.json": sha256_file(target_dir / "metrics.json"),
    }

    default_thresholds = (
        {"lab_plus_l2": 0.50, "lab_minus": 0.45, "rescue": 0.60}
        if mode == "composite_routed"
        else {"ensemble": 0.50} if mode == "weighted_ensemble_3"
        else {"default": 0.50} if mode == "single_stage"
        else {}
    )
    resolved_thresholds = default_thresholds if thresholds is None else thresholds

    manifest: dict[str, Any] = {
        "interface_version": interface_version,
        "model_id": f"synthetic-{mode}",
        "name": name,
        "version": version,
        "source": "imported",
        "model_type": "composite" if mode == "composite_routed" else ("ensemble" if mode == "weighted_ensemble_3" else "single"),
        "engine": SYNTHETIC_COMPOSITE_ENGINE,
        "task": "binary_classification",
        "target": {"name": "OPwithin72hr", "description": "人工複合測試目標"},
        "capabilities": capabilities or {
            "single_prediction": True,
            "batch_prediction": True,
            "probability": mode not in ("classification_only", "risk_score_no_threshold"),
            "explanation": mode != "classification_only",
            "explanation_kind": "none" if mode == "classification_only" else "decision",
            "routing": mode == "composite_routed",
            "ensemble": mode in ("composite_routed", "weighted_ensemble_3"),
            "multiple_thresholds": mode == "composite_routed",
        },
        "runtime": runtime or {"gpu_required": False, "runtime_id": "default"},
        "input_schema": "input_schema.json",
        "weights": ["weights.json"],
        "metrics": "metrics.json",
        "sha256": hashes,
    }
    if resolved_thresholds:
        (target_dir / "thresholds.json").write_text(json.dumps(resolved_thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
        hashes["thresholds.json"] = sha256_file(target_dir / "thresholds.json")
        manifest["thresholds"] = "thresholds.json"

    (target_dir / UNIFIED_MANIFEST_NAME).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target_dir


def register_test_adapters() -> None:
    EngineRegistry.register(SYNTHETIC_COMPOSITE_ENGINE, SyntheticCompositeAdapter)


def unregister_test_adapters() -> None:
    EngineRegistry.unregister(SYNTHETIC_COMPOSITE_ENGINE)
