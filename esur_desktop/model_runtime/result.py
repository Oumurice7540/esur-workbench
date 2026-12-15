"""Unified prediction result structures supporting single, ensemble, routed, and multi-stage models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


ScoreType = Literal[
    "probability",
    "raw_score",
    "logit",
    "risk_score",
    "rescue_score",
    "custom_score",
    "none",
]

SCORE_TYPE_LABELS: dict[str, str] = {
    "probability": "機率分數",
    "raw_score": "原始分數",
    "logit": "Logit 分數",
    "risk_score": "風險分數",
    "rescue_score": "救援分數",
    "custom_score": "自訂分數",
    "none": "無分數",
}


class StageStatus(str, Enum):
    """Execution status of an individual stage in a multi-stage or routed model."""

    EXECUTED = "executed"
    SKIPPED = "skipped"
    NOT_TRIGGERED = "not_triggered"
    NOT_APPLICABLE = "not_applicable"
    FAILED = "failed"

    @property
    def label(self) -> str:
        return _STAGE_STATUS_LABELS[self]


_STAGE_STATUS_LABELS: dict[StageStatus, str] = {
    StageStatus.EXECUTED: "已執行",
    StageStatus.SKIPPED: "略過",
    StageStatus.NOT_TRIGGERED: "未觸發",
    StageStatus.NOT_APPLICABLE: "不適用",
    StageStatus.FAILED: "執行失敗",
}


def score_type_label(score_type: str | None) -> str:
    if not score_type:
        return SCORE_TYPE_LABELS["none"]
    return SCORE_TYPE_LABELS.get(str(score_type), str(score_type))


@dataclass(frozen=True)
class StageDecision:
    """One stage, branch, or ensemble member evaluation inside a model."""

    name: str
    stage_id: str = ""
    status: StageStatus = StageStatus.EXECUTED
    route: str | None = None
    score: float | None = None
    score_type: str | None = None
    threshold: float | None = None
    prediction: int | None = None
    selected_engine: str | None = None
    weight: float | None = None
    reason: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stageId": self.stage_id or self.name,
            "name": self.name,
            "stageName": self.name,
            "status": self.status.value,
            "statusLabel": self.status.label,
        }
        if self.route:
            payload["route"] = self.route
        if self.score is not None:
            payload["score"] = float(self.score)
        if self.score_type:
            payload["scoreType"] = self.score_type
            payload["scoreTypeLabel"] = score_type_label(self.score_type)
        if self.threshold is not None:
            payload["threshold"] = float(self.threshold)
        if self.prediction is not None:
            payload["prediction"] = int(self.prediction)
        if self.selected_engine:
            payload["selectedEngine"] = self.selected_engine
        if self.weight is not None:
            payload["weight"] = float(self.weight)
        if self.reason:
            payload["reason"] = self.reason
        if self.note:
            payload["note"] = self.note
        return payload


@dataclass(frozen=True)
class ShapTerm:
    feature: str
    value: float

    def to_dict(self) -> dict[str, Any]:
        return {"feature": self.feature, "value": float(self.value)}


@dataclass(frozen=True)
class ShapGroup:
    name: str
    value: float
    terms: tuple[ShapTerm, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": float(self.value),
            "terms": [term.to_dict() for term in self.terms],
        }


@dataclass(frozen=True)
class PredictionExplanation:
    """Adapter-supplied explanation payload (SHAP for K4, decision trace for tabular/composite, or none)."""

    kind: Literal["none", "decision", "shap"] = "none"
    summary: str = ""
    method: str | None = None
    branch: str | None = None
    engines: tuple[str, ...] = ()
    # SHAP details (only populated when kind == "shap")
    raw_score: float | None = None
    reference: float | None = None
    reconstructed: float | None = None
    feature_order: tuple[str, ...] = ()
    narrative: str = ""
    groups: tuple[ShapGroup, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind}
        if self.summary:
            payload["summary"] = self.summary
        if self.method is not None:
            payload["method"] = self.method
        if self.branch is not None:
            payload["branch"] = self.branch
        if self.engines:
            payload["engines"] = list(self.engines)
        if self.kind == "shap":
            payload.update({
                "raw": self.raw_score,
                "reference": self.reference,
                "reconstructed": self.reconstructed,
                "featureOrder": list(self.feature_order),
                "narrative": self.narrative,
                "groups": [group.to_dict() for group in self.groups],
            })
        return payload


@dataclass(frozen=True)
class UnifiedPrediction:
    """Standardized single-record prediction result returned by every ModelAdapter.

    CRITICAL INVARIANT: `prediction` (0/1) and `decision_reason` are strictly owned by
    the ModelAdapter. Shared backend, UI, statistics, and CSV export layers must NEVER
    recompute classification via `score >= threshold` or synthesize contradicting reasons.
    """

    row_id: int | str
    model_id: str
    model_name: str
    model_version: str
    prediction: int
    label: str = ""
    score: float | None = None
    score_type: str = "probability"
    threshold: float | None = None
    route: str | None = None
    route_label: str = ""
    decision_method: str = ""
    decision_reason: str = ""
    final_stage: str = ""
    selected_engines: tuple[str, ...] = ()
    stages: tuple[StageDecision, ...] = ()
    explanation: PredictionExplanation | None = None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    elapsed_ms: float = 0.0
    manual: bool = False
    source_label: str | None = None

    def __post_init__(self) -> None:
        if not self.label:
            object.__setattr__(self, "label", "陽性" if int(self.prediction) == 1 else "陰性")
        if self.score is None and self.score_type == "probability":
            object.__setattr__(self, "score_type", "none")

    @property
    def positive(self) -> bool:
        return int(self.prediction) == 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize to unified payload keys plus backward-compatible keys."""
        position = self.row_id if isinstance(self.row_id, int) else 0
        payload: dict[str, Any] = {
            # Unified fields
            "rowId": self.row_id,
            "modelId": self.model_id,
            "modelName": self.model_name,
            "modelVersion": self.model_version,
            "prediction": int(self.prediction),
            "label": self.label,
            "score": float(self.score) if self.score is not None else None,
            "scoreType": self.score_type,
            "scoreTypeLabel": score_type_label(self.score_type),
            "threshold": float(self.threshold) if self.threshold is not None else None,
            "route": self.route,
            "routeLabel": self.route_label,
            "decisionMethod": self.decision_method,
            "decisionReason": self.decision_reason,
            "finalStage": self.final_stage,
            "selectedEngines": list(self.selected_engines),
            "stages": [stage.to_dict() for stage in self.stages],
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "elapsedMs": round(float(self.elapsed_ms), 3),
            # Legacy-compatible keys
            "position": position,
            "manual": self.manual,
            "model": self.model_name,
            "positive": self.positive,
        }
        if self.source_label:
            payload["sourceLabel"] = self.source_label
        if self.explanation is not None:
            payload["explanation"] = self.explanation.to_dict()
            if self.explanation.kind == "shap":
                payload.update({
                    "raw": self.explanation.raw_score,
                    "reference": self.explanation.reference,
                    "reconstructed": self.explanation.reconstructed,
                    "featureOrder": list(self.explanation.feature_order),
                    "narrative": self.explanation.narrative,
                    "groups": [group.to_dict() for group in self.explanation.groups],
                })
            elif self.explanation.kind == "decision":
                payload["decision"] = {
                    "method": self.explanation.method or self.decision_method or "single",
                    "branch": self.explanation.branch,
                    "engines": list(self.explanation.engines or self.selected_engines),
                }
        return payload


@dataclass(frozen=True)
class BatchPredictionOutcome:
    """Unified output of a batch prediction call, preserving original row order."""

    model_id: str
    model_name: str
    model_version: str
    predictions: tuple[UnifiedPrediction, ...]
    threshold: float | None = None
    supports_shap: bool = False
    supports_probability: bool = True
    multiple_thresholds: bool = False
    warnings: tuple[str, ...] = ()
    elapsed_ms: float = 0.0
    cancelled: bool = False
    preview_columns: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
