"""Pure R4-A1-Optimized routing, L2 fusion, Stage-2 conditional trauma rescue, and decision trace."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from ...result import PredictionExplanation, StageDecision, StageStatus, UnifiedPrediction
from .features import RESCUE_BLOCKS


@dataclass(frozen=True)
class R4Thresholds:
    """Frozen R4-A1-Optimized multi-stage decision thresholds."""

    l2: float
    lab_minus_causilo: float
    rescue_causilo: float | None
    l2_weight_catboost: float = 0.5
    l2_weight_tabpfn: float = 0.5
    rescue_blocks: frozenset[str] = RESCUE_BLOCKS

    def validate(self) -> None:
        for label, value in (("l2", self.l2), ("lab_minus_causilo", self.lab_minus_causilo)):
            if type(value) not in (int, float) or not math.isfinite(value) or not (0.0 <= float(value) <= 1.0):
                raise ValueError(f"R4 門檻 {label} 必須為 0 至 1 之間的有限數值。")
        if self.rescue_causilo is not None:
            if (
                type(self.rescue_causilo) not in (int, float)
                or not math.isfinite(self.rescue_causilo)
                or not (0.0 <= float(self.rescue_causilo) <= 1.0)
            ):
                raise ValueError("R4 門檻 rescue_causilo 必須為 null 或 0 至 1 之間的有限數值。")
        if not math.isclose(self.l2_weight_catboost + self.l2_weight_tabpfn, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("R4 L2 融合權重總和必須等於 1.0。")


@dataclass(frozen=True)
class R4RowDecision:
    """Exact per-row decision trace matching experiments/esur-r4-a1/run.py:16-21."""

    has_lab: bool
    icd_block: str | None
    catboost_score: float | None
    tabpfn_score: float | None
    l2_score: float | None
    causilo_score: float | None
    base_prediction: int
    rescue_eligible: bool
    rescue_triggered: bool
    final_prediction: int
    score: float
    score_type: str
    threshold: float
    route: str
    route_label: str
    decision_method: str
    final_stage: str
    selected_engines: tuple[str, ...]
    stages: tuple[StageDecision, ...]
    decision_reason: str


def optimize_r4_rescue_threshold(
    eligible_truth: np.ndarray,
    eligible_scores: np.ndarray,
    fixed_truth: np.ndarray,
    fixed_decisions: np.ndarray,
) -> float | None:
    """Exact research R4-A1-Optimized rescue threshold selector (run_esur_old_data_transfer.threshold).

    Maximizes whole-cohort positive F1 with all non-eligible R2 decisions held fixed.
    Ties go to the highest threshold; tie with no-rescue retains no-rescue (`nextafter(max, +inf)`).
    Used for offline calibration & equivalence verification—NEVER invoked during inference.
    """
    y = np.asarray(eligible_truth, dtype=np.int64)
    p = np.asarray(eligible_scores, dtype=np.float64)
    if len(y) == 0:
        return None
    order = np.argsort(-p, kind="stable")
    score, target = p[order], y[order]
    ends = np.r_[np.flatnonzero(score[:-1] > score[1:]), len(score) - 1]
    fy = np.asarray(fixed_truth, dtype=bool)
    fd = np.asarray(fixed_decisions, dtype=bool)
    base_tp = int(np.count_nonzero(fy & fd))
    base_fp = int(np.count_nonzero(~fy & fd))
    cum_tp = np.cumsum(target, dtype=np.int64)[ends]
    tp = np.r_[base_tp, base_tp + cum_tp]
    fp = np.r_[base_fp, base_fp + ends + 1 - cum_tp]
    denom = np.maximum(1, int(y.sum() + fy.sum()) + tp + fp)
    best = 0
    for i in range(1, len(tp)):
        if int(tp[i]) * int(denom[best]) > int(tp[best]) * int(denom[i]):
            best = i
    return float(np.nextafter(score[0], np.inf) if best == 0 else score[ends[best - 1]])


def compute_r4_routing_plan(
    has_lab: np.ndarray,
    icd_blocks: Sequence[str | None],
    *,
    rescue_blocks: frozenset[str] = RESCUE_BLOCKS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (lab_plus_mask, lab_minus_mask, target_block_mask) before invoking base models."""
    lab = np.asarray(has_lab, dtype=bool)
    target = np.asarray([(blk in rescue_blocks) for blk in icd_blocks], dtype=bool)
    return lab, ~lab, lab & target


def evaluate_r4_decisions(
    *,
    has_lab: np.ndarray,
    icd_blocks: Sequence[str | None],
    catboost_scores: Sequence[float | None],
    tabpfn_scores: Sequence[float | None],
    causilo_scores: Sequence[float | None],
    thresholds: R4Thresholds,
) -> list[R4RowDecision]:
    """Apply exact R4-A1-Optimized routing, L2 fusion, and conditional Stage-2 Trauma Rescue."""
    thresholds.validate()
    lab_arr = np.asarray(has_lab, dtype=bool)
    n = len(lab_arr)
    if not (len(icd_blocks) == len(catboost_scores) == len(tabpfn_scores) == len(causilo_scores) == n):
        raise ValueError("R4 推論分數與分流旗標筆數不一致。")

    decisions: list[R4RowDecision] = []
    t_l2 = float(thresholds.l2)
    t_lm = float(thresholds.lab_minus_causilo)
    t_res = float(thresholds.rescue_causilo) if thresholds.rescue_causilo is not None else None
    w_cb = float(thresholds.l2_weight_catboost)
    w_tp = float(thresholds.l2_weight_tabpfn)

    for idx in range(n):
        is_lab_plus = bool(lab_arr[idx])
        block = icd_blocks[idx]
        cb_s = None if catboost_scores[idx] is None else float(catboost_scores[idx])
        tp_s = None if tabpfn_scores[idx] is None else float(tabpfn_scores[idx])
        ca_s = None if causilo_scores[idx] is None else float(causilo_scores[idx])

        if not is_lab_plus:
            # LAB− branch: Causilo 1.5.1 K2 directly with t_lm; rescue is NOT_APPLICABLE
            if ca_s is None or not math.isfinite(ca_s) or not (0.0 <= ca_s <= 1.0):
                raise ValueError(f"第 {idx + 1} 筆 LAB− 缺少有效的 Causilo K2 機率分數。")
            pred = 1 if ca_s >= t_lm else 0
            delta = ca_s - t_lm
            stages = (
                StageDecision(
                    stage_id="lab_routing",
                    name="LAB 分流判斷",
                    status=StageStatus.EXECUTED,
                    route="LAB_MINUS",
                    reason="38 項 LAB_* 檢驗欄皆為缺失，進入 LAB− 分支（不執行 L2 融合）。",
                ),
                StageDecision(
                    stage_id="lab_minus_causilo",
                    name="LAB− · Causilo 1.5.1 K2",
                    status=StageStatus.EXECUTED,
                    route="LAB_MINUS",
                    score=ca_s,
                    score_type="probability",
                    threshold=t_lm,
                    prediction=pred,
                    selected_engine="causilo_k2",
                    reason=f"Causilo K2 正類分數 {ca_s:.6f} {'達到' if pred == 1 else '低於'} LAB− 門檻 {t_lm:.6f}。",
                ),
                StageDecision(
                    stage_id="stage2_rescue",
                    name="Stage-2 外傷救援（Causilo K2）",
                    status=StageStatus.NOT_APPLICABLE,
                    route="LAB_MINUS",
                    reason="LAB− 分支不適用 LAB+ Stage-2 外傷救援規則。",
                ),
            )
            reason = (
                f"分流至 LAB− 分支（無有效檢驗值），採用 Causilo 1.5.1 K2 正類分數 {ca_s:.6f}，"
                f"{'達到' if pred == 1 else '低於'}凍結門檻 {t_lm:.6f}（差值 {delta:+.4f}），"
                f"最終判定為{'陽性' if pred == 1 else '陰性'}。"
            )
            decisions.append(
                R4RowDecision(
                    has_lab=False,
                    icd_block=block,
                    catboost_score=None,
                    tabpfn_score=None,
                    l2_score=None,
                    causilo_score=ca_s,
                    base_prediction=pred,
                    rescue_eligible=False,
                    rescue_triggered=False,
                    final_prediction=pred,
                    score=ca_s,
                    score_type="probability",
                    threshold=t_lm,
                    route="LAB_MINUS_CAUSILO",
                    route_label="LAB− · Causilo K2",
                    decision_method="routed_single",
                    final_stage="LAB− · Causilo 1.5.1 K2",
                    selected_engines=("causilo_k2",),
                    stages=stages,
                    decision_reason=reason,
                )
            )
            continue

        # LAB+ branch: Stage-1 L2 50/50 blend (CatBoost K4 + TabPFN-3.5-Fast K2)
        if cb_s is None or not math.isfinite(cb_s) or not (0.0 <= cb_s <= 1.0):
            raise ValueError(f"第 {idx + 1} 筆 LAB+ 缺少有效的 CatBoost K4 機率分數。")
        if tp_s is None or not math.isfinite(tp_s) or not (0.0 <= tp_s <= 1.0):
            raise ValueError(f"第 {idx + 1} 筆 LAB+ 缺少有效的 TabPFN-3.5-Fast K2 機率分數。")

        l2_s = w_cb * cb_s + w_tp * tp_s
        base_pred = 1 if l2_s >= t_l2 else 0
        in_rescue_block = block in thresholds.rescue_blocks
        eligible = (base_pred == 0) and in_rescue_block

        stage_list: list[StageDecision] = [
            StageDecision(
                stage_id="lab_routing",
                name="LAB 分流判斷",
                status=StageStatus.EXECUTED,
                route="LAB_PLUS",
                reason="至少一項 LAB_* 檢驗欄為有效非缺失值，進入 LAB+ 分支（Stage-1 L2 融合）。",
                note=f"官方主診斷區塊：{block or '無／未對應'}",
            ),
            StageDecision(
                stage_id="stage1_catboost_k4",
                name="Stage-1 基礎模型 · CatBoost K4",
                status=StageStatus.EXECUTED,
                route="LAB_PLUS",
                score=cb_s,
                score_type="probability",
                selected_engine="catboost_k4",
                weight=w_cb,
                note="K4 182 欄（CPU 推論），權重 50%",
            ),
            StageDecision(
                stage_id="stage1_tabpfn_k2",
                name="Stage-1 基礎模型 · TabPFN-3.5-Fast K2",
                status=StageStatus.EXECUTED,
                route="LAB_PLUS",
                score=tp_s,
                score_type="probability",
                selected_engine="tabpfn_fast_k2",
                weight=w_tp,
                note="K2 175 欄，權重 50%",
            ),
            StageDecision(
                stage_id="stage1_l2_blend",
                name="Stage-1 L2 等權融合",
                status=StageStatus.EXECUTED,
                route="LAB_PLUS",
                score=l2_s,
                score_type="probability",
                threshold=t_l2,
                prediction=base_pred,
                selected_engine="l2_blend",
                reason=(
                    f"L2 融合分數 {l2_s:.6f}（0.5×{cb_s:.6f} + 0.5×{tp_s:.6f}）"
                    f"{'達到' if base_pred == 1 else '低於'} L2 門檻 {t_l2:.6f}。"
                ),
            ),
        ]

        if base_pred == 1:
            # Preserve L2 positive directly — Stage-2 Rescue is NOT_TRIGGERED
            stage_list.append(
                StageDecision(
                    stage_id="stage2_rescue",
                    name="Stage-2 外傷救援（Causilo K2）",
                    status=StageStatus.NOT_TRIGGERED,
                    route="LAB_PLUS",
                    reason="Stage-1 L2 已判定陽性，依 R4-A1 規則直接保留陽性，不觸發救援。",
                )
            )
            reason = (
                f"分流至 LAB+ 分支，Stage-1 L2（CatBoost K4 {cb_s:.6f} + TabPFN Fast K2 {tp_s:.6f} 等權融合）"
                f"分數 {l2_s:.6f} 達到凍結門檻 {t_l2:.6f}（差值 {l2_s - t_l2:+.4f}），"
                f"直接保留為陽性（不進入 Stage-2 救援）。"
            )
            decisions.append(
                R4RowDecision(
                    has_lab=True,
                    icd_block=block,
                    catboost_score=cb_s,
                    tabpfn_score=tp_s,
                    l2_score=l2_s,
                    causilo_score=None,
                    base_prediction=1,
                    rescue_eligible=False,
                    rescue_triggered=False,
                    final_prediction=1,
                    score=l2_s,
                    score_type="probability",
                    threshold=t_l2,
                    route="LAB_PLUS_L2",
                    route_label="LAB+ · Stage-1 L2 融合",
                    decision_method="routed_ensemble",
                    final_stage="Stage-1 L2 等權融合",
                    selected_engines=("catboost_k4", "tabpfn_fast_k2"),
                    stages=tuple(stage_list),
                    decision_reason=reason,
                )
            )
            continue

        if not eligible:
            # L2 negative and diagnosis block NOT in {S00-S09, S20-S29, T07}
            stage_list.append(
                StageDecision(
                    stage_id="stage2_rescue",
                    name="Stage-2 外傷救援（Causilo K2）",
                    status=StageStatus.NOT_APPLICABLE,
                    route="LAB_PLUS",
                    reason=(
                        f"主診斷官方區塊「{block or '無／未對應'}」不在指定外傷救援區塊（S00-S09、S20-S29、T07），"
                        "不具救援資格，維持 Stage-1 L2 陰性結果。"
                    ),
                )
            )
            reason = (
                f"分流至 LAB+ 分支，Stage-1 L2 分數 {l2_s:.6f} 低於門檻 {t_l2:.6f}（差值 {l2_s - t_l2:+.4f}），"
                f"且主診斷區塊「{block or '無'}」非 S00-S09／S20-S29／T07，未啟動 Stage-2 救援，最終判定為陰性。"
            )
            decisions.append(
                R4RowDecision(
                    has_lab=True,
                    icd_block=block,
                    catboost_score=cb_s,
                    tabpfn_score=tp_s,
                    l2_score=l2_s,
                    causilo_score=None,
                    base_prediction=0,
                    rescue_eligible=False,
                    rescue_triggered=False,
                    final_prediction=0,
                    score=l2_s,
                    score_type="probability",
                    threshold=t_l2,
                    route="LAB_PLUS_L2",
                    route_label="LAB+ · Stage-1 L2 融合",
                    decision_method="routed_ensemble",
                    final_stage="Stage-1 L2 等權融合",
                    selected_engines=("catboost_k4", "tabpfn_fast_k2"),
                    stages=tuple(stage_list),
                    decision_reason=reason,
                )
            )
            continue

        # Eligible for Stage-2 Trauma Rescue!
        if t_res is None:
            stage_list.append(
                StageDecision(
                    stage_id="stage2_rescue",
                    name="Stage-2 外傷救援（Causilo K2）",
                    status=StageStatus.SKIPPED,
                    route="LAB_PLUS_RESCUE",
                    reason="模型凍結救援門檻為「不救援（null）」，維持 Stage-1 L2 陰性判定。",
                )
            )
            reason = (
                f"分流至 LAB+ 分支且主診斷區塊為 {block}，Stage-1 L2 分數 {l2_s:.6f} 低於門檻 {t_l2:.6f}；"
                "此模型救援門檻設為不救援，維持最終判定為陰性。"
            )
            decisions.append(
                R4RowDecision(
                    has_lab=True,
                    icd_block=block,
                    catboost_score=cb_s,
                    tabpfn_score=tp_s,
                    l2_score=l2_s,
                    causilo_score=ca_s,
                    base_prediction=0,
                    rescue_eligible=True,
                    rescue_triggered=False,
                    final_prediction=0,
                    score=l2_s,
                    score_type="probability",
                    threshold=t_l2,
                    route="LAB_PLUS_L2",
                    route_label="LAB+ · Stage-1 L2 融合",
                    decision_method="routed_multi_stage",
                    final_stage="Stage-1 L2 等權融合",
                    selected_engines=("catboost_k4", "tabpfn_fast_k2"),
                    stages=tuple(stage_list),
                    decision_reason=reason,
                )
            )
            continue

        if ca_s is None or not math.isfinite(ca_s) or not (0.0 <= ca_s <= 1.0):
            raise ValueError(f"第 {idx + 1} 筆合資格 LAB+ 外傷救援列缺少有效的 Causilo K2 機率分數。")

        rescued = ca_s >= t_res
        rescue_pred = 1 if rescued else 0
        stage_list.append(
            StageDecision(
                stage_id="stage2_rescue",
                name="Stage-2 外傷救援（Causilo 1.5.1 K2）",
                status=StageStatus.EXECUTED,
                route="LAB_PLUS_RESCUE",
                score=ca_s,
                score_type="rescue_score",
                threshold=t_res,
                prediction=rescue_pred,
                selected_engine="causilo_k2",
                reason=(
                    f"符合外傷救援資格（主診斷區塊 {block} 且 L2 陰性），Causilo K2 分數 {ca_s:.6f} "
                    f"{'達到' if rescued else '低於'}救援門檻 {t_res:.6f}，"
                    f"{'觸發單向救援改判陽性（0→1）' if rescued else '未觸發救援，維持陰性'}。"
                ),
                note=f"官方區塊：{block}",
            )
        )

        if rescued:
            reason = (
                f"分流至 LAB+ 分支：Stage-1 L2 分數 {l2_s:.6f} 低於門檻 {t_l2:.6f}（原判陰性），"
                f"因主診斷屬官方外傷區塊 {block} 進入 Stage-2 救援；Causilo 1.5.1 K2 救援分數 {ca_s:.6f} "
                f"達到凍結救援門檻 {t_res:.6f}（差值 {ca_s - t_res:+.4f}），單向救援改判為陽性。"
            )
            decisions.append(
                R4RowDecision(
                    has_lab=True,
                    icd_block=block,
                    catboost_score=cb_s,
                    tabpfn_score=tp_s,
                    l2_score=l2_s,
                    causilo_score=ca_s,
                    base_prediction=0,
                    rescue_eligible=True,
                    rescue_triggered=True,
                    final_prediction=1,
                    score=ca_s,
                    score_type="rescue_score",
                    threshold=t_res,
                    route="LAB_PLUS_RESCUE",
                    route_label="LAB+ · Stage-2 外傷救援（觸發）",
                    decision_method="routed_multi_stage_rescue",
                    final_stage="Stage-2 外傷救援（Causilo 1.5.1 K2）",
                    selected_engines=("catboost_k4", "tabpfn_fast_k2", "causilo_k2"),
                    stages=tuple(stage_list),
                    decision_reason=reason,
                )
            )
        else:
            reason = (
                f"分流至 LAB+ 分支：Stage-1 L2 分數 {l2_s:.6f} 低於門檻 {t_l2:.6f}，"
                f"因主診斷屬官方外傷區塊 {block} 進行 Stage-2 Causilo 救援檢查，"
                f"Causilo K2 分數 {ca_s:.6f} 亦低於救援門檻 {t_res:.6f}（差值 {ca_s - t_res:+.4f}），維持判定為陰性。"
            )
            decisions.append(
                R4RowDecision(
                    has_lab=True,
                    icd_block=block,
                    catboost_score=cb_s,
                    tabpfn_score=tp_s,
                    l2_score=l2_s,
                    causilo_score=ca_s,
                    base_prediction=0,
                    rescue_eligible=True,
                    rescue_triggered=False,
                    final_prediction=0,
                    score=l2_s,
                    score_type="probability",
                    threshold=t_l2,
                    route="LAB_PLUS_L2",
                    route_label="LAB+ · Stage-1 L2 融合（Stage-2 未觸發）",
                    decision_method="routed_multi_stage",
                    final_stage="Stage-2 外傷救援（未觸發，維持陰性）",
                    selected_engines=("catboost_k4", "tabpfn_fast_k2", "causilo_k2"),
                    stages=tuple(stage_list),
                    decision_reason=reason,
                )
            )

    return decisions


def decision_to_unified_prediction(
    decision: R4RowDecision,
    *,
    row_id: int | str,
    model_id: str,
    model_name: str,
    model_version: str,
    elapsed_ms: float,
    warnings: tuple[str, ...] = (),
    manual: bool = False,
    source_label: str | None = None,
) -> UnifiedPrediction:
    """Convert an R4RowDecision into a standardized UnifiedPrediction with honest decision-trace explanation."""
    explanation = PredictionExplanation(
        kind="decision",
        summary=decision.decision_reason,
        method=decision.decision_method,
        branch=decision.route,
        engines=decision.selected_engines,
    )
    return UnifiedPrediction(
        row_id=row_id,
        model_id=model_id,
        model_name=model_name,
        model_version=model_version,
        prediction=decision.final_prediction,
        score=decision.score,
        score_type=decision.score_type,
        threshold=decision.threshold,
        route=decision.route,
        route_label=decision.route_label,
        decision_method=decision.decision_method,
        decision_reason=decision.decision_reason,
        final_stage=decision.final_stage,
        selected_engines=decision.selected_engines,
        stages=decision.stages,
        explanation=explanation,
        warnings=warnings,
        elapsed_ms=elapsed_ms,
        manual=manual,
        source_label=source_label,
    )
