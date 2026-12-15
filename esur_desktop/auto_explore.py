"""Autonomous AI exploration engine: NKUST iAI cloud planner + local verified OOF execution (0 retraining)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable
from urllib import error as urllib_error, request as urllib_request

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from . import iai, iai_chat


PRIMARY_SEED = "20260914"
REPLICATION_SEEDS = ("20261126", "20261207")
ALL_SEEDS = (PRIMARY_SEED, *REPLICATION_SEEDS)
SUPPORTED_BASELINES = ("R1",)
RULES_VERSION = "auto-explore-v2-strict-isolation"
EVIDENCE_TAG_EXPLORE = "探索（主分折 20260914 外折引導，凍結後須另走複驗）"

SCOPE_LABELS = {
    "all": "整體",
    "lab_plus": "LAB+（有有效檢驗）",
    "lab_minus": "LAB−（無有效檢驗）",
    "trauma": "LAB+ 創傷三區聯集",
    "outside_trauma": "LAB+ 非目標區塊",
}
ALLOWED_SCOPES = frozenset(SCOPE_LABELS.keys())
ALLOWED_PRIMARY_METRICS = frozenset(("f1", "precision", "recall", "ap"))
ALLOWED_SECONDARY_METRICS = frozenset(("recall", "precision", "f1", "ap", "none"))
ALLOWED_GOAL_DIRECTIONS = frozenset(("maximize", "reduce_fp_keep_recall"))
ALLOWED_GOAL_CONSTRAINTS = frozenset(("min_recall", "min_precision", "max_added_fn", "min_corrected_fp"))

ALLOWED_ERROR_CODES = frozenset((
    "INVALID_PROPOSAL",
    "INVALID_TOOL",
    "INVALID_SCOPE",
    "INVALID_PARAMS",
    "DUPLICATE_PROPOSAL",
    "MISSING_CACHE",
    "MISSING_CALIBRATION_CACHE",
    "CALIBRATION_PROVENANCE_UNVERIFIED",
    "CALIBRATION_SOURCE_INCOMPATIBLE",
    "CALIBRATION_PATIENT_LEAKAGE",
    "CALIBRATION_OUTER_LEAKAGE",
    "CALIBRATION_INSUFFICIENT_CLASS",
    "OUTER_LABEL_LEAKAGE_BLOCKED",
    "INVALID_THRESHOLD_OBJECTIVE",
    "THRESHOLD_INFEASIBLE_EXHAUSTIVE",
    "THRESHOLD_INFEASIBLE_GRID",
    "SPLIT_MISMATCH",
    "PATIENT_FOLD_LEAKAGE",
    "FINGERPRINT_MISMATCH",
))

TOOL_SPECS = [
    {
        "name": "diagnose_subgroup_errors",
        "description": "診斷 R1 基準在指定族群的誤報（FP）、漏判（FN）、F1/Recall/Precision 與各模型 AP（僅回傳核准彙總）。",
        "params": {
            "scopes": "族群清單，例如 ['all', 'lab_plus', 'lab_minus']（須在可用族群內）",
            "compare_models": "選填，至多 4 個可用模型代號，用於比較各族群 AP 表現",
        },
    },
    {
        "name": "blend_scores",
        "description": "在指定目標分支上以固定非負權重（加總為 1）融合多個具合法內外折 OOF 快取的模型分數。",
        "params": {
            "branch": "目標分支（如 'lab_plus'、'lab_minus'、'all'、'trauma'、'outside_trauma'）",
            "weights": "物件 {model_id: weight}，1 至 5 個模型，非負且加總為 1.0",
        },
    },
    {
        "name": "calibrate_scores",
        "description": "僅對具備完整病患分組與上游隔離證據（supports_calibration=true）的模型或相容融合，於各外折訓練側進行 Platt 或 Isotonic 交叉校準；缺少隔離證據時會拒絕並回報固定錯誤碼，仍可改提未校準方案。",
        "params": {
            "branch": "目標分支",
            "method": "'platt' 或 'isotonic'",
            "source": "'current_blend' 或單一具 supports_calibration=true 的可用模型代號",
        },
    },
    {
        "name": "select_inner_threshold",
        "description": "僅使用各外折訓練側的內層 OOF 挑選完整精度分類門檻（嚴禁使用外折標籤；Precision/Recall 硬限制無解時不降級，回傳固定錯誤碼）。",
        "params": {
            "branch": "目標分支",
            "objective": "'max_f1' | 'f1_with_min_recall' | 'fbeta' | 'precision_floor'",
            "threshold_source": "必須為 'inner_oof'（嘗試傳入 outer 會被本機攔截）",
            "min_recall": "選填，當 objective='f1_with_min_recall' 時的最低召回率（0~1）",
            "beta": "選填，當 objective='fbeta' 時的 beta（0.25~2.0，小於 1 較重視減少誤報）",
            "min_precision": "選填，當 objective='precision_floor' 時的最低精確率（0~1）",
        },
    },
    {
        "name": "evaluate_frozen_policy",
        "description": "套用各外折已凍結的完整精度內層門檻與候選分數，未調整的分支沿用原始凍結 R1，實算外折 OOF 指標。",
        "params": {
            "keep_r1_branches": "沿用原始 R1 的分支清單，例如 ['lab_minus']；空清單表示套用至目標分支覆蓋的全部資料",
        },
    },
    {
        "name": "paired_compare",
        "description": "與凍結 R1 基準做病患分組配對比較，列出修正誤報、增加誤報、救回陽性、新增漏判與 ΔF1 95% CI。",
        "params": {
            "baseline": "固定為 'R1'",
            "scopes": "比較族群清單，例如 ['all', 'lab_plus', 'lab_minus']",
        },
    },
]
ALLOWED_TOOLS = frozenset(item["name"] for item in TOOL_SPECS)

# Curated static tool definitions sent to cloud (no dynamic runtime strings)
CLOUD_TOOL_SPECS = [
    {
        "name": "diagnose_subgroup_errors",
        "params": ["scopes", "compare_models"],
    },
    {
        "name": "blend_scores",
        "params": ["branch", "weights"],
    },
    {
        "name": "calibrate_scores",
        "params": ["branch", "method", "source"],
        "requires_verified_calibration_isolation": True,
    },
    {
        "name": "select_inner_threshold",
        "params": ["branch", "objective", "threshold_source", "min_recall", "beta", "min_precision"],
        "strict_inner_oof_only": True,
        "no_silent_constraint_fallback": True,
    },
    {
        "name": "evaluate_frozen_policy",
        "params": ["keep_r1_branches"],
    },
    {
        "name": "paired_compare",
        "params": ["baseline", "scopes"],
    },
]

PLANNER_SYSTEM_PROMPT = (
    "你是 ESUR 醫療風險模型的實驗規劃器（高科 iAI），使用繁體中文回答。\n"
    "你的任務是根據本機提供的結構化優化目標（structured_goal）、凍結 R1 基準彙總、可用 OOF 快取與已完成輪次的核准結構化紀錄，"
    "自主提出下一輪『可驗證的實驗假設』與『可組合的工具執行步驟』，或在收益不足／已達成目標時決定停止。\n\n"
    "嚴格規則：\n"
    "1. 基礎模型重訓預算為 0 次，只能使用 available_caches 列出的已驗證模型代號與可用族群。\n"
    "2. 若 available_caches 中某模型的 supports_calibration 為 false，請勿對其提出 calibrate_scores，直接改用未校準的合法融合與門檻組合。\n"
    "3. 若要調整特定族群（例如只改 lab_plus、保留 lab_minus 沿用 R1），請在 keep_r1_branches 明確列出沿用 R1 的分支。\n"
    "4. 挑選門檻必須嚴格使用 threshold_source='inner_oof'（各外折訓練側內層 OOF），絕不可使用外折標籤選門檻。\n"
    "5. 若前一輪收到 THRESHOLD_INFEASIBLE_EXHAUSTIVE 或 THRESHOLD_INFEASIBLE_GRID，表示內層無法滿足該精確率／召回率硬限制，下一輪必須放寬條件、調整融合或更換方向。\n"
    "6. 不可重複提出與歷史已完成輪次完全相同的方案；若上一輪被攔截或效果退步，必須依據數值結果與 error_code 改變方向或停止。\n"
    "7. 僅輸出單一合法 JSON 物件（不要輸出額外說明或程式碼框以外文字），欄位如下：\n"
    "{\n"
    '  "decision": "execute" 或 "stop",\n'
    '  "stop_reason": "decision=stop 時必填的繁體中文停止理由；execute 時可為空字串",\n'
    '  "evidence": "觀察到的具體數據證據（繁體中文）",\n'
    '  "hypothesis": "本輪欲驗證的假設（繁體中文）",\n'
    '  "target_cohort": "目標族群代碼（如 lab_plus、lab_minus、all、trauma、outside_trauma）",\n'
    '  "required_caches": ["本輪會用到的模型代號"],\n'
    '  "keep_r1_branches": ["沿用原始 R1 的分支代碼，例如 lab_minus"],\n'
    '  "steps": [{"tool": "工具名稱", "params": {...}}],\n'
    '  "success_criteria": "本輪成功條件（繁體中文）",\n'
    '  "tradeoffs": "可能的風險或指標取捨（繁體中文）",\n'
    '  "estimated_compute": "預估本機運算量（例如 0 次重訓，5 折 OOF 評估約 1 秒）"\n'
    "}\n"
)


class ExploreError(ValueError):
    def __init__(self, code: str, message: str, *, summary: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.summary = summary


class CloudPlannerError(ExploreError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_array(arr: np.ndarray) -> str:
    a = np.asarray(arr)
    if a.dtype.hasobject:
        a = a.astype("U")
    return sha_bytes(np.ascontiguousarray(a).tobytes())


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _is_clean_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int)


def default_structured_goal() -> dict[str, Any]:
    return {
        "primary_metric": "f1",
        "secondary_metric": "recall",
        "target_scope": "lab_plus",
        "direction": "reduce_fp_keep_recall",
        "keep_r1_branches": ["lab_minus"],
        "constraints": {
            "min_recall": None,
            "min_precision": None,
            "max_added_fn": 5,
            "min_corrected_fp": None,
        },
    }


def validate_structured_goal(raw: Any, *, allowed_scopes: frozenset[str] = ALLOWED_SCOPES) -> dict[str, Any]:
    """Validate and normalize structured optimization goal (ZERO free-text fields allowed)."""
    if not isinstance(raw, dict):
        raise ExploreError("INVALID_STRUCTURED_GOAL", "結構化探索目標必須為 JSON 物件。")
    allowed_top = {"primary_metric", "secondary_metric", "target_scope", "direction", "keep_r1_branches", "constraints"}
    extra_top = set(raw.keys()) - allowed_top
    if extra_top:
        raise ExploreError("INVALID_STRUCTURED_GOAL", f"結構化目標含未核准欄位：{sorted(extra_top)}。")

    primary = raw.get("primary_metric")
    if primary not in ALLOWED_PRIMARY_METRICS:
        raise ExploreError("INVALID_STRUCTURED_GOAL", "主要指標必須為 f1、precision、recall 或 ap。")

    secondary = raw.get("secondary_metric", "none")
    if secondary not in ALLOWED_SECONDARY_METRICS:
        raise ExploreError("INVALID_STRUCTURED_GOAL", "次要指標必須為 recall、precision、f1、ap 或 none。")

    target_scope = raw.get("target_scope", "lab_plus")
    if target_scope not in allowed_scopes:
        raise ExploreError("INVALID_STRUCTURED_GOAL", f"目標族群無效：{target_scope}。")

    direction = raw.get("direction", "reduce_fp_keep_recall")
    if direction not in ALLOWED_GOAL_DIRECTIONS:
        raise ExploreError("INVALID_STRUCTURED_GOAL", "優化方向必須為 maximize 或 reduce_fp_keep_recall。")

    keep_raw = raw.get("keep_r1_branches", [])
    if not isinstance(keep_raw, list) or any(not isinstance(b, str) or b not in allowed_scopes for b in keep_raw):
        raise ExploreError("INVALID_STRUCTURED_GOAL", "keep_r1_branches 必須為合法族群代號清單。")
    keep_branches = sorted(set(keep_raw))

    constraints_raw = raw.get("constraints")
    if constraints_raw is None:
        constraints_raw = {}
    if not isinstance(constraints_raw, dict):
        raise ExploreError("INVALID_STRUCTURED_GOAL", "constraints 必須為物件。")
    extra_c = set(constraints_raw.keys()) - ALLOWED_GOAL_CONSTRAINTS
    if extra_c:
        raise ExploreError("INVALID_STRUCTURED_GOAL", f"constraints 含未核准欄位：{sorted(extra_c)}。")

    clean_constraints: dict[str, int | float | None] = {
        "min_recall": None,
        "min_precision": None,
        "max_added_fn": None,
        "min_corrected_fp": None,
    }
    for float_key in ("min_recall", "min_precision"):
        val = constraints_raw.get(float_key)
        if val is not None:
            if not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0):
                raise ExploreError("INVALID_STRUCTURED_GOAL", f"{float_key} 必須為 0 至 1 的有限數值。")
            clean_constraints[float_key] = round(float(val), 4)
    for int_key in ("max_added_fn", "min_corrected_fp"):
        val = constraints_raw.get(int_key)
        if val is not None:
            if not _is_clean_int(val) or not (0 <= int(val) <= 5000):
                raise ExploreError("INVALID_STRUCTURED_GOAL", f"{int_key} 必須為 0 至 5000 的整數。")
            clean_constraints[int_key] = int(val)

    return {
        "primary_metric": primary,
        "secondary_metric": secondary,
        "target_scope": target_scope,
        "direction": direction,
        "keep_r1_branches": keep_branches,
        "constraints": clean_constraints,
    }


def _same_patient_partition(left: np.ndarray, right: np.ndarray) -> bool:
    a, b = np.asarray(left).astype(str), np.asarray(right).astype(str)
    if len(a) != len(b):
        return False
    ab: dict[str, str] = {}
    ba: dict[str, str] = {}
    for x, y in zip(a, b, strict=True):
        if (x in ab and ab[x] != y) or (y in ba and ba[y] != x):
            return False
        ab[x], ba[y] = y, x
    return True


def _verify_patient_fold_isolation(groups: np.ndarray, folds: np.ndarray, *, code: str = "PATIENT_FOLD_LEAKAGE") -> None:
    seen: dict[str, int] = {}
    for group_id, fold_id in zip(np.asarray(groups).astype(str), np.asarray(folds, dtype=int), strict=True):
        prev = seen.get(group_id)
        if prev is not None and prev != fold_id:
            raise ExploreError(code, "病患分組跨折重疊，禁止執行探索。")
        seen[group_id] = fold_id


@dataclass(frozen=True)
class CalibrationFoldSlice:
    """One verified patient-isolated calibration fold inside an outer fold's training set.

    fit_scores MUST be generated by an upstream model trained strictly without using labels
    of any patient appearing in valid_indices.
    """

    cal_fold_id: int
    fit_indices: np.ndarray
    fit_scores: np.ndarray
    valid_indices: np.ndarray
    valid_scores: np.ndarray


@dataclass
class FoldModelCache:
    """Verified per-outer-fold inner (train-side) and outer (validation-side) OOF scores for one base model."""

    model_id: str
    display_name: str
    family: str
    seed: str
    scopes_inner: tuple[str, ...]
    scopes_outer: tuple[str, ...]
    # fold (1..5) -> (train_indices, inner_scores) aligned to dataset row indices
    inner_by_fold: dict[int, tuple[np.ndarray, np.ndarray]]
    # fold (1..5) -> (valid_indices, outer_scores) aligned to dataset row indices
    outer_by_fold: dict[int, tuple[np.ndarray, np.ndarray]]
    source_tag: str
    # Strict calibration provenance:
    # ONLY "isolated_nested_inner" with verified calibration_slices_by_fold permits calibrate_scores!
    calibration_provenance: str = "missing_inner_subfold"
    calibration_unavailable_code: str = "CALIBRATION_PROVENANCE_UNVERIFIED"
    calibration_slices_by_fold: dict[int, tuple[CalibrationFoldSlice, ...]] = field(default_factory=dict)
    calibration_partition_fingerprint: str = ""

    @property
    def supports_calibration(self) -> bool:
        return (
            self.calibration_provenance == "isolated_nested_inner"
            and self.calibration_unavailable_code == ""
            and len(self.calibration_slices_by_fold) == 5
        )

    def supports_branch(self, branch: str) -> bool:
        return branch in self.scopes_inner and branch in self.scopes_outer

    def compute_cache_hash(self) -> str:
        parts = [
            self.model_id,
            self.seed,
            ",".join(self.scopes_inner),
            ",".join(self.scopes_outer),
            self.calibration_provenance,
            self.calibration_partition_fingerprint,
        ]
        for fold in range(1, 6):
            ti, tp = self.inner_by_fold[fold]
            vi, vp = self.outer_by_fold[fold]
            parts.extend((sha_array(ti), sha_array(tp), sha_array(vi), sha_array(vp)))
        return sha_bytes("|".join(parts).encode("ascii"))

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "name": self.display_name,
            "family": self.family,
            "seed": self.seed,
            "inner_scopes": list(self.scopes_inner),
            "outer_scopes": list(self.scopes_outer),
            "supports_calibration": self.supports_calibration,
            "calibration_provenance": self.calibration_provenance,
            "calibration_unavailable_code": self.calibration_unavailable_code,
            "source": self.source_tag,
        }


def compute_calibration_partition_fingerprint(slices_by_fold: dict[int, tuple[CalibrationFoldSlice, ...]]) -> str:
    parts: list[str] = []
    for fold in sorted(slices_by_fold.keys()):
        for sl in sorted(slices_by_fold[fold], key=lambda item: item.cal_fold_id):
            parts.append(f"f{fold}:k{sl.cal_fold_id}:{sha_array(sl.fit_indices)}:{sha_array(sl.valid_indices)}")
    return sha_bytes("|".join(parts).encode("ascii"))


@dataclass
class ExploreBundle:
    """Verified read-only OOF exploration dataset (real R1 development OOF or synthetic test OOF)."""

    baseline_id: str
    baseline_name: str
    seed: str
    source_kind: str  # "real_r1" | "synthetic"
    data_fingerprint: str
    split_fingerprint: str
    truth: np.ndarray
    groups: np.ndarray
    folds: np.ndarray
    lab: np.ndarray
    masks: dict[str, np.ndarray]
    r1_prob: np.ndarray
    r1_thresh: np.ndarray
    r1_pred: np.ndarray
    models: dict[str, FoldModelCache]
    cache_issues: list[dict[str, str]] = field(default_factory=list)
    replication_status: dict[str, dict[str, Any]] = field(default_factory=dict)

    def cache_fingerprint(self) -> str:
        items = [f"{mid}:{self.models[mid].compute_cache_hash()}" for mid in sorted(self.models.keys())]
        return sha_bytes("|".join(items).encode("ascii"))

    def rules_fingerprint(self) -> str:
        return sha_bytes(canonical_json({"version": RULES_VERSION, "tools": CLOUD_TOOL_SPECS}).encode("utf-8"))

    def fingerprints(self) -> dict[str, str]:
        return {
            "dataFingerprint": self.data_fingerprint,
            "splitFingerprint": self.split_fingerprint,
            "cacheFingerprint": self.cache_fingerprint(),
            "rulesFingerprint": self.rules_fingerprint(),
        }

    def validate_integrity(self) -> None:
        n = len(self.truth)
        if n < 20:
            raise ExploreError("INSUFFICIENT_ROWS", "OOF 快取筆數不足。")
        if self.truth.shape != (n,) or self.folds.shape != (n,) or self.lab.shape != (n,) or self.groups.shape != (n,):
            raise ExploreError("ALIGNMENT_MISMATCH", "OOF 標籤、分折、族群與病患分組長度不一致。")
        if set(np.unique(self.truth).tolist()) != {0, 1}:
            raise ExploreError("INVALID_LABELS", "OOF 標籤必須同時包含 0 與 1。")
        if set(np.unique(self.folds).tolist()) != {1, 2, 3, 4, 5}:
            raise ExploreError("INVALID_FOLDS", "OOF 分折必須完整包含 1 至 5 外折。")
        _verify_patient_fold_isolation(self.groups, self.folds)
        for name, arr in (("R1_p", self.r1_prob), ("R1_t", self.r1_thresh)):
            if arr.shape != (n,) or not np.isfinite(arr).all() or np.any((arr < 0) | (arr > 1)):
                raise ExploreError("INVALID_BASELINE_SCORES", f"基準分數 {name} 範圍無效。")
        if not np.array_equal(self.r1_pred, self.r1_prob >= self.r1_thresh):
            raise ExploreError("BASELINE_DECISION_MISMATCH", "基準判定與分數／門檻不一致。")

        for model_id, cache in self.models.items():
            if cache.seed != self.seed:
                raise ExploreError(
                    "SPLIT_MISMATCH",
                    f"模型 {model_id} 來自不同分折種子（{cache.seed} != {self.seed}），禁止跨分折混用。",
                )
            for fold in range(1, 6):
                if fold not in cache.inner_by_fold or fold not in cache.outer_by_fold:
                    raise ExploreError("MISSING_FOLD_CACHE", f"模型 {model_id} 缺少第 {fold} 折快取。")
                train_idx, inner_p = cache.inner_by_fold[fold]
                valid_idx, outer_p = cache.outer_by_fold[fold]
                if len(train_idx) > 1 and not np.all(train_idx[:-1] < train_idx[1:]):
                    raise ExploreError("ALIGNMENT_MISMATCH", f"模型 {model_id} 第 {fold} 折內層索引未嚴格遞增。")
                if len(valid_idx) > 1 and not np.all(valid_idx[:-1] < valid_idx[1:]):
                    raise ExploreError("ALIGNMENT_MISMATCH", f"模型 {model_id} 第 {fold} 折外折索引未嚴格遞增。")
                if np.any(self.folds[train_idx] == fold):
                    raise ExploreError("INNER_OUTER_LEAKAGE", f"模型 {model_id} 第 {fold} 折內層索引包含外折驗證列。")
                if not np.all(self.folds[valid_idx] == fold):
                    raise ExploreError("OUTER_FOLD_MISMATCH", f"模型 {model_id} 第 {fold} 折外折索引不符。")
                if inner_p.shape != train_idx.shape or outer_p.shape != valid_idx.shape:
                    raise ExploreError("SCORE_SHAPE_MISMATCH", f"模型 {model_id} 第 {fold} 折分數維度不符。")
                if not np.isfinite(inner_p).all() or not np.isfinite(outer_p).all():
                    raise ExploreError("NONFINITE_SCORE", f"模型 {model_id} 第 {fold} 折含非有限數值。")
                if np.any((inner_p < 0) | (inner_p > 1)) or np.any((outer_p < 0) | (outer_p > 1)):
                    raise ExploreError("SCORE_OUT_OF_RANGE", f"模型 {model_id} 第 {fold} 折分數超出 [0, 1]。")

            # Strict verification when a cache claims verified calibration isolation
            if cache.calibration_provenance == "isolated_nested_inner":
                self._validate_calibration_slices(model_id, cache)

    def _validate_calibration_slices(self, model_id: str, cache: FoldModelCache) -> None:
        if len(cache.calibration_slices_by_fold) != 5:
            raise ExploreError("CALIBRATION_PROVENANCE_UNVERIFIED", f"模型 {model_id} 缺少完整 5 外折校準切片。")
        for fold in range(1, 6):
            slices = cache.calibration_slices_by_fold.get(fold)
            if not slices or len(slices) < 2:
                raise ExploreError("CALIBRATION_PROVENANCE_UNVERIFIED", f"模型 {model_id} 第 {fold} 折校準切折數不足。")
            train_idx, inner_p = cache.inner_by_fold[fold]
            train_lookup = {int(row): float(prob) for row, prob in zip(train_idx, inner_p, strict=True)}
            covered_valid: list[int] = []
            patient_to_cal_fold: dict[str, int] = {}

            for sl in slices:
                fit_idx = np.asarray(sl.fit_indices, dtype=np.int64)
                val_idx = np.asarray(sl.valid_indices, dtype=np.int64)
                fit_s = np.asarray(sl.fit_scores, dtype=np.float64)
                val_s = np.asarray(sl.valid_scores, dtype=np.float64)
                if len(fit_idx) == 0 or len(val_idx) == 0:
                    raise ExploreError("CALIBRATION_PROVENANCE_UNVERIFIED", f"模型 {model_id} 第 {fold} 折校準切片為空。")
                if fit_s.shape != fit_idx.shape or val_s.shape != val_idx.shape:
                    raise ExploreError("SCORE_SHAPE_MISMATCH", f"模型 {model_id} 第 {fold} 折校準分數維度不符。")
                if not np.isfinite(fit_s).all() or not np.isfinite(val_s).all():
                    raise ExploreError("NONFINITE_SCORE", f"模型 {model_id} 第 {fold} 折校準分數含非有限數值。")
                if np.any((fit_s < 0) | (fit_s > 1)) or np.any((val_s < 0) | (val_s > 1)):
                    raise ExploreError("SCORE_OUT_OF_RANGE", f"模型 {model_id} 第 {fold} 折校準分數超出 [0, 1]。")
                if np.any(self.folds[fit_idx] == fold) or np.any(self.folds[val_idx] == fold):
                    raise ExploreError(
                        "CALIBRATION_OUTER_LEAKAGE",
                        f"模型 {model_id} 第 {fold} 折校準切片誤入外折驗證列。",
                    )
                if len(fit_idx) > 1 and not np.all(fit_idx[:-1] < fit_idx[1:]):
                    raise ExploreError("ALIGNMENT_MISMATCH", f"模型 {model_id} 第 {fold} 折校準擬合索引未排序。")
                if len(val_idx) > 1 and not np.all(val_idx[:-1] < val_idx[1:]):
                    raise ExploreError("ALIGNMENT_MISMATCH", f"模型 {model_id} 第 {fold} 折校準驗證索引未排序。")

                # Fit and validation rows must share ZERO patients!
                fit_patients = set(self.groups[fit_idx].tolist())
                val_patients = set(self.groups[val_idx].tolist())
                if fit_patients & val_patients:
                    raise ExploreError(
                        "CALIBRATION_PATIENT_LEAKAGE",
                        f"模型 {model_id} 第 {fold} 折校準切片中同病患同時出現在擬合與驗證側。",
                    )
                for p in val_patients:
                    prev = patient_to_cal_fold.get(p)
                    if prev is not None and prev != sl.cal_fold_id:
                        raise ExploreError(
                            "CALIBRATION_PATIENT_LEAKAGE",
                            f"模型 {model_id} 第 {fold} 折校準驗證切片將同病患拆入多個校準折。",
                        )
                    patient_to_cal_fold[p] = sl.cal_fold_id

                # Every valid row must align with train_idx and match inner_p
                for row, prob in zip(val_idx, val_s, strict=True):
                    r_int = int(row)
                    if r_int not in train_lookup or not math.isclose(train_lookup[r_int], float(prob), abs_tol=1e-9):
                        raise ExploreError(
                            "ALIGNMENT_MISMATCH",
                            f"模型 {model_id} 第 {fold} 折校準驗證分數與內層 OOF 不一致。",
                        )
                    covered_valid.append(r_int)

                # Fit rows must all belong to outer-train rows of this model
                for row in fit_idx:
                    if int(row) not in train_lookup:
                        raise ExploreError(
                            "ALIGNMENT_MISMATCH",
                            f"模型 {model_id} 第 {fold} 折校準擬合列超出訓練側範圍。",
                        )

            if sorted(covered_valid) != train_idx.tolist():
                raise ExploreError(
                    "CALIBRATION_PROVENANCE_UNVERIFIED",
                    f"模型 {model_id} 第 {fold} 折校準驗證切片未完整且不重複覆蓋內層訓練列。",
                )
        cache.calibration_partition_fingerprint = compute_calibration_partition_fingerprint(cache.calibration_slices_by_fold)

    def baseline_metrics(self) -> dict[str, Any]:
        pooled = {
            scope: compute_metrics(self.truth[mask], self.r1_prob[mask], self.r1_pred[mask])
            for scope, mask in self.masks.items()
        }
        folds = {}
        for fold in range(1, 6):
            fm = self.folds == fold
            folds[str(fold)] = compute_metrics(self.truth[fm], self.r1_prob[fm], self.r1_pred[fm])
        return {"pooled": pooled, "folds": folds}

    def public_manifest(self) -> dict[str, Any]:
        """Sanitized aggregate-only catalog for local UI (cloud requests re-project strictly from allowlisted fields)."""
        fps = self.fingerprints()
        return {
            "ready": True,
            "baseline": {
                "id": self.baseline_id,
                "name": self.baseline_name,
                "seed": self.seed,
                "sourceKind": self.source_kind,
                "rows": int(len(self.truth)),
                "positives": int(self.truth.sum()),
                "dataFingerprint": fps["dataFingerprint"][:16],
                "splitFingerprint": fps["splitFingerprint"][:16],
                "cacheFingerprint": fps["cacheFingerprint"][:16],
                "rulesFingerprint": fps["rulesFingerprint"][:16],
                "metrics": self.baseline_metrics(),
            },
            "scopes": [
                {
                    "id": scope,
                    "label": SCOPE_LABELS.get(scope, scope),
                    "rows": int(mask.sum()),
                    "positives": int(self.truth[mask].sum()),
                }
                for scope, mask in self.masks.items()
            ],
            "models": [cache.summary() for cache in self.models.values()],
            "cacheIssues": list(self.cache_issues),
            "replicationStatus": self.replication_status,
            "tools": TOOL_SPECS,
            "retrainingBudget": 0,
            "formalTestExcluded": True,
        }


def compute_settings_fingerprint(
    *,
    baseline: str,
    seed: str,
    model: str,
    structured_goal: dict[str, Any],
    max_rounds: int,
    max_minutes: int,
    max_cloud_requests: int,
    max_consecutive_failures: int,
    auto_recover: bool,
    max_auto_recoveries: int,
) -> str:
    payload = {
        "baseline": baseline,
        "seed": seed,
        "model": model,
        "structuredGoal": structured_goal,
        "maxRounds": int(max_rounds),
        "maxMinutes": int(max_minutes),
        "maxCloudRequests": int(max_cloud_requests),
        "maxConsecutiveFailures": int(max_consecutive_failures),
        "autoRecover": bool(auto_recover),
        "maxAutoRecoveries": int(max_auto_recoveries),
    }
    return sha_bytes(canonical_json(payload).encode("utf-8"))


def compute_metrics(y: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.uint8)
    prob = np.asarray(prob, dtype=np.float64)
    pred = np.asarray(pred, dtype=bool)
    pos = y == 1
    neg = ~pos
    tp = int(np.count_nonzero(pos & pred))
    fp = int(np.count_nonzero(neg & pred))
    fn = int(np.count_nonzero(pos & ~pred))
    tn = int(np.count_nonzero(neg & ~pred))
    has_both = bool(pos.any() and neg.any())
    return {
        "rows": int(len(y)),
        "positives": int(pos.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "ap": float(average_precision_score(y, prob)) if pos.any() else None,
        "roc_auc": float(roc_auc_score(y, prob)) if has_both else None,
    }


def compute_paired_changes(
    y: np.ndarray,
    groups: np.ndarray,
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
    *,
    bootstrap_repeats: int = 1000,
    seed: int = 20260914,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.uint8)
    base_pred = np.asarray(base_pred, dtype=bool)
    cand_pred = np.asarray(cand_pred, dtype=bool)
    rose = ~base_pred & cand_pred
    fell = base_pred & ~cand_pred
    rescued = int(np.count_nonzero((y == 1) & rose))
    added_fn = int(np.count_nonzero((y == 1) & fell))
    corrected_fp = int(np.count_nonzero((y == 0) & fell))
    added_fp = int(np.count_nonzero((y == 0) & rose))

    base_f1 = float(f1_score(y, base_pred, zero_division=0))
    cand_f1 = float(f1_score(y, cand_pred, zero_division=0))
    base_rec = float(recall_score(y, base_pred, zero_division=0))
    cand_rec = float(recall_score(y, cand_pred, zero_division=0))
    base_prec = float(precision_score(y, base_pred, zero_division=0))
    cand_prec = float(precision_score(y, cand_pred, zero_division=0))

    ci95 = None
    group_arr = np.asarray(groups).astype(str)
    unique, inverse = np.unique(group_arr, return_inverse=True)
    gcount = len(unique)
    if gcount >= 5 and bootstrap_repeats > 0:
        pos = y == 1
        btp = np.bincount(inverse, weights=(pos & base_pred), minlength=gcount)
        bfp = np.bincount(inverse, weights=((~pos) & base_pred), minlength=gcount)
        ctp = np.bincount(inverse, weights=(pos & cand_pred), minlength=gcount)
        cfp = np.bincount(inverse, weights=((~pos) & cand_pred), minlength=gcount)
        gpos = np.bincount(inverse, weights=pos, minlength=gcount)
        rng = np.random.default_rng(seed)
        diffs = np.empty(bootstrap_repeats, dtype=np.float64)
        probs = np.full(gcount, 1.0 / gcount, dtype=np.float64)
        batch = max(1, min(200, 1_500_000 // max(gcount, 1)))
        for start in range(0, bootstrap_repeats, batch):
            stop = min(bootstrap_repeats, start + batch)
            mult = rng.multinomial(gcount, probs, size=stop - start)
            p_sum = mult @ gpos
            b_tp, b_fp = mult @ btp, mult @ bfp
            c_tp, c_fp = mult @ ctp, mult @ cfp
            b_f1 = np.divide(2.0 * b_tp, p_sum + b_tp + b_fp, out=np.zeros_like(p_sum), where=(p_sum + b_tp + b_fp) > 0)
            c_f1 = np.divide(2.0 * c_tp, p_sum + c_tp + c_fp, out=np.zeros_like(p_sum), where=(p_sum + c_tp + c_fp) > 0)
            diffs[start:stop] = c_f1 - b_f1
        ci95 = [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]

    return {
        "delta_f1": cand_f1 - base_f1,
        "delta_recall": cand_rec - base_rec,
        "delta_precision": cand_prec - base_prec,
        "delta_fp": added_fp - corrected_fp,
        "delta_fn": added_fn - rescued,
        "corrected_fp": corrected_fp,
        "added_fp": added_fp,
        "rescued_positive": rescued,
        "added_fn": added_fn,
        "ci95": ci95,
    }


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _inspect_replication_seeds(private_dir: Path) -> dict[str, dict[str, Any]]:
    status: dict[str, dict[str, Any]] = {}
    for seed in REPLICATION_SEEDS:
        routing_path = private_dir / "esur-lab-heterogeneous-routing-v1" / seed / "routing-oof.npz"
        final_fold1 = private_dir / "semester-esur-final-v1" / seed / "fusion-fold-01.npz"
        st1_fold1 = private_dir / "esur-r1-nested-stacking-v1" / seed / "e36badd2f44c9abc" / "outer-folds" / "fold-1.npz"
        available: list[str] = []
        missing: list[str] = []
        if routing_path.is_file():
            available.append("R1_baseline")
        else:
            missing.append("R1 基準分流快取（routing-oof.npz）")
        if final_fold1.is_file():
            try:
                names = set(_read_npz(final_fold1)["names"].astype(str).tolist())
                for src, alias in (("LightGBM", "lightgbm_b"), ("F3-I1-3", "catboost_f3_i1"), ("B-3", "catboost_b"), ("M2", "catboost_m2")):
                    if src in names:
                        available.append(alias)
                    else:
                        missing.append(f"{alias}（{src}）")
            except (OSError, KeyError, ValueError):
                missing.append("semester-esur-final-v1 折級快取無法讀取")
        else:
            missing.append("semester-esur-final-v1 折級快取（lightgbm_b／catboost_f3_i1／catboost_b／catboost_m2）")
        if st1_fold1.is_file():
            available.extend(["catboost_k4(lab_plus)", "tabpfn_fast_k2(lab_plus)"])
        else:
            missing.append("LAB+ 內層快取（catboost_k4、tabpfn_fast_k2）")
        missing.append("tabicl_t3 內外折快取（目前僅 20260914）")
        status[seed] = {
            "seed": seed,
            "role": "凍結後複驗種子（僅供方案凍結後複驗，不參與主探索）",
            "availableModels": available,
            "missingCaches": missing,
        }
    return status


def load_real_r1_bundle(private_dir: Path | None = None, seed: str = PRIMARY_SEED) -> ExploreBundle:
    """Load verified read-only R1 baseline + aligned inner/outer OOF caches from local private cache."""
    if seed != PRIMARY_SEED:
        raise ExploreError("SEED_RESERVED_FOR_REPLICATION", f"主探索僅允許使用主分折 {PRIMARY_SEED}；{seed} 保留給凍結後複驗。")
    root = Path(private_dir) if private_dir is not None else Path(os.environ.get("LOCALAPPDATA", "")) / "SurgeryRiskPredictor"
    route_path = root / "esur-lab-heterogeneous-routing-v1" / seed / "routing-oof.npz"
    if not route_path.is_file():
        raise ExploreError("MISSING_R1_BASELINE_CACHE", f"找不到主分折 {seed} 的 R1 基準 OOF 快取。")

    route = _read_npz(route_path)
    truth = np.asarray(route["truth"], dtype=np.uint8)
    groups = np.asarray(route["group_sha256"]).astype(str)
    folds = np.asarray(route["folds"], dtype=np.int8)
    lab = np.asarray(route["lab"], dtype=bool)
    r1_prob = np.asarray(route["R1_p"], dtype=np.float64)
    r1_thresh = np.asarray(route["R1_t"], dtype=np.float64)
    r1_pred = np.asarray(route["R1_prediction"], dtype=bool)

    n = len(truth)
    masks: dict[str, np.ndarray] = {
        "all": np.ones(n, dtype=bool),
        "lab_plus": lab.copy(),
        "lab_minus": ~lab,
    }
    issues: list[dict[str, str]] = []

    # Optional trauma subgroup masks (verified alignment against truth/folds/lab)
    trauma_path = root / "esur-causilo-trauma-r3a-20260914-v1" / "outer-oof.npz"
    if trauma_path.is_file():
        try:
            t_arc = _read_npz(trauma_path)
            if (
                np.array_equal(t_arc["truth"], truth)
                and np.array_equal(t_arc["folds"], folds)
                and "target" in t_arc
                and t_arc["target"].shape == (n,)
                and np.all(np.isin(t_arc["target"], [0, 1]))
            ):
                trauma_mask = (t_arc["target"] == 1) & lab
                if int(trauma_mask.sum()) > 0 and int((lab & ~trauma_mask).sum()) > 0:
                    masks["trauma"] = trauma_mask
                    masks["outside_trauma"] = lab & ~trauma_mask
        except (OSError, KeyError, ValueError):
            issues.append({"cache": "trauma_masks", "detail": "創傷三區遮罩快取不可用，略過 trauma／outside_trauma 分群。"})

    models: dict[str, FoldModelCache] = {}
    all_scopes = tuple(masks.keys())
    lab_plus_scopes = tuple(s for s in ("lab_plus", "trauma", "outside_trauma") if s in masks)

    # 1. LAB+ inner+outer OOF caches for catboost_k4 & tabpfn_fast_k2 (no inner subfold IDs -> calibration unavailable)
    st1_dir = root / "esur-r1-nested-stacking-v1" / seed / "e36badd2f44c9abc" / "outer-folds"
    if all((st1_dir / f"fold-{f}.npz").is_file() for f in range(1, 6)):
        try:
            k4_in, k4_out, fast_in, fast_out = {}, {}, {}, {}
            for fold in range(1, 6):
                arc = _read_npz(st1_dir / f"fold-{fold}.npz")
                train_lab = np.asarray(arc["base_oof_train_rows"], dtype=np.int64)
                valid_lab = np.asarray(arc["lab_query_index"], dtype=np.int64)
                expected_train_lab = np.flatnonzero(lab & (folds != fold))
                expected_valid_lab = np.flatnonzero(lab & (folds == fold))
                if not np.array_equal(train_lab, expected_train_lab) or not np.array_equal(valid_lab, expected_valid_lab):
                    raise ValueError(f"ST1 fold {fold} row alignment mismatch")
                base_train = np.asarray(arc["base_oof_train_lab"], dtype=np.float64)
                k4_in[fold] = (train_lab, base_train[:, 0])
                fast_in[fold] = (train_lab, base_train[:, 1])
                k4_out[fold] = (valid_lab, np.asarray(arc["outer_base_k4"], dtype=np.float64))
                fast_out[fold] = (valid_lab, np.asarray(arc["outer_base_fast"], dtype=np.float64))
            models["catboost_k4"] = FoldModelCache(
                "catboost_k4", "CatBoost K4（LAB+ 內外折快取）", "CatBoost", seed,
                lab_plus_scopes, lab_plus_scopes, k4_in, k4_out, "esur-r1-nested-stacking-v1",
                calibration_provenance="missing_inner_subfold",
                calibration_unavailable_code="CALIBRATION_PROVENANCE_UNVERIFIED",
            )
            models["tabpfn_fast_k2"] = FoldModelCache(
                "tabpfn_fast_k2", "TabPFN Fast K2（LAB+ 內外折快取）", "TabPFN Fast", seed,
                lab_plus_scopes, lab_plus_scopes, fast_in, fast_out, "esur-r1-nested-stacking-v1",
                calibration_provenance="missing_inner_subfold",
                calibration_unavailable_code="CALIBRATION_PROVENANCE_UNVERIFIED",
            )
            issues.append({
                "cache": "catboost_k4 / tabpfn_fast_k2",
                "detail": "僅具 LAB+ 內外折快取（無 LAB− 內層快取），且未保存內層子折與雙層隔離校準證據；可使用未校準融合與門檻，不開放 calibrate_scores。",
            })
        except (OSError, KeyError, ValueError):
            issues.append({"cache": "esur-r1-nested-stacking-v1", "detail": "catboost_k4／tabpfn_fast_k2 折級快取核對失敗或缺失。"})
    else:
        issues.append({"cache": "esur-r1-nested-stacking-v1", "detail": "缺少 catboost_k4／tabpfn_fast_k2 的 5 折內層 OOF 快取。"})

    # 2. Full-cohort inner+outer OOF caches from semester-esur-final-v1/{seed} (no inner subfold IDs -> calibration unavailable)
    final_dir = root / "semester-esur-final-v1" / seed
    final_targets = (
        ("LightGBM", "lightgbm_b", "LightGBM B（全資料內外折快取）", "LightGBM"),
        ("F3-I1-3", "catboost_f3_i1", "CatBoost F3-I1（全資料內外折快取）", "CatBoost"),
        ("B-3", "catboost_b", "CatBoost B（全資料內外折快取）", "CatBoost"),
        ("M2", "catboost_m2", "CatBoost M2 分流（全資料內外折快取）", "CatBoost"),
    )
    if all((final_dir / f"fusion-fold-{f:02d}.npz").is_file() for f in range(1, 6)):
        try:
            oof_arc = _read_npz(final_dir / "fusion-oof.npz") if (final_dir / "fusion-oof.npz").is_file() else None
            if oof_arc is not None:
                if (
                    not np.array_equal(oof_arc["truth"], truth)
                    or not np.array_equal(oof_arc["fold"], folds)
                    or not np.array_equal(oof_arc["lab"], lab)
                    or not _same_patient_partition(groups, oof_arc["group"])
                ):
                    raise ValueError("semester-esur-final-v1 alignment mismatch")
            per_model: dict[str, tuple[dict[int, Any], dict[int, Any]]] = {
                mid: ({}, {}) for _, mid, _, _ in final_targets
            }
            for fold in range(1, 6):
                f_arc = _read_npz(final_dir / f"fusion-fold-{fold:02d}.npz")
                train_idx = np.asarray(f_arc["train"], dtype=np.int64)
                valid_idx = np.asarray(f_arc["valid"], dtype=np.int64)
                expected_train = np.flatnonzero(folds != fold)
                expected_valid = np.flatnonzero(folds == fold)
                if not np.array_equal(train_idx, expected_train) or not np.array_equal(valid_idx, expected_valid):
                    raise ValueError(f"final-v1 fold {fold} row alignment mismatch")
                names = f_arc["names"].astype(str).tolist()
                for src_name, mid, _, _ in final_targets:
                    if src_name not in names:
                        continue
                    idx = names.index(src_name)
                    per_model[mid][0][fold] = (train_idx, np.asarray(f_arc["inner_probability"][idx], dtype=np.float64))
                    per_model[mid][1][fold] = (valid_idx, np.asarray(f_arc["probability"][idx], dtype=np.float64))
            for _, mid, label, family in final_targets:
                inner_d, outer_d = per_model[mid]
                if len(inner_d) == 5 and len(outer_d) == 5:
                    models[mid] = FoldModelCache(
                        mid, label, family, seed, all_scopes, all_scopes, inner_d, outer_d, "semester-esur-final-v1",
                        calibration_provenance="missing_inner_subfold",
                        calibration_unavailable_code="CALIBRATION_PROVENANCE_UNVERIFIED",
                    )
            issues.append({
                "cache": "semester-esur-final-v1",
                "detail": "lightgbm_b／catboost_f3_i1／catboost_b／catboost_m2 缺少內層子折與雙層隔離校準證據；可使用未校準融合與門檻，不開放 calibrate_scores。",
            })
        except (OSError, KeyError, ValueError):
            issues.append({"cache": "semester-esur-final-v1", "detail": "全資料折級快取（LightGBM／CatBoost F3-I1／B／M2）核對失敗。"})
    else:
        issues.append({"cache": "semester-esur-final-v1", "detail": f"缺少 {seed} 的全資料 5 折 OOF 快取。"})

    # 3. Full-cohort inner+outer OOF cache for TabICLv2 T3
    # Even though outer-XX-inner-01..03.npz are patient-disjoint inner 3-fold splits, they are single-level inner OOF:
    # the scores on inner fold ~k were produced by upstream models trained using fold k's labels, so cross-fitting a
    # calibrator on ~k to predict k cannot prove upstream label isolation -> mark calibration unavailable!
    t3_dir = root / "esur-tabicl-v2-standalone-20261127" / "T3"
    t3_ok = all(
        (t3_dir / f"outer-{f:02d}.npz").is_file()
        and all((t3_dir / f"outer-{f:02d}-inner-{k:02d}.npz").is_file() for k in range(1, 4))
        for f in range(1, 6)
    )
    if t3_ok:
        try:
            t3_in, t3_out = {}, {}
            for fold in range(1, 6):
                expected_train = np.flatnonzero(folds != fold)
                expected_valid = np.flatnonzero(folds == fold)
                inner_full = np.full(n, np.nan, dtype=np.float64)
                inner_sub_full = np.zeros(n, dtype=np.int8)
                seen = np.zeros(n, dtype=np.uint8)
                for k in range(1, 4):
                    ia = _read_npz(t3_dir / f"outer-{fold:02d}-inner-{k:02d}.npz")
                    q = np.asarray(ia["valid_indices"], dtype=np.int64)
                    inner_full[q] = np.asarray(ia["probability"], dtype=np.float64)
                    inner_sub_full[q] = k
                    seen[q] += 1
                if not np.all(seen[expected_train] == 1) or not np.all(seen[expected_valid] == 0):
                    raise ValueError(f"T3 inner coverage mismatch on fold {fold}")
                _verify_patient_fold_isolation(groups[expected_train], inner_sub_full[expected_train])
                oa = _read_npz(t3_dir / f"outer-{fold:02d}.npz")
                vq = np.asarray(oa["valid_indices"], dtype=np.int64)
                if not np.array_equal(vq, expected_valid):
                    raise ValueError(f"T3 outer query mismatch on fold {fold}")
                t3_in[fold] = (expected_train, inner_full[expected_train])
                t3_out[fold] = (expected_valid, np.asarray(oa["probability"], dtype=np.float64))
            models["tabicl_t3"] = FoldModelCache(
                "tabicl_t3", "TabICLv2 T3（全資料內外折快取）", "TabICLv2", seed,
                all_scopes, all_scopes, t3_in, t3_out, "esur-tabicl-v2-standalone-20261127",
                calibration_provenance="single_level_inner_oof",
                calibration_unavailable_code="CALIBRATION_PROVENANCE_UNVERIFIED",
            )
            issues.append({
                "cache": "tabicl_t3",
                "detail": "僅具單層內三折 OOF（校準訓練側 ~k 的上游基礎模型已看過 k 折標籤），無法證明校準交叉擬合完全隔離；不開放 calibrate_scores，允許未校準使用。",
            })
        except (OSError, KeyError, ValueError):
            issues.append({"cache": "tabicl_t3", "detail": "TabICLv2 T3 內外折快取核對失敗。"})
    else:
        issues.append({"cache": "tabicl_t3", "detail": "缺少 TabICLv2 T3 完整 5×3 內外折快取。"})

    data_fp = sha_bytes((sha_array(truth) + sha_array(groups) + sha_array(lab)).encode("ascii"))
    split_fp = sha_bytes((seed + ":" + sha_array(folds)).encode("ascii"))
    bundle = ExploreBundle(
        baseline_id="R1",
        baseline_name="R1｜原分流（20260914 凍結基準）",
        seed=seed,
        source_kind="real_r1",
        data_fingerprint=data_fp,
        split_fingerprint=split_fp,
        truth=truth,
        groups=groups,
        folds=folds,
        lab=lab,
        masks=masks,
        r1_prob=r1_prob,
        r1_thresh=r1_thresh,
        r1_pred=r1_pred,
        models=models,
        cache_issues=issues,
        replication_status=_inspect_replication_seeds(root),
    )
    bundle.validate_integrity()
    return bundle


def create_synthetic_oof_bundle(
    path: Path,
    *,
    seed: str = PRIMARY_SEED,
    n_rows: int = 300,
    include_verified_calibration: bool = False,
) -> Path:
    """Generate a deterministic, fully aligned artificial OOF bundle for unit/E2E tests (zero real patient data)."""
    rng = np.random.default_rng(20260914)
    # 150 distinct synthetic patients, 2 visits each, assigned deterministically to 5 folds (30 patients/fold)
    patient_ids = np.array([f"syn-pt-{i // 2:04d}" for i in range(n_rows)], dtype="U16")
    folds = np.array([((i // 2) % 5) + 1 for i in range(n_rows)], dtype=np.int8)
    # Distribute LAB+ (~67%) and LAB- (~33%) evenly across all 5 folds (coprime with 5)
    lab = np.array([((i // 2) % 3) != 2 for i in range(n_rows)], dtype=bool)
    truth = np.zeros(n_rows, dtype=np.uint8)
    for i in range(n_rows):
        if lab[i]:
            truth[i] = 1 if (i % 3 == 0) else 0
        else:
            truth[i] = 1 if (i % 19 == 0) else 0

    # Baseline R1: good recall, noticeable false positives in LAB+ (~22 FP in LAB+)
    r1_prob = np.where(truth == 1, rng.uniform(0.58, 0.92, n_rows), rng.uniform(0.08, 0.45, n_rows))
    lab_neg_idx = np.flatnonzero(lab & (truth == 0))
    fp_idx = lab_neg_idx[: min(22, len(lab_neg_idx))]
    r1_prob[fp_idx] = rng.uniform(0.56, 0.72, len(fp_idx))
    r1_thresh = np.full(n_rows, 0.50, dtype=np.float64)
    r1_pred = r1_prob >= r1_thresh

    # Model 1: catboost_k4 (similar to R1 on LAB+, slight jitter)
    k4_outer = np.clip(r1_prob + rng.normal(0.0, 0.03, n_rows), 0.01, 0.99)
    # Model 2: lightgbm_b (fixes most of R1's LAB+ FPs while keeping positives high)
    prec_outer = np.where(truth == 1, rng.uniform(0.65, 0.95, n_rows), rng.uniform(0.05, 0.35, n_rows))
    prec_outer[fp_idx[:16]] = rng.uniform(0.12, 0.30, min(16, len(fp_idx)))
    # Model 3: tabicl_t3 (kills FPs, BUT also drops many true positives -> reduces FP at heavy Recall/FN cost)
    harsh_outer = np.where(truth == 1, rng.uniform(0.28, 0.75, n_rows), rng.uniform(0.04, 0.25, n_rows))
    pos_lab_idx = np.flatnonzero(lab & (truth == 1))
    harsh_outer[pos_lab_idx[:18]] = rng.uniform(0.15, 0.32, min(18, len(pos_lab_idx)))

    arrays: dict[str, np.ndarray] = {
        "truth": truth,
        "groups": patient_ids,
        "folds": folds,
        "lab": lab,
        "r1_prob": r1_prob,
        "r1_thresh": r1_thresh,
        "r1_pred": r1_pred,
    }
    meta_models = []
    specs = [
        ("catboost_k4", "CatBoost K4（人工 OOF）", "CatBoost", ("lab_plus",), k4_outer, include_verified_calibration, 0),
        ("lightgbm_b", "LightGBM B（人工精準輔助）", "LightGBM", ("all", "lab_plus", "lab_minus"), prec_outer, include_verified_calibration, 0),
        ("tabicl_t3", "TabICLv2 T3（人工保守濾波）", "TabICLv2", ("all", "lab_plus", "lab_minus"), harsh_outer, False, 0),
    ]
    if include_verified_calibration:
        # Also include a model with an incompatible patient calibration partition to test blend mismatch rejection
        specs.append(
            ("cal_alt_partition", "Alt Partition Model（人工異質內折）", "CatBoost", ("all", "lab_plus", "lab_minus"), prec_outer, True, 1)
        )

    for model_id, display_name, family, scopes, outer_vec, has_cal, partition_offset in specs:
        for fold in range(1, 6):
            scope_mask = lab if scopes == ("lab_plus",) else np.ones(n_rows, dtype=bool)
            train_idx = np.flatnonzero(scope_mask & (folds != fold))
            valid_idx = np.flatnonzero(scope_mask & (folds == fold))
            inner_vec = np.clip(outer_vec[train_idx] + rng.normal(0.0, 0.015, len(train_idx)), 0.01, 0.99)
            arrays[f"{model_id}__fold{fold}__train_idx"] = train_idx
            arrays[f"{model_id}__fold{fold}__inner_p"] = inner_vec
            arrays[f"{model_id}__fold{fold}__valid_idx"] = valid_idx
            arrays[f"{model_id}__fold{fold}__outer_p"] = outer_vec[valid_idx]

            if has_cal:
                # Deterministic strictly patient-grouped 3-fold calibration partition inside outer-fold train rows
                # Derive cal_fold_id from global patient list so LAB+-only & full-cohort models share compatible LAB+ partitions
                all_train_patients = sorted(set(patient_ids[folds != fold].tolist()))
                p_to_k = {p: ((idx + partition_offset) % 3) + 1 for idx, p in enumerate(all_train_patients)}
                cal_ids = np.array([p_to_k[p] for p in patient_ids[train_idx]], dtype=np.int8)
                for k in (1, 2, 3):
                    val_mask = cal_ids == k
                    fit_mask = ~val_mask
                    fit_rows = train_idx[fit_mask]
                    val_rows = train_idx[val_mask]
                    # Fit scores simulated as independently nested sub-OOF scores (never touching val_rows labels)
                    fit_scores = np.clip(inner_vec[fit_mask] + rng.normal(0.0, 0.005, int(fit_mask.sum())), 0.01, 0.99)
                    val_scores = inner_vec[val_mask]
                    arrays[f"{model_id}__fold{fold}__cal{k}__fit_idx"] = fit_rows
                    arrays[f"{model_id}__fold{fold}__cal{k}__fit_p"] = fit_scores
                    arrays[f"{model_id}__fold{fold}__cal{k}__val_idx"] = val_rows
                    arrays[f"{model_id}__fold{fold}__cal{k}__val_p"] = val_scores

        meta_models.append({
            "id": model_id,
            "name": display_name,
            "family": family,
            "seed": seed,
            "scopes_inner": list(scopes),
            "scopes_outer": list(scopes),
            "source_tag": "synthetic_oof",
            "calibration_provenance": "isolated_nested_inner" if has_cal else "missing_inner_subfold",
            "calibration_unavailable_code": "" if has_cal else "CALIBRATION_PROVENANCE_UNVERIFIED",
            "calibration_folds": [1, 2, 3] if has_cal else [],
        })

    meta = {
        "baseline_id": "R1",
        "baseline_name": "R1｜人工驗收基準（synthetic OOF）",
        "seed": seed,
        "models": meta_models,
        "cache_issues": [
            {"cache": "catboost_k4", "detail": "人工測試情境：僅具 LAB+ 內層快取，無 LAB− 內層快取。"},
        ],
    }
    arrays["__meta_json__"] = np.array(json.dumps(meta, ensure_ascii=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def load_synthetic_oof_bundle(path: Path) -> ExploreBundle:
    if not path.is_file():
        raise ExploreError("MISSING_SYNTHETIC_CACHE", "找不到人工測試 OOF 快取檔。")
    arc = _read_npz(path)
    meta = json.loads(str(arc["__meta_json__"]))
    truth = np.asarray(arc["truth"], dtype=np.uint8)
    groups = np.asarray(arc["groups"]).astype(str)
    folds = np.asarray(arc["folds"], dtype=np.int8)
    lab = np.asarray(arc["lab"], dtype=bool)
    r1_prob = np.asarray(arc["r1_prob"], dtype=np.float64)
    r1_thresh = np.asarray(arc["r1_thresh"], dtype=np.float64)
    r1_pred = np.asarray(arc["r1_pred"], dtype=bool)
    n = len(truth)
    masks = {"all": np.ones(n, dtype=bool), "lab_plus": lab.copy(), "lab_minus": ~lab}
    models: dict[str, FoldModelCache] = {}
    for spec in meta["models"]:
        mid = spec["id"]
        in_d, out_d = {}, {}
        cal_slices: dict[int, tuple[CalibrationFoldSlice, ...]] = {}
        cal_ks = spec.get("calibration_folds") or []
        for fold in range(1, 6):
            in_d[fold] = (
                np.asarray(arc[f"{mid}__fold{fold}__train_idx"], dtype=np.int64),
                np.asarray(arc[f"{mid}__fold{fold}__inner_p"], dtype=np.float64),
            )
            out_d[fold] = (
                np.asarray(arc[f"{mid}__fold{fold}__valid_idx"], dtype=np.int64),
                np.asarray(arc[f"{mid}__fold{fold}__outer_p"], dtype=np.float64),
            )
            if cal_ks:
                slices_for_fold = []
                for k in cal_ks:
                    slices_for_fold.append(
                        CalibrationFoldSlice(
                            cal_fold_id=int(k),
                            fit_indices=np.asarray(arc[f"{mid}__fold{fold}__cal{k}__fit_idx"], dtype=np.int64),
                            fit_scores=np.asarray(arc[f"{mid}__fold{fold}__cal{k}__fit_p"], dtype=np.float64),
                            valid_indices=np.asarray(arc[f"{mid}__fold{fold}__cal{k}__val_idx"], dtype=np.int64),
                            valid_scores=np.asarray(arc[f"{mid}__fold{fold}__cal{k}__val_p"], dtype=np.float64),
                        )
                    )
                cal_slices[fold] = tuple(slices_for_fold)
        prov = str(spec.get("calibration_provenance", "missing_inner_subfold"))
        unavail = str(spec.get("calibration_unavailable_code", "" if prov == "isolated_nested_inner" else "CALIBRATION_PROVENANCE_UNVERIFIED"))
        models[mid] = FoldModelCache(
            mid, spec["name"], spec["family"], str(spec["seed"]),
            tuple(spec["scopes_inner"]), tuple(spec["scopes_outer"]),
            in_d, out_d, spec.get("source_tag", "synthetic_oof"),
            calibration_provenance=prov,
            calibration_unavailable_code=unavail,
            calibration_slices_by_fold=cal_slices,
        )
    data_fp = sha_bytes((sha_array(truth) + sha_array(groups) + sha_array(lab)).encode("ascii"))
    split_fp = sha_bytes((str(meta["seed"]) + ":" + sha_array(folds)).encode("ascii"))
    bundle = ExploreBundle(
        baseline_id=meta["baseline_id"],
        baseline_name=meta["baseline_name"],
        seed=str(meta["seed"]),
        source_kind="synthetic",
        data_fingerprint=data_fp,
        split_fingerprint=split_fp,
        truth=truth,
        groups=groups,
        folds=folds,
        lab=lab,
        masks=masks,
        r1_prob=r1_prob,
        r1_thresh=r1_thresh,
        r1_pred=r1_pred,
        models=models,
        cache_issues=meta.get("cache_issues", []),
        replication_status={
            s: {"seed": s, "role": "凍結後複驗種子（人工情境未建置）", "availableModels": [], "missingCaches": ["人工情境僅含主分折"]}
            for s in REPLICATION_SEEDS
        },
    )
    bundle.validate_integrity()
    return bundle


def select_threshold_exact(
    y_train: np.ndarray,
    scores_train: np.ndarray,
    *,
    objective: str = "max_f1",
    min_recall: float | None = None,
    beta: float = 1.0,
    min_precision: float | None = None,
    min_f1: float | None = None,
    max_grid_points: int | None = None,
) -> dict[str, Any]:
    """Select full-precision classification threshold strictly over inner training OOF scores.

    - Evaluates exact tied-score groups for rule `score >= threshold`.
    - NEVER silently falls back to unconstrained F1 when a hard precision/recall constraint is infeasible.
    - Explicitly distinguishes exhaustive check (`THRESHOLD_INFEASIBLE_EXHAUSTIVE`) from finite grid (`THRESHOLD_INFEASIBLE_GRID`).
    - Deterministic tie-breaking when objective scores tie within 1e-12:
      1) higher F1, 2) higher Precision, 3) higher Recall, 4) closer to 0.5, 5) higher threshold.
    """
    y = np.asarray(y_train, dtype=np.uint8)
    s = np.asarray(scores_train, dtype=np.float64)
    if len(y) == 0 or len(y) != len(s):
        raise ExploreError("THRESHOLD_INFEASIBLE_EXHAUSTIVE", "內層 OOF 樣本為空，無法挑選門檻。")
    pos_total = int(np.count_nonzero(y == 1))
    if pos_total == 0:
        raise ExploreError(
            "THRESHOLD_INFEASIBLE_EXHAUSTIVE",
            "內層訓練側無陽性案例，無法合法挑選分類門檻。",
            summary={"reason": "no_positives", "exhaustive_checked": True},
        )

    # Sort scores descending so prefix sums give exact TP/FP for `s >= thr` at every distinct score
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Boundary indices: the LAST element of each tied-score group (since `s >= thr` includes all ties)
    group_end = np.flatnonzero(np.r_[s_sorted[:-1] != s_sorted[1:], True])
    unique_desc = s_sorted[group_end]
    tp_all = np.cumsum(y_sorted == 1, dtype=np.int64)[group_end]
    fp_all = np.cumsum(y_sorted == 0, dtype=np.int64)[group_end]

    search_mode = "exhaustive"
    if max_grid_points is not None and len(unique_desc) > max_grid_points:
        search_mode = "grid"
        idx_pick = np.unique(np.linspace(0, len(unique_desc) - 1, max_grid_points, dtype=np.int64))
        unique_desc = unique_desc[idx_pick]
        tp_all = tp_all[idx_pick]
        fp_all = fp_all[idx_pick]

    fn_all = pos_total - tp_all
    pred_pos = tp_all + fp_all
    prec_all = np.divide(tp_all, pred_pos, out=np.zeros(len(tp_all), dtype=np.float64), where=pred_pos > 0)
    rec_all = tp_all.astype(np.float64) / float(pos_total)
    denom_f1 = (2 * tp_all + fp_all + fn_all).astype(np.float64)
    f1_all = np.divide(2.0 * tp_all, denom_f1, out=np.zeros(len(tp_all), dtype=np.float64), where=denom_f1 > 0)

    floor_val: float | None = None
    if objective == "max_f1":
        feasible = np.ones(len(unique_desc), dtype=bool)
        obj_all = f1_all
    elif objective == "f1_with_min_recall":
        floor_val = 0.65 if min_recall is None else float(min_recall)
        feasible = rec_all >= (floor_val - 1e-12)
        obj_all = f1_all
    elif objective == "max_recall":
        feasible = np.ones(len(unique_desc), dtype=bool) if min_recall is None else rec_all >= min_recall - 1e-12
        obj_all = rec_all
    elif objective == "precision_floor":
        floor_val = 0.65 if min_precision is None else float(min_precision)
        feasible = (pred_pos > 0) & (prec_all >= (floor_val - 1e-12))
        obj_all = f1_all
    elif objective == "fbeta":
        beta2 = float(beta) * float(beta)
        feasible = np.ones(len(unique_desc), dtype=bool)
        denom_fb = beta2 * prec_all + rec_all
        obj_all = np.divide((1.0 + beta2) * prec_all * rec_all, denom_fb, out=np.zeros(len(tp_all), dtype=np.float64), where=denom_fb > 0)
    else:
        raise ExploreError("INVALID_THRESHOLD_OBJECTIVE", f"不支援的門檻目標：{objective}")

    if min_f1 is not None:
        feasible &= f1_all >= min_f1 - 1e-12
    feasible_idx = np.flatnonzero(feasible)
    if len(feasible_idx) == 0:
        code = "THRESHOLD_INFEASIBLE_EXHAUSTIVE" if search_mode == "exhaustive" else "THRESHOLD_INFEASIBLE_GRID"
        max_prec = float(np.max(prec_all)) if len(prec_all) else 0.0
        max_rec = float(np.max(rec_all)) if len(rec_all) else 0.0
        detail_label = "完整候選門檻已窮舉證實無解" if search_mode == "exhaustive" else "有限門檻網格內無可行解"
        floor_label = f"要求 >= {floor_val:.4f}；" if floor_val is not None else ""
        f1_label = f"最低 F1 {min_f1:.4f}；" if min_f1 is not None else ""
        raise ExploreError(
            code,
            f"內層 OOF 無法滿足 {objective} 硬限制（{floor_label}{f1_label}{detail_label}，內層最高 Precision={max_prec:.4f}、最高 Recall={max_rec:.4f}）。",
            summary={
                "objective": objective,
                "requested_floor": floor_val,
                "max_achievable_precision": round(max_prec, 6),
                "max_achievable_recall": round(max_rec, 6),
                "search_mode": search_mode,
                "candidates_checked": int(len(unique_desc)),
            },
        )

    best_i = int(feasible_idx[0])
    for idx in feasible_idx[1:]:
        i = int(idx)
        cur_obj, best_obj = float(obj_all[i]), float(obj_all[best_i])
        if cur_obj > best_obj + 1e-12:
            best_i = i
            continue
        if abs(cur_obj - best_obj) > 1e-12:
            continue
        # Deterministic tie-breaking
        cur_key = (
            round(float(f1_all[i]), 12),
            round(float(prec_all[i]), 12),
            round(float(rec_all[i]), 12),
            -abs(float(unique_desc[i]) - 0.5),
            float(unique_desc[i]),
        )
        best_key = (
            round(float(f1_all[best_i]), 12),
            round(float(prec_all[best_i]), 12),
            round(float(rec_all[best_i]), 12),
            -abs(float(unique_desc[best_i]) - 0.5),
            float(unique_desc[best_i]),
        )
        if cur_key > best_key:
            best_i = i

    return {
        "threshold": float(unique_desc[best_i]),  # FULL IEEE-754 float64 precision!
        "objective": objective,
        "constraint_floor": floor_val,
        "inner_feasible": True,
        "inner_precision": float(prec_all[best_i]),
        "inner_recall": float(rec_all[best_i]),
        "inner_f1": float(f1_all[best_i]),
        "inner_tp": int(tp_all[best_i]),
        "inner_fp": int(fp_all[best_i]),
        "inner_fn": int(fn_all[best_i]),
        "search_mode": search_mode,
        "candidates_checked": int(len(unique_desc)),
    }


def proposal_fingerprint(bundle: ExploreBundle, proposal: dict[str, Any]) -> str:
    """Deterministic fingerprint over data, split, cache, rules, target cohort, keep_r1_branches, and canonical steps."""
    fps = bundle.fingerprints()
    canonical_payload = {
        "baseline": bundle.baseline_id,
        "seed": bundle.seed,
        "data_fp": fps["dataFingerprint"],
        "split_fp": fps["splitFingerprint"],
        "cache_fp": fps["cacheFingerprint"],
        "rules_fp": fps["rulesFingerprint"],
        "target_cohort": proposal.get("target_cohort"),
        "keep_r1_branches": sorted(proposal.get("keep_r1_branches") or []),
        "steps": proposal.get("steps") or [],
    }
    return sha_bytes(canonical_json(canonical_payload).encode("utf-8"))


def _branch_calibration_partition_fingerprint(
    cache: FoldModelCache,
    branch_mask: np.ndarray,
) -> str:
    parts: list[str] = []
    for fold in range(1, 6):
        slices = cache.calibration_slices_by_fold.get(fold, ())
        for sl in sorted(slices, key=lambda item: item.cal_fold_id):
            fit_b = sl.fit_indices[branch_mask[sl.fit_indices]]
            val_b = sl.valid_indices[branch_mask[sl.valid_indices]]
            parts.append(f"f{fold}:k{sl.cal_fold_id}:{sha_array(fit_b)}:{sha_array(val_b)}")
    return sha_bytes("|".join(parts).encode("ascii"))


def _check_calibration_compatibility(bundle: ExploreBundle, model_ids: list[str], branch: str) -> None:
    """Verify every model has verified calibration isolation AND identical calibration fold partitions on `branch`."""
    if not model_ids:
        raise ExploreError("MISSING_CALIBRATION_CACHE", "缺少校準來源模型。")
    branch_mask = bundle.masks[branch]
    ref_fp: str | None = None
    ref_mid: str | None = None
    for mid in model_ids:
        if mid not in bundle.models:
            raise ExploreError("MISSING_CALIBRATION_CACHE", f"缺少校準來源模型快取：{mid}。")
        cache = bundle.models[mid]
        if not cache.supports_branch(branch):
            raise ExploreError(
                "MISSING_CALIBRATION_CACHE",
                f"模型 {mid} 在分支 {branch} 缺少合法內外折快取，無法校準。",
            )
        if not cache.supports_calibration:
            raise ExploreError(
                "CALIBRATION_PROVENANCE_UNVERIFIED",
                f"模型 {mid} 無法證明校準交叉擬合的病患與上游基礎模型標籤隔離（provenance={cache.calibration_provenance}），禁止執行校準；請改提未校準方案。",
                summary={"model_id": mid, "branch": branch, "provenance": cache.calibration_provenance},
            )
        cur_fp = _branch_calibration_partition_fingerprint(cache, branch_mask)
        if ref_fp is None:
            ref_fp = cur_fp
            ref_mid = mid
        elif cur_fp != ref_fp:
            raise ExploreError(
                "CALIBRATION_SOURCE_INCOMPATIBLE",
                f"融合來源 {ref_mid} 與 {mid} 在分支 {branch} 的內層校準切折不一致，無法安全對融合分數進行交叉校準；請改用未校準融合或單一相容來源。",
                summary={"branch": branch, "incompatible_models": [ref_mid, mid]},
            )


def validate_proposal(
    bundle: ExploreBundle,
    proposal: dict[str, Any],
    *,
    seen_fingerprints: set[str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Validate structure, tool names, params, cache availability, calibration isolation, anti-leakage rules, and dedup."""
    if not isinstance(proposal, dict):
        raise ExploreError("INVALID_PROPOSAL", "提案格式必須為 JSON 物件。")
    decision = proposal.get("decision")
    if decision not in ("execute", "stop"):
        raise ExploreError("INVALID_PROPOSAL", "提案 decision 必須為 execute 或 stop。")

    evidence = str(proposal.get("evidence") or "").strip()
    hypothesis = str(proposal.get("hypothesis") or "").strip()
    stop_reason = str(proposal.get("stop_reason") or "").strip()
    if decision == "stop":
        if not stop_reason:
            raise ExploreError("INVALID_PROPOSAL", "停止決策必須提供 stop_reason。")
        normalized = {
            "decision": "stop",
            "stop_reason": stop_reason,
            "evidence": evidence or stop_reason,
            "hypothesis": hypothesis or "依現有證據停止探索",
            "target_cohort": str(proposal.get("target_cohort") or "all"),
            "required_caches": list(proposal.get("required_caches") or []),
            "keep_r1_branches": list(proposal.get("keep_r1_branches") or []),
            "steps": [],
            "success_criteria": str(proposal.get("success_criteria") or ""),
            "tradeoffs": str(proposal.get("tradeoffs") or ""),
            "estimated_compute": str(proposal.get("estimated_compute") or "0 秒（停止）"),
        }
        return normalized, proposal_fingerprint(bundle, normalized)

    if not evidence or not hypothesis:
        raise ExploreError("INVALID_PROPOSAL", "執行提案必須包含觀察到的證據（evidence）與假設（hypothesis）。")

    target_cohort = str(proposal.get("target_cohort") or "all")
    if target_cohort not in bundle.masks:
        raise ExploreError("INVALID_SCOPE", f"目標族群 {target_cohort} 不在已驗證族群清單中。")

    keep_r1_raw = proposal.get("keep_r1_branches")
    if keep_r1_raw is None:
        keep_r1_raw = []
    if not isinstance(keep_r1_raw, list) or any(not isinstance(b, str) or b not in bundle.masks for b in keep_r1_raw):
        raise ExploreError("INVALID_SCOPE", "keep_r1_branches 必須為有效族群清單。")
    keep_r1 = sorted(set(keep_r1_raw))

    required_caches = proposal.get("required_caches")
    if required_caches is None:
        required_caches = []
    if not isinstance(required_caches, list) or any(not isinstance(m, str) for m in required_caches):
        raise ExploreError("INVALID_PROPOSAL", "required_caches 必須為模型代號清單。")
    for model_id in required_caches:
        if model_id not in bundle.models:
            raise ExploreError("MISSING_CACHE", f"缺少所需模型快取：{model_id}。")

    steps = proposal.get("steps")
    if not isinstance(steps, list) or not (1 <= len(steps) <= 8):
        raise ExploreError("INVALID_PROPOSAL", "steps 必須包含 1 至 8 個工具步驟。")

    normalized_steps: list[dict[str, Any]] = []
    branch_sources: dict[str, list[str]] = {}
    has_threshold: dict[str, bool] = {}

    for step in steps:
        if not isinstance(step, dict):
            raise ExploreError("INVALID_PROPOSAL", "每個工具步驟必須為 JSON 物件。")
        tool = step.get("tool")
        params = step.get("params")
        if tool not in ALLOWED_TOOLS or not isinstance(params, dict):
            raise ExploreError("INVALID_TOOL", f"未核准的工具或無效參數：{tool}。")

        if tool == "diagnose_subgroup_errors":
            scopes = params.get("scopes") or ["all", "lab_plus", "lab_minus"]
            if not isinstance(scopes, list) or not scopes or any(s not in bundle.masks for s in scopes):
                raise ExploreError("INVALID_SCOPE", "diagnose_subgroup_errors 的 scopes 包含不支援族群。")
            cmp_models = params.get("compare_models") or []
            if not isinstance(cmp_models, list) or len(cmp_models) > 4:
                raise ExploreError("INVALID_PARAMS", "compare_models 最多 4 個模型。")
            for mid in cmp_models:
                if mid not in bundle.models:
                    raise ExploreError("MISSING_CACHE", f"diagnose_subgroup_errors 參照缺少快取的模型：{mid}。")
            normalized_steps.append({"tool": tool, "params": {"scopes": list(dict.fromkeys(scopes)), "compare_models": list(dict.fromkeys(cmp_models))}})

        elif tool == "blend_scores":
            branch = str(params.get("branch") or target_cohort)
            if branch not in bundle.masks:
                raise ExploreError("INVALID_SCOPE", f"blend_scores 分支 {branch} 無效。")
            weights = params.get("weights")
            if not isinstance(weights, dict) or not (1 <= len(weights) <= 5):
                raise ExploreError("INVALID_PARAMS", "blend_scores 需要 1 至 5 個模型權重。")
            clean_weights: dict[str, float] = {}
            total_w = 0.0
            for mid, w in weights.items():
                if mid not in bundle.models:
                    raise ExploreError("MISSING_CACHE", f"blend_scores 缺少模型快取：{mid}。")
                if not bundle.models[mid].supports_branch(branch):
                    raise ExploreError(
                        "MISSING_CACHE",
                        f"模型 {mid} 缺少分支 {branch} 的合法內外折 OOF 快取（僅支援 {list(bundle.models[mid].scopes_inner)}）。",
                    )
                if not _is_finite_number(w) or float(w) < 0:
                    raise ExploreError("INVALID_PARAMS", f"模型 {mid} 權重必須為非負有限數值。")
                clean_weights[mid] = round(float(w), 6)
                total_w += float(w)
            if not math.isclose(total_w, 1.0, abs_tol=1e-4):
                raise ExploreError("INVALID_PARAMS", f"blend_scores 權重總和必須為 1.0（目前 {total_w:.4f}）。")
            norm_weights = {k: round(v / total_w, 6) for k, v in sorted(clean_weights.items())}
            branch_sources[branch] = [k for k, v in norm_weights.items() if v > 0.0]
            normalized_steps.append({"tool": tool, "params": {"branch": branch, "weights": norm_weights}})

        elif tool == "calibrate_scores":
            branch = str(params.get("branch") or target_cohort)
            if branch not in bundle.masks:
                raise ExploreError("INVALID_SCOPE", f"calibrate_scores 分支 {branch} 無效。")
            method = str(params.get("method") or "platt")
            if method not in ("platt", "isotonic"):
                raise ExploreError("INVALID_PARAMS", "calibrate_scores 僅支援 platt 或 isotonic。")
            source = str(params.get("source") or "current_blend")
            if source == "current_blend":
                if branch not in branch_sources:
                    raise ExploreError("INVALID_PARAMS", f"calibrate_scores(source='current_blend') 前必須先於分支 {branch} 執行 blend_scores。")
                src_models = branch_sources[branch]
            else:
                src_models = [source]
            _check_calibration_compatibility(bundle, src_models, branch)
            branch_sources[branch] = src_models
            normalized_steps.append({"tool": tool, "params": {"branch": branch, "method": method, "source": source}})

        elif tool == "select_inner_threshold":
            threshold_source = str(params.get("threshold_source") or "inner_oof")
            if threshold_source != "inner_oof" or params.get("use_outer_labels") is True or params.get("outer_labels") is True:
                raise ExploreError(
                    "OUTER_LABEL_LEAKAGE_BLOCKED",
                    "嚴禁使用外折標籤或外折 OOF 挑選門檻；門檻必須來自訓練側 inner_oof。",
                )
            branch = str(params.get("branch") or target_cohort)
            if branch not in bundle.masks:
                raise ExploreError("INVALID_SCOPE", f"select_inner_threshold 分支 {branch} 無效。")
            if branch not in branch_sources:
                raise ExploreError("INVALID_PARAMS", f"在分支 {branch} 選門檻前必須先產生候選分數（blend_scores 或 calibrate_scores）。")
            objective = str(params.get("objective") or "max_f1")
            if objective not in ("max_f1", "f1_with_min_recall", "fbeta", "precision_floor"):
                raise ExploreError("INVALID_PARAMS", f"不支援的門檻目標：{objective}。")
            clean_p: dict[str, Any] = {"branch": branch, "objective": objective, "threshold_source": "inner_oof"}
            if objective == "f1_with_min_recall":
                mr = params.get("min_recall", 0.65)
                if not _is_finite_number(mr) or not (0.0 <= float(mr) <= 1.0):
                    raise ExploreError("INVALID_PARAMS", "min_recall 必須介於 0 至 1。")
                clean_p["min_recall"] = round(float(mr), 4)
            elif objective == "fbeta":
                b = params.get("beta", 0.8)
                if not _is_finite_number(b) or not (0.25 <= float(b) <= 2.0):
                    raise ExploreError("INVALID_PARAMS", "beta 必須介於 0.25 至 2.0。")
                clean_p["beta"] = round(float(b), 4)
            elif objective == "precision_floor":
                mp = params.get("min_precision", 0.65)
                if not _is_finite_number(mp) or not (0.0 <= float(mp) <= 1.0):
                    raise ExploreError("INVALID_PARAMS", "min_precision 必須介於 0 至 1。")
                clean_p["min_precision"] = round(float(mp), 4)
            has_threshold[branch] = True
            normalized_steps.append({"tool": tool, "params": clean_p})

        elif tool == "evaluate_frozen_policy":
            step_keep = params.get("keep_r1_branches")
            if step_keep is None:
                step_keep = keep_r1
            if not isinstance(step_keep, list) or any(not isinstance(b, str) or b not in bundle.masks for b in step_keep):
                raise ExploreError("INVALID_SCOPE", "evaluate_frozen_policy 的 keep_r1_branches 無效。")
            if not has_threshold:
                raise ExploreError("INVALID_PARAMS", "evaluate_frozen_policy 前必須先完成 select_inner_threshold。")
            normalized_steps.append({"tool": tool, "params": {"keep_r1_branches": sorted(set(step_keep))}})

        elif tool == "paired_compare":
            baseline = str(params.get("baseline") or "R1")
            if baseline != "R1":
                raise ExploreError("INVALID_PARAMS", "第一版配對比較基準固定為 R1。")
            scopes = params.get("scopes") or ["all", "lab_plus", "lab_minus"]
            if not isinstance(scopes, list) or not scopes or any(s not in bundle.masks for s in scopes):
                raise ExploreError("INVALID_SCOPE", "paired_compare 的 scopes 包含不支援族群。")
            normalized_steps.append({"tool": tool, "params": {"baseline": "R1", "scopes": list(dict.fromkeys(scopes))}})

    normalized = {
        "decision": "execute",
        "stop_reason": "",
        "evidence": evidence,
        "hypothesis": hypothesis,
        "target_cohort": target_cohort,
        "required_caches": sorted(set(required_caches)),
        "keep_r1_branches": keep_r1,
        "steps": normalized_steps,
        "success_criteria": str(proposal.get("success_criteria") or "改善目標指標且控制代價"),
        "tradeoffs": str(proposal.get("tradeoffs") or "需核對 FP 與 Recall/FN 取捨"),
        "estimated_compute": str(proposal.get("estimated_compute") or "0 次模型重訓，純 OOF 評估"),
    }
    fp = proposal_fingerprint(bundle, normalized)
    if seen_fingerprints is not None and fp in seen_fingerprints:
        raise ExploreError("DUPLICATE_PROPOSAL", "此提案與先前已執行的方案指紋完全相同，已攔截重複實驗。")
    return normalized, fp


def _fit_apply_calibrator(method: str, fit_x: np.ndarray, fit_y: np.ndarray, pred_x: np.ndarray) -> np.ndarray:
    """Fit calibrator on fit_x/fit_y and predict strictly on disjoint pred_x (NEVER falls back to in-sample)."""
    if len(pred_x) == 0:
        return np.empty(0, dtype=np.float64)
    if len(fit_x) < 4 or len(np.unique(fit_y)) < 2:
        raise ExploreError(
            "CALIBRATION_INSUFFICIENT_CLASS",
            "校準擬合側缺少正負兩類或樣本不足，拒絕退回同批資料擬合。",
        )
    fx = np.clip(np.asarray(fit_x, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    px = np.clip(np.asarray(pred_x, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    fy = np.asarray(fit_y, dtype=np.uint8)
    if method == "platt":
        logits_fit = np.log(fx / (1.0 - fx)).reshape(-1, 1)
        logits_pred = np.log(px / (1.0 - px)).reshape(-1, 1)
        clf = LogisticRegression(C=1.0, solver="lbfgs")
        clf.fit(logits_fit, fy)
        return np.clip(clf.predict_proba(logits_pred)[:, 1], 0.0, 1.0)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(fx, fy)
    return np.clip(np.asarray(iso.transform(px), dtype=np.float64), 0.0, 1.0)


def _calibrate_branch_fold_strict(
    bundle: ExploreBundle,
    fold: int,
    branch: str,
    method: str,
    weights: dict[str, float],
    train_rows: np.ndarray,
    inner_full_scores: np.ndarray,
    valid_rows: np.ndarray,
    outer_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly patient-grouped, upstream-isolated calibration for one outer fold (zero fallbacks!)."""
    active_models = sorted(k for k, w in weights.items() if w > 0.0)
    _check_calibration_compatibility(bundle, active_models, branch)

    branch_mask = bundle.masks[branch]
    # Verify outer fold rows NEVER enter train_rows
    if np.any(bundle.folds[train_rows] == fold) or not np.all(bundle.folds[valid_rows] == fold):
        raise ExploreError("CALIBRATION_OUTER_LEAKAGE", f"第 {fold} 折校準偵測到外折資料誤入。")

    # Outer fold calibration: fit strictly on outer-fold train_rows (bundle.folds != fold), predict on valid_rows (folds == fold)
    outer_cal = _fit_apply_calibrator(method, inner_full_scores, bundle.truth[train_rows], outer_scores)

    # Inner cross-fitted calibration: use ONLY verified isolated_nested_inner slices!
    ref_slices = bundle.models[active_models[0]].calibration_slices_by_fold[fold]
    inner_cal = np.full(len(train_rows), np.nan, dtype=np.float64)
    train_pos_map = {int(r): idx for idx, r in enumerate(train_rows)}

    for sl_idx, ref_sl in enumerate(ref_slices):
        # Filter verified slice indices to target branch while preserving strict patient isolation
        fit_mask = branch_mask[ref_sl.fit_indices]
        val_mask = branch_mask[ref_sl.valid_indices]
        fit_rows = ref_sl.fit_indices[fit_mask]
        val_rows = ref_sl.valid_indices[val_mask]
        if len(val_rows) == 0:
            continue
        # Re-verify zero outer-fold rows and zero patient overlap on the branch slice
        if np.any(bundle.folds[fit_rows] == fold) or np.any(bundle.folds[val_rows] == fold):
            raise ExploreError("CALIBRATION_OUTER_LEAKAGE", f"第 {fold} 折校準分支切片誤入外折列。")
        if set(bundle.groups[fit_rows].tolist()) & set(bundle.groups[val_rows].tolist()):
            raise ExploreError("CALIBRATION_PATIENT_LEAKAGE", f"第 {fold} 折校準分支切片存在同病患跨側洩漏。")

        fit_blend = np.zeros(len(fit_rows), dtype=np.float64)
        val_blend = np.zeros(len(val_rows), dtype=np.float64)
        for mid in active_models:
            m_sl = bundle.models[mid].calibration_slices_by_fold[fold][sl_idx]
            m_fit_mask = branch_mask[m_sl.fit_indices]
            m_val_mask = branch_mask[m_sl.valid_indices]
            if not np.array_equal(m_sl.fit_indices[m_fit_mask], fit_rows) or not np.array_equal(m_sl.valid_indices[m_val_mask], val_rows):
                raise ExploreError("CALIBRATION_SOURCE_INCOMPATIBLE", f"模型 {mid} 校準切折索引與基準來源不符。")
            w = float(weights[mid])
            fit_blend += w * m_sl.fit_scores[m_fit_mask]
            val_blend += w * m_sl.valid_scores[m_val_mask]

        val_cal = _fit_apply_calibrator(method, fit_blend, bundle.truth[fit_rows], val_blend)
        for row, score_val in zip(val_rows, val_cal, strict=True):
            inner_cal[train_pos_map[int(row)]] = float(score_val)

    if not np.isfinite(inner_cal).all():
        raise ExploreError("CALIBRATION_PROVENANCE_UNVERIFIED", f"第 {fold} 折分支 {branch} 校準結果未完整覆蓋所有訓練列。")
    return inner_cal, outer_cal


def execute_proposal(
    bundle: ExploreBundle,
    proposal: dict[str, Any],
    *,
    seen_fingerprints: set[str] | None = None,
    bootstrap_repeats: int = 1000,
    on_step: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Validate and locally execute a structured AI proposal over verified OOF caches (0 model retraining)."""
    bundle.validate_integrity()
    normalized, fp = validate_proposal(bundle, proposal, seen_fingerprints=seen_fingerprints)
    if normalized["decision"] == "stop":
        return {
            "status": "stopped",
            "fingerprint": fp,
            "proposal": normalized,
            "actualParams": {},
            "toolTrace": [],
            "diagnostics": None,
            "metrics": None,
            "paired": None,
            "thresholdCheck": None,
            "evidenceTag": EVIDENCE_TAG_EXPLORE,
            "stopReason": normalized["stop_reason"],
        }

    # Per-branch working state: fold -> (train_rows, inner_scores, valid_rows, outer_scores)
    branch_scores: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    branch_weights: dict[str, dict[str, float]] = {}
    branch_thresholds: dict[str, dict[int, float]] = {}
    branch_threshold_details: dict[str, dict[int, dict[str, Any]]] = {}

    tool_trace: list[dict[str, Any]] = []
    diagnostics_out: dict[str, Any] | None = None
    metrics_out: dict[str, Any] | None = None
    paired_out: dict[str, Any] | None = None
    threshold_check_out: dict[str, Any] | None = None
    cand_prob: np.ndarray | None = None
    cand_pred: np.ndarray | None = None

    actual_params: dict[str, Any] = {
        "target_cohort": normalized["target_cohort"],
        "keep_r1_branches": normalized["keep_r1_branches"],
        "blends": {},
        "calibrations": {},
        "thresholds_by_fold": {},
    }

    for step in normalized["steps"]:
        tool = step["tool"]
        params = step["params"]
        if on_step:
            on_step(f"執行本機工具：{tool}")

        if tool == "diagnose_subgroup_errors":
            scopes = params["scopes"]
            cmp_models = params["compare_models"]
            all_fp = max(1, int(np.count_nonzero((bundle.truth == 0) & bundle.r1_pred)))
            sub_diag: dict[str, Any] = {}
            for scope in scopes:
                mask = bundle.masks[scope]
                m = compute_metrics(bundle.truth[mask], bundle.r1_prob[mask], bundle.r1_pred[mask])
                m["fp_share_of_all_fp"] = round(m["fp"] / all_fp, 4)
                sub_diag[scope] = m
            model_diag: dict[str, dict[str, float | None]] = {}
            for mid in cmp_models:
                cache = bundle.models[mid]
                full_out = np.full(len(bundle.truth), np.nan, dtype=np.float64)
                for fold in range(1, 6):
                    v_idx, v_p = cache.outer_by_fold[fold]
                    full_out[v_idx] = v_p
                model_diag[mid] = {}
                for scope in scopes:
                    mask = bundle.masks[scope]
                    if np.isfinite(full_out[mask]).all() and bundle.truth[mask].any():
                        model_diag[mid][scope] = round(float(average_precision_score(bundle.truth[mask], full_out[mask])), 5)
                    else:
                        model_diag[mid][scope] = None
            diagnostics_out = {"subgroups": sub_diag, "model_ap": model_diag}
            tool_trace.append({
                "tool": tool,
                "params": params,
                "summary": "；".join(f"{s}: FP={sub_diag[s]['fp']}, FN={sub_diag[s]['fn']}, F1={sub_diag[s]['f1']:.4f}" for s in scopes),
            })

        elif tool == "blend_scores":
            branch = params["branch"]
            weights = params["weights"]
            branch_mask = bundle.masks[branch]
            per_fold = {}
            for fold in range(1, 6):
                train_rows = np.flatnonzero(branch_mask & (bundle.folds != fold))
                valid_rows = np.flatnonzero(branch_mask & (bundle.folds == fold))
                in_blend = np.zeros(len(train_rows), dtype=np.float64)
                out_blend = np.zeros(len(valid_rows), dtype=np.float64)
                for mid, w in weights.items():
                    cache = bundle.models[mid]
                    tr_idx, tr_p = cache.inner_by_fold[fold]
                    va_idx, va_p = cache.outer_by_fold[fold]
                    tr_pos = np.searchsorted(tr_idx, train_rows)
                    if not np.array_equal(tr_idx[tr_pos], train_rows):
                        raise ExploreError("MISSING_CACHE", f"模型 {mid} 第 {fold} 折內層索引未覆蓋分支 {branch}。")
                    va_pos = np.searchsorted(va_idx, valid_rows)
                    if not np.array_equal(va_idx[va_pos], valid_rows):
                        raise ExploreError("MISSING_CACHE", f"模型 {mid} 第 {fold} 折外折索引未覆蓋分支 {branch}。")
                    in_blend += float(w) * tr_p[tr_pos]
                    out_blend += float(w) * va_p[va_pos]
                per_fold[fold] = (train_rows, np.clip(in_blend, 0.0, 1.0), valid_rows, np.clip(out_blend, 0.0, 1.0))
            branch_scores[branch] = per_fold
            branch_weights[branch] = dict(weights)
            actual_params["blends"][branch] = dict(weights)
            tool_trace.append({"tool": tool, "params": params, "summary": f"已融合分支 {branch}（{len(weights)} 個模型）"})

        elif tool == "calibrate_scores":
            branch = params["branch"]
            method = params["method"]
            source = params["source"]
            branch_mask = bundle.masks[branch]
            if source == "current_blend":
                weights = branch_weights[branch]
            else:
                weights = {source: 1.0}
                # Populate raw branch_scores from single model first
                raw_per_fold = {}
                cache = bundle.models[source]
                for fold in range(1, 6):
                    train_rows = np.flatnonzero(branch_mask & (bundle.folds != fold))
                    valid_rows = np.flatnonzero(branch_mask & (bundle.folds == fold))
                    tr_idx, tr_p = cache.inner_by_fold[fold]
                    va_idx, va_p = cache.outer_by_fold[fold]
                    tr_pos = np.searchsorted(tr_idx, train_rows)
                    va_pos = np.searchsorted(va_idx, valid_rows)
                    if not np.array_equal(tr_idx[tr_pos], train_rows) or not np.array_equal(va_idx[va_pos], valid_rows):
                        raise ExploreError("MISSING_CALIBRATION_CACHE", f"模型 {source} 缺少分支 {branch} 合法校準快取。")
                    raw_per_fold[fold] = (train_rows, tr_p[tr_pos], valid_rows, va_p[va_pos])
                branch_scores[branch] = raw_per_fold
                branch_weights[branch] = weights

            per_fold = {}
            for fold in range(1, 6):
                train_rows, in_raw, valid_rows, out_raw = branch_scores[branch][fold]
                in_cal, out_cal = _calibrate_branch_fold_strict(
                    bundle, fold, branch, method, weights, train_rows, in_raw, valid_rows, out_raw
                )
                per_fold[fold] = (train_rows, in_cal, valid_rows, out_cal)
            branch_scores[branch] = per_fold
            actual_params["calibrations"][branch] = {"method": method, "source": source}
            tool_trace.append({"tool": tool, "params": params, "summary": f"已於 5 折完成嚴格病患隔離 {method} 校準（{branch}）"})

        elif tool == "select_inner_threshold":
            branch = params["branch"]
            objective = params["objective"]
            fold_thresholds: dict[int, float] = {}
            fold_details: dict[int, dict[str, Any]] = {}
            infeasible_folds: list[int] = []
            infeasible_summaries: dict[str, Any] = {}
            first_code = "THRESHOLD_INFEASIBLE_EXHAUSTIVE"
            first_msg = ""

            for fold in range(1, 6):
                train_rows, in_scores, _valid_rows, _out_scores = branch_scores[branch][fold]
                try:
                    sel = select_threshold_exact(
                        bundle.truth[train_rows],
                        in_scores,
                        objective=objective,
                        min_recall=params.get("min_recall"),
                        beta=params.get("beta", 1.0),
                        min_precision=params.get("min_precision"),
                    )
                    # Store FULL IEEE-754 float64 precision (NEVER round before classification!)
                    fold_thresholds[fold] = sel["threshold"]
                    fold_details[fold] = sel
                except ExploreError as exc:
                    infeasible_folds.append(fold)
                    infeasible_summaries[str(fold)] = exc.summary or {}
                    if not first_msg:
                        first_code = exc.code
                        first_msg = exc.message

            if infeasible_folds:
                raise ExploreError(
                    first_code,
                    f"分支 {branch} 第 {infeasible_folds} 折內層 OOF 無可行門檻：{first_msg}",
                    summary={
                        "branch": branch,
                        "objective": objective,
                        "infeasible_folds": infeasible_folds,
                        "requested_floor": params.get("min_precision") if objective == "precision_floor" else params.get("min_recall"),
                        "fold_summaries": infeasible_summaries,
                    },
                )

            branch_thresholds[branch] = fold_thresholds
            branch_threshold_details[branch] = fold_details
            actual_params["thresholds_by_fold"][branch] = {str(k): v for k, v in fold_thresholds.items()}
            tool_trace.append({
                "tool": tool,
                "params": params,
                "summary": f"5 折內層全精度門檻（{branch}，皆達成限制）：" + ", ".join(f"F{f}={t:.4f}" for f, t in fold_thresholds.items()),
            })

        elif tool == "evaluate_frozen_policy":
            keep_set = set(params.get("keep_r1_branches", []))
            cand_prob = bundle.r1_prob.copy()
            cand_thresh = bundle.r1_thresh.copy()
            cand_pred = bundle.r1_pred.copy()
            tc_branches: dict[str, Any] = {}

            for branch, fold_map in branch_scores.items():
                if branch in keep_set or branch not in branch_thresholds:
                    continue
                per_fold_check = []
                for fold in range(1, 6):
                    _tr, _in_s, valid_rows, out_scores = fold_map[fold]
                    # Full precision threshold comparison!
                    thr = float(branch_thresholds[branch][fold])
                    out_pred = out_scores >= thr
                    cand_prob[valid_rows] = out_scores
                    cand_thresh[valid_rows] = thr
                    cand_pred[valid_rows] = out_pred

                    outer_m = compute_metrics(bundle.truth[valid_rows], out_scores, out_pred)
                    inner_d = branch_threshold_details[branch][fold]
                    per_fold_check.append({
                        "fold": fold,
                        "objective": inner_d["objective"],
                        "constraint_floor": inner_d["constraint_floor"],
                        "search_mode": inner_d["search_mode"],
                        "inner_feasible": True,
                        "threshold": thr,
                        "inner_precision": inner_d["inner_precision"],
                        "inner_recall": inner_d["inner_recall"],
                        "inner_f1": inner_d["inner_f1"],
                        "outer_precision": outer_m["precision"],
                        "outer_recall": outer_m["recall"],
                        "outer_f1": outer_m["f1"],
                        "outer_fp": outer_m["fp"],
                        "outer_fn": outer_m["fn"],
                    })
                tc_branches[branch] = {
                    "inner_satisfied_folds": len(per_fold_check),
                    "inner_total_folds": 5,
                    "folds": per_fold_check,
                }

            for keep_branch in keep_set:
                km = bundle.masks[keep_branch]
                cand_prob[km] = bundle.r1_prob[km]
                cand_thresh[km] = bundle.r1_thresh[km]
                cand_pred[km] = bundle.r1_pred[km]

            pooled = {
                scope: compute_metrics(bundle.truth[mask], cand_prob[mask], cand_pred[mask])
                for scope, mask in bundle.masks.items()
            }
            by_fold = {}
            for fold in range(1, 6):
                fm = bundle.folds == fold
                by_fold[str(fold)] = compute_metrics(bundle.truth[fm], cand_prob[fm], cand_pred[fm])
            metrics_out = {"pooled": pooled, "folds": by_fold}
            threshold_check_out = tc_branches
            all_m = pooled["all"]
            tool_trace.append({
                "tool": tool,
                "params": params,
                "summary": f"整體 F1={all_m['f1']:.5f} · Precision={all_m['precision']:.5f} · Recall={all_m['recall']:.5f} · FP={all_m['fp']} · FN={all_m['fn']}",
            })

        elif tool == "paired_compare":
            if cand_pred is None:
                raise ExploreError("INVALID_PARAMS", "paired_compare 前必須先完成 evaluate_frozen_policy。")
            scopes = params["scopes"]
            paired_out = {}
            for scope in scopes:
                mask = bundle.masks[scope]
                paired_out[scope] = compute_paired_changes(
                    bundle.truth[mask],
                    bundle.groups[mask],
                    bundle.r1_pred[mask],
                    cand_pred[mask],
                    bootstrap_repeats=bootstrap_repeats,
                )
            p_all = paired_out.get("all") or next(iter(paired_out.values()))
            tool_trace.append({
                "tool": tool,
                "params": params,
                "summary": (
                    f"修正誤報 {p_all['corrected_fp']} · 增加誤報 {p_all['added_fp']} · "
                    f"救回陽性 {p_all['rescued_positive']} · 新增漏判 {p_all['added_fn']}"
                ),
            })

    return {
        "status": "executed",
        "fingerprint": fp,
        "proposal": normalized,
        "actualParams": actual_params,
        "toolTrace": tool_trace,
        "diagnostics": diagnostics_out,
        "metrics": metrics_out,
        "paired": paired_out,
        "thresholdCheck": threshold_check_out,
        "evidenceTag": EVIDENCE_TAG_EXPLORE,
        "stopReason": "",
    }


class _NoRedirect(urllib_request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def default_cloud_transport(payload_bytes: bytes, *, endpoint: str | None = None, timeout: int = 120) -> bytes:
    key = iai.api_key()
    if not key:
        raise CloudPlannerError("CLOUD_KEY_MISSING", "尚未設定高科 iAI 金鑰，無法呼叫雲端規劃模型。")
    url = endpoint or iai.ENDPOINT
    req = urllib_request.Request(
        url,
        data=payload_bytes,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib_request.build_opener(_NoRedirect()).open(req, timeout=timeout) as response:
            raw = response.read(iai_chat.CLOUD_BODY_LIMIT + 1)
    except urllib_error.HTTPError as exc:
        if exc.code == 429:
            raise CloudPlannerError("CLOUD_QUOTA", "高科 iAI 額度不足或請求過頻（HTTP 429），已保留已完成結果，可稍後續跑。") from None
        if exc.code in (401, 403):
            raise CloudPlannerError("CLOUD_AUTH", f"高科 iAI 金鑰驗證失敗（HTTP {exc.code}），請檢查金鑰後再續跑。") from None
        raise CloudPlannerError("CLOUD_HTTP_ERROR", f"高科 iAI 回覆 HTTP {exc.code}，已保留已完成結果，可續跑。") from None
    except TimeoutError:
        raise CloudPlannerError("CLOUD_TIMEOUT", "高科 iAI 連線逾時，已保留已完成結果，可續跑。") from None
    except OSError:
        raise CloudPlannerError("CLOUD_NETWORK_ERROR", "高科 iAI 連線失敗或逾時，已保留已完成結果，可續跑。") from None
    if len(raw) > iai_chat.CLOUD_BODY_LIMIT:
        raise CloudPlannerError("CLOUD_BODY_TOO_LARGE", "高科 iAI 回覆超過大小限制。")
    return raw


# ---- Strict Cloud Outbound Projection & Recursive Schema Validator ----

def _project_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for int_k in ("rows", "positives", "tp", "fp", "fn", "tn"):
        if int_k in row and _is_clean_int(row[int_k]) and row[int_k] >= 0:
            out[int_k] = int(row[int_k])
    for flt_k in ("f1", "precision", "recall", "ap", "roc_auc", "fp_share_of_all_fp"):
        if flt_k in row:
            v = row[flt_k]
            if v is None:
                out[flt_k] = None
            elif _is_finite_number(v):
                out[flt_k] = round(float(v), 6)
    return out


def _project_paired_row(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for flt_k in ("delta_f1", "delta_recall", "delta_precision"):
        if flt_k in row and _is_finite_number(row[flt_k]):
            out[flt_k] = round(float(row[flt_k]), 6)
    for int_k in ("delta_fp", "delta_fn", "corrected_fp", "added_fp", "rescued_positive", "added_fn"):
        if int_k in row and _is_clean_int(row[int_k]):
            out[int_k] = int(row[int_k])
    ci = row.get("ci95")
    if isinstance(ci, list) and len(ci) == 2 and all(_is_finite_number(x) for x in ci):
        out["ci95"] = [round(float(ci[0]), 6), round(float(ci[1]), 6)]
    else:
        out["ci95"] = None
    return out


def _project_operation(step: dict[str, Any], allowed_models: frozenset[str], allowed_scopes: frozenset[str]) -> dict[str, Any] | None:
    tool = step.get("tool")
    params = step.get("params")
    if tool not in ALLOWED_TOOLS or not isinstance(params, dict):
        return None
    if tool == "diagnose_subgroup_errors":
        scopes = [s for s in (params.get("scopes") or []) if isinstance(s, str) and s in allowed_scopes]
        models = [m for m in (params.get("compare_models") or []) if isinstance(m, str) and m in allowed_models]
        return {"tool": tool, "params": {"scopes": scopes, "compare_models": models}}
    if tool == "blend_scores":
        branch = params.get("branch")
        weights = params.get("weights")
        if branch not in allowed_scopes or not isinstance(weights, dict):
            return None
        clean_w = {
            k: round(float(v), 6)
            for k, v in sorted(weights.items())
            if isinstance(k, str) and k in allowed_models and _is_finite_number(v) and float(v) >= 0
        }
        return {"tool": tool, "params": {"branch": branch, "weights": clean_w}}
    if tool == "calibrate_scores":
        branch = params.get("branch")
        method = params.get("method")
        source = params.get("source")
        if branch not in allowed_scopes or method not in ("platt", "isotonic"):
            return None
        if source != "current_blend" and source not in allowed_models:
            return None
        return {"tool": tool, "params": {"branch": branch, "method": method, "source": source}}
    if tool == "select_inner_threshold":
        branch = params.get("branch")
        objective = params.get("objective")
        if branch not in allowed_scopes or objective not in ("max_f1", "f1_with_min_recall", "fbeta", "precision_floor"):
            return None
        out_p: dict[str, Any] = {"branch": branch, "objective": objective, "threshold_source": "inner_oof"}
        for k in ("min_recall", "beta", "min_precision"):
            if k in params and _is_finite_number(params[k]):
                out_p[k] = round(float(params[k]), 4)
        return {"tool": tool, "params": out_p}
    if tool == "evaluate_frozen_policy":
        keep = [b for b in (params.get("keep_r1_branches") or []) if isinstance(b, str) and b in allowed_scopes]
        return {"tool": tool, "params": {"keep_r1_branches": sorted(set(keep))}}
    if tool == "paired_compare":
        scopes = [s for s in (params.get("scopes") or []) if isinstance(s, str) and s in allowed_scopes]
        return {"tool": tool, "params": {"baseline": "R1", "scopes": scopes}}
    return None


def _project_error_summary(raw: Any, allowed_models: frozenset[str], allowed_scopes: frozenset[str]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    if isinstance(raw.get("branch"), str) and raw["branch"] in allowed_scopes:
        out["branch"] = raw["branch"]
    if isinstance(raw.get("objective"), str) and raw["objective"] in ("max_f1", "f1_with_min_recall", "fbeta", "precision_floor"):
        out["objective"] = raw["objective"]
    if isinstance(raw.get("infeasible_folds"), list):
        folds = [int(f) for f in raw["infeasible_folds"] if _is_clean_int(f) and 1 <= int(f) <= 5]
        out["infeasible_folds"] = folds
    if _is_finite_number(raw.get("requested_floor")):
        out["requested_floor"] = round(float(raw["requested_floor"]), 4)
    if isinstance(raw.get("model_id"), str) and raw["model_id"] in allowed_models:
        out["model_id"] = raw["model_id"]
    if isinstance(raw.get("fold_summaries"), dict):
        fs: dict[str, Any] = {}
        for fk, fv in raw["fold_summaries"].items():
            if fk in ("1", "2", "3", "4", "5") and isinstance(fv, dict):
                entry: dict[str, Any] = {}
                for num_k in ("max_achievable_precision", "max_achievable_recall", "requested_floor"):
                    if _is_finite_number(fv.get(num_k)):
                        entry[num_k] = round(float(fv[num_k]), 6)
                if fv.get("search_mode") in ("exhaustive", "grid"):
                    entry["search_mode"] = fv["search_mode"]
                if _is_clean_int(fv.get("candidates_checked")):
                    entry["candidates_checked"] = int(fv["candidates_checked"])
                fs[fk] = entry
        if fs:
            out["fold_summaries"] = fs
    return out or None


def _project_history_round(
    item: dict[str, Any],
    *,
    allowed_models: frozenset[str],
    allowed_scopes: frozenset[str],
) -> dict[str, Any]:
    """Re-project one completed/rejected round to strictly allowlisted fields ONLY.

    NEVER includes model-generated hypothesis, evidence, stop_reason, raw proposal,
    raw errorMessage, raw diagnostics, or local notes!
    """
    status = item.get("status") if item.get("status") in ("executed", "rejected", "stopped") else "rejected"
    fp = str(item.get("fingerprint") or "")[:16]
    if not re.fullmatch(r"[a-f0-9]{0,16}", fp):
        fp = ""
    prop = item.get("proposal") if isinstance(item.get("proposal"), dict) else {}
    target_cohort = prop.get("target_cohort") if prop.get("target_cohort") in allowed_scopes else "all"
    keep_r1 = sorted({b for b in (prop.get("keep_r1_branches") or []) if isinstance(b, str) and b in allowed_scopes})

    ops: list[dict[str, Any]] = []
    for st in (prop.get("steps") or []):
        if isinstance(st, dict):
            projected = _project_operation(st, allowed_models, allowed_scopes)
            if projected is not None:
                ops.append(projected)

    entry: dict[str, Any] = {
        "round": int(item.get("round", 0)) if _is_clean_int(item.get("round")) else 0,
        "attempt": int(item.get("attempt", 0)) if _is_clean_int(item.get("attempt")) else 0,
        "status": status,
        "fingerprint": fp,
        "target_cohort": target_cohort,
        "keep_r1_branches": keep_r1,
        "operations": ops,
    }

    # Strictly projected metrics
    raw_metrics = item.get("metrics")
    if isinstance(raw_metrics, dict):
        pooled_in = raw_metrics.get("pooled") if isinstance(raw_metrics.get("pooled"), dict) else {}
        folds_in = raw_metrics.get("folds") if isinstance(raw_metrics.get("folds"), dict) else {}
        entry["metrics"] = {
            "pooled": {
                s: _project_metric_row(v)
                for s, v in pooled_in.items()
                if s in allowed_scopes and isinstance(v, dict)
            },
            "folds": {
                fk: _project_metric_row(fv)
                for fk, fv in folds_in.items()
                if fk in ("1", "2", "3", "4", "5") and isinstance(fv, dict)
            },
        }

    # Strictly projected paired comparison
    raw_paired = item.get("paired")
    if isinstance(raw_paired, dict):
        entry["paired_vs_r1"] = {
            s: _project_paired_row(v)
            for s, v in raw_paired.items()
            if s in allowed_scopes and isinstance(v, dict)
        }

    # Strictly projected threshold attainment check
    raw_tc = item.get("thresholdCheck")
    if isinstance(raw_tc, dict):
        tc_proj: dict[str, Any] = {}
        for branch, binfo in raw_tc.items():
            if branch not in allowed_scopes or not isinstance(binfo, dict):
                continue
            folds_list = []
            for fitem in (binfo.get("folds") or []):
                if isinstance(fitem, dict) and _is_clean_int(fitem.get("fold")):
                    folds_list.append({
                        "fold": int(fitem["fold"]),
                        "inner_feasible": bool(fitem.get("inner_feasible")),
                        "inner_precision": round(float(fitem["inner_precision"]), 6) if _is_finite_number(fitem.get("inner_precision")) else None,
                        "inner_recall": round(float(fitem["inner_recall"]), 6) if _is_finite_number(fitem.get("inner_recall")) else None,
                        "inner_f1": round(float(fitem["inner_f1"]), 6) if _is_finite_number(fitem.get("inner_f1")) else None,
                        "outer_precision": round(float(fitem["outer_precision"]), 6) if _is_finite_number(fitem.get("outer_precision")) else None,
                        "outer_recall": round(float(fitem["outer_recall"]), 6) if _is_finite_number(fitem.get("outer_recall")) else None,
                        "outer_f1": round(float(fitem["outer_f1"]), 6) if _is_finite_number(fitem.get("outer_f1")) else None,
                        "outer_fp": int(fitem["outer_fp"]) if _is_clean_int(fitem.get("outer_fp")) else 0,
                        "outer_fn": int(fitem["outer_fn"]) if _is_clean_int(fitem.get("outer_fn")) else 0,
                    })
            tc_proj[branch] = {
                "inner_satisfied_folds": int(binfo.get("inner_satisfied_folds", 0)),
                "inner_total_folds": int(binfo.get("inner_total_folds", 5)),
                "folds": folds_list,
            }
        if tc_proj:
            entry["threshold_check"] = tc_proj

    # Strictly projected subgroup diagnostics (numeric aggregates only)
    raw_diag = item.get("diagnostics")
    if isinstance(raw_diag, dict):
        diag_proj: dict[str, Any] = {}
        if isinstance(raw_diag.get("subgroups"), dict):
            diag_proj["subgroups"] = {
                s: _project_metric_row(v)
                for s, v in raw_diag["subgroups"].items()
                if s in allowed_scopes and isinstance(v, dict)
            }
        if isinstance(raw_diag.get("model_ap"), dict):
            ap_proj: dict[str, dict[str, float | None]] = {}
            for mid, sc_map in raw_diag["model_ap"].items():
                if mid in allowed_models and isinstance(sc_map, dict):
                    ap_proj[mid] = {
                        s: (round(float(v), 5) if _is_finite_number(v) else None)
                        for s, v in sc_map.items()
                        if s in allowed_scopes
                    }
            diag_proj["model_ap"] = ap_proj
        if diag_proj:
            entry["diagnostics"] = diag_proj

    # Strictly fixed error_code + numeric error_summary ONLY (NO raw errorMessage!)
    err_code = item.get("errorCode")
    if isinstance(err_code, str) and err_code:
        entry["error_code"] = err_code if err_code in ALLOWED_ERROR_CODES else "INVALID_PROPOSAL"
        err_sum = _project_error_summary(item.get("errorSummary"), allowed_models, allowed_scopes)
        if err_sum:
            entry["error_summary"] = err_sum

    return entry


_FORBIDDEN_OUTBOUND_KEYS = frozenset((
    "optimization_goal",
    "localNote",
    "local_note",
    "hypothesis",
    "evidence",
    "stop_reason",
    "stopReason",
    "success_criteria",
    "tradeoffs",
    "estimated_compute",
    "errorMessage",
    "error_message",
    "raw_proposal",
    "proposal",
    "decisionNote",
    "decision_note",
    "cacheIssues",
    "cache_limitations",
    "replicationStatus",
    "display_name",
    "label",
    "path",
    "syntheticPath",
    "r1_prob",
    "groups",
    "truth",
))


def validate_explore_outbound_payload(payload: dict[str, Any]) -> None:
    """Strictly verify rebuilt cloud payload schema: allowlisted keys, finite numbers, zero free-text leakage."""
    if set(payload.keys()) != {"model", "temperature", "max_tokens", "messages"}:
        raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", "雲端外送封包頂層欄位不符合白名單。")
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2:
        raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", "雲端外送訊息結構無效。")
    if msgs[0].get("role") != "system" or msgs[1].get("role") != "user":
        raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", "雲端外送訊息角色無效。")

    try:
        user_ctx = json.loads(msgs[1]["content"])
    except (ValueError, TypeError):
        raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", "雲端外送內容必須為合法 JSON。") from None

    allowed_ctx_keys = {
        "structured_goal",
        "budget",
        "baseline",
        "available_scopes",
        "available_caches",
        "tools",
        "completed_rounds",
    }
    if not isinstance(user_ctx, dict) or set(user_ctx.keys()) != allowed_ctx_keys:
        raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", "雲端外送內容包含未核准頂層欄位。")

    # Re-validate structured goal strictly
    validate_structured_goal(user_ctx["structured_goal"])

    # Strictly validate available_scopes and available_caches field sets (no free-text name/source/label)
    for sc in user_ctx.get("available_scopes", []):
        if not isinstance(sc, dict) or set(sc.keys()) != {"id", "rows", "positives"}:
            raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", "available_scopes 包含未核准欄位。")
    for mc in user_ctx.get("available_caches", []):
        if not isinstance(mc, dict) or set(mc.keys()) != {
            "id", "family", "seed", "inner_scopes", "outer_scopes",
            "supports_calibration", "calibration_unavailable_code",
        }:
            raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", "available_caches 包含未核准欄位。")

    # Recursive check: forbid disallowed keys and non-finite numbers anywhere inside user_ctx
    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in _FORBIDDEN_OUTBOUND_KEYS:
                    raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", f"雲端外送攔截禁止欄位：{k}")
                _walk(v)
        elif isinstance(node, list):
            for elem in node:
                _walk(elem)
        elif isinstance(node, float):
            if not math.isfinite(node):
                raise CloudPlannerError("OUTBOUND_SCHEMA_BLOCKED", "雲端外送包含非有限數值。")

    _walk(user_ctx)


def build_planner_payload(
    *,
    model: str,
    structured_goal: dict[str, Any],
    manifest: dict[str, Any],
    history: list[dict[str, Any]],
    round_index: int,
    max_rounds: int,
    elapsed_seconds: float,
    max_minutes: int,
    cloud_requests_used: int = 0,
    max_cloud_requests: int = 12,
    consecutive_failures: int = 0,
    max_consecutive_failures: int = 3,
) -> dict[str, Any]:
    """Re-assemble cloud planner payload strictly from allowlisted fields (ZERO free-text or row data)."""
    allowed_scopes = frozenset(
        s["id"] for s in manifest.get("scopes", []) if isinstance(s, dict) and s.get("id") in ALLOWED_SCOPES
    )
    allowed_models = frozenset(
        m["id"] for m in manifest.get("models", []) if isinstance(m, dict) and isinstance(m.get("id"), str)
    )
    clean_goal = validate_structured_goal(structured_goal, allowed_scopes=allowed_scopes or ALLOWED_SCOPES)

    base_in = manifest["baseline"]
    base_pooled = base_in["metrics"]["pooled"]
    projected_baseline = {
        "id": "R1" if base_in.get("id") == "R1" else "R1",
        "seed": PRIMARY_SEED,
        "rows": int(base_in["rows"]),
        "positives": int(base_in["positives"]),
        "metrics": {
            "pooled": {
                s: _project_metric_row(v)
                for s, v in base_pooled.items()
                if s in allowed_scopes and isinstance(v, dict)
            }
        },
    }

    projected_scopes = [
        {"id": s["id"], "rows": int(s["rows"]), "positives": int(s["positives"])}
        for s in manifest.get("scopes", [])
        if isinstance(s, dict) and s.get("id") in allowed_scopes
    ]

    projected_caches = [
        {
            "id": m["id"],
            "family": str(m.get("family", "")),
            "seed": PRIMARY_SEED,
            "inner_scopes": [sc for sc in m.get("inner_scopes", []) if sc in allowed_scopes],
            "outer_scopes": [sc for sc in m.get("outer_scopes", []) if sc in allowed_scopes],
            "supports_calibration": bool(m.get("supports_calibration")),
            "calibration_unavailable_code": (
                "" if m.get("supports_calibration")
                else (
                    m.get("calibration_unavailable_code")
                    if m.get("calibration_unavailable_code") in ALLOWED_ERROR_CODES
                    else "CALIBRATION_PROVENANCE_UNVERIFIED"
                )
            ),
        }
        for m in manifest.get("models", [])
        if isinstance(m, dict) and m.get("id") in allowed_models
    ]

    projected_history = [
        _project_history_round(item, allowed_models=allowed_models, allowed_scopes=allowed_scopes)
        for item in history
        if isinstance(item, dict)
    ]

    user_context = {
        "structured_goal": clean_goal,
        "budget": {
            "current_round": int(round_index),
            "max_rounds": int(max_rounds),
            "elapsed_seconds": round(float(elapsed_seconds), 1),
            "max_minutes": int(max_minutes),
            "cloud_requests_used": int(cloud_requests_used),
            "max_cloud_requests": int(max_cloud_requests),
            "consecutive_failures": int(consecutive_failures),
            "max_consecutive_failures": int(max_consecutive_failures),
            "base_model_retraining_budget": 0,
        },
        "baseline": projected_baseline,
        "available_scopes": projected_scopes,
        "available_caches": projected_caches,
        "tools": CLOUD_TOOL_SPECS,
        "completed_rounds": projected_history,
    }

    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 6144,
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_context, ensure_ascii=False, allow_nan=False)},
        ],
    }
    validate_explore_outbound_payload(payload)
    return payload


_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_planner_response(raw_bytes: bytes) -> dict[str, Any]:
    """Parse cloud planner JSON response robustly; raise CloudPlannerError on malformed output."""
    try:
        outer = json.loads(raw_bytes.decode("utf-8"))
        choice = outer["choices"][0]
        content = choice["message"].get("content")
        finish_reason = choice.get("finish_reason")
    except (UnicodeDecodeError, ValueError, KeyError, IndexError, TypeError):
        raise CloudPlannerError("CLOUD_INVALID_RESPONSE", "高科 iAI 回傳結構無效，無法解析提案。") from None
    if not isinstance(content, str) or not content.strip():
        if finish_reason == "length":
            raise CloudPlannerError("CLOUD_TOKEN_LIMIT", "高科 iAI 推理輸出達長度上限而未產生完整 JSON，已保留已完成結果，可續跑或切換模型。")
        raise CloudPlannerError("CLOUD_EMPTY_RESPONSE", "高科 iAI 未回傳提案內容。")
    text = content.strip()
    match = _FENCE_JSON_RE.search(text)
    if match:
        text = match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except ValueError:
        raise CloudPlannerError("CLOUD_INVALID_JSON", "高科 iAI 回傳內容不是合法 JSON，已安全攔截，可續跑。") from None
    if not isinstance(parsed, dict):
        raise CloudPlannerError("CLOUD_INVALID_JSON", "高科 iAI 回傳內容必須為 JSON 物件。")
    return parsed


def request_cloud_proposal(
    *,
    model: str,
    structured_goal: dict[str, Any],
    manifest: dict[str, Any],
    history: list[dict[str, Any]],
    round_index: int,
    max_rounds: int,
    elapsed_seconds: float,
    max_minutes: int,
    cloud_requests_used: int = 0,
    max_cloud_requests: int = 12,
    consecutive_failures: int = 0,
    max_consecutive_failures: int = 3,
    forbidden_strings: tuple[str, ...] = (),
    transport: Callable[[bytes], bytes] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build, schema-check, firewall-check, send, and parse a cloud planner proposal."""
    if not isinstance(model, str) or not iai.MODEL_ALIAS.fullmatch(model):
        raise CloudPlannerError("UNSUPPORTED_MODEL", f"未支援的高科 iAI 模型：{model}。")
    payload = build_planner_payload(
        model=model,
        structured_goal=structured_goal,
        manifest=manifest,
        history=history,
        round_index=round_index,
        max_rounds=max_rounds,
        elapsed_seconds=elapsed_seconds,
        max_minutes=max_minutes,
        cloud_requests_used=cloud_requests_used,
        max_cloud_requests=max_cloud_requests,
        consecutive_failures=consecutive_failures,
        max_consecutive_failures=max_consecutive_failures,
    )
    # Second-layer defense-in-depth sensitive text scan
    try:
        iai_chat.validate_school_outbound_payload(payload, forbidden_strings=forbidden_strings)
    except ValueError as exc:
        raise CloudPlannerError("OUTBOUND_FIREWALL_BLOCKED", f"外送檢查攔截未核准內容（{exc}），未送出雲端請求。") from None

    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    sender = transport or default_cloud_transport
    raw = sender(encoded)
    proposal = parse_planner_response(raw)
    return proposal, payload
