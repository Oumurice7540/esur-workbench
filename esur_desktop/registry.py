"""Verified K4 model registry, trial/default state, reversible settings, and strict comparison."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from surgery_risk.threshold_optimizer import evaluate_threshold

from . import contract, inference, k4_data


ORIGINAL_DEFAULT_ID = "default-k4"
SETTINGS_FILENAME = "esur-k4-desktop-settings.json"
INDEX_FILENAME = "esur-k4-desktop-candidates-index.json"
CANDIDATES_DIRNAME = "esur-k4-desktop-candidates"
RUNS_DIRNAME = "esur-k4-desktop-runs"


class ModelLookupError(ValueError):
    pass


class AmbiguousModelError(ModelLookupError):
    def __init__(self, query: str, matches: list[ModelEntry]) -> None:
        self.query = query
        self.matches = matches
        names = "、".join(entry.name for entry in matches)
        super().__init__(f"模型名稱「{query}」有多個符合項目（{names}），請在模型管理頁或指令中明確指定。")


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@dataclass(frozen=True)
class ModelEntry:
    model_id: str
    name: str
    bundle_path: Path
    created_at: str
    fit_id: str
    positive_weight: int | None
    threshold: float
    threshold_version: str
    threshold_source: str
    selection_scope: str
    evaluation_protocol: str
    acceptance_status: str
    source_sha256: str | None
    split_sha256: str | None
    split_seed: int | None
    training_rows: int | None
    positive_rows: int | None
    is_synthetic: bool
    is_original_default: bool
    report_path: Path | None
    metrics: dict[str, Any] | None
    feature_order: tuple[str, ...] = contract.FEATURE_ORDER

    @property
    def short_fit_id(self) -> str:
        return self.fit_id[:12]

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "created_at": self.created_at,
            "fit_id_prefix": self.short_fit_id,
            "positive_weight": self.positive_weight,
            "threshold": self.threshold,
            "threshold_version": self.threshold_version,
            "threshold_source": self.threshold_source,
            "selection_scope": self.selection_scope,
            "evaluation_protocol": self.evaluation_protocol,
            "acceptance_status": self.acceptance_status,
            "source_sha256_prefix": self.source_sha256[:12] if self.source_sha256 else "",
            "split_sha256_prefix": self.split_sha256[:12] if self.split_sha256 else "",
            "training_rows": self.training_rows,
            "positive_rows": self.positive_rows,
            "is_synthetic": self.is_synthetic,
            "is_original_default": self.is_original_default,
            "metrics": self.metrics,
        }


@dataclass(frozen=True)
class ModelComparison:
    left: ModelEntry
    right: ModelEntry
    comparable: bool
    incomparable_reason: str
    deltas: dict[str, float] | None

    def summary_text(self) -> str:
        lines = [
            f"模型比較：{self.left.name}  vs  {self.right.name}",
            f"・{self.left.name}：權重 {self.left.positive_weight or '—'}、門檻 {self.left.threshold:.6g}（{self.left.evaluation_protocol}）",
            f"・{self.right.name}：權重 {self.right.positive_weight or '—'}、門檻 {self.right.threshold:.6g}（{self.right.evaluation_protocol}）",
        ]
        for entry in (self.left, self.right):
            if entry.metrics:
                m = entry.metrics
                cm = m.get("confusion_matrix", {})
                lines.append(
                    f"  └ {entry.name}（{m.get('metric_source', entry.evaluation_protocol)}）："
                    f"F1={m['f1']:.5f}、AP={m['ap']:.5f}、Precision={m['precision']:.5f}、Recall={m['recall']:.5f}"
                    + (f"（TP={cm.get('tp')}, FP={cm.get('fp')}, FN={cm.get('fn')}, TN={cm.get('tn')}）" if cm else "")
                )
            else:
                lines.append(f"  └ {entry.name}：尚無可讀取的本機 delivery OOF 指標紀錄。")
        if self.comparable and self.deltas:
            d = self.deltas
            lines.append(
                f"可比較差值（{self.left.name} − {self.right.name}，資料、分折與評估協定一致）："
                f"ΔF1={d['f1']:+.5f}、ΔAP={d['ap']:+.5f}、ΔPrecision={d['precision']:+.5f}、ΔRecall={d['recall']:+.5f}"
            )
        else:
            lines.append(f"分數差值未顯示：{self.incomparable_reason}")
        return "\n".join(lines)


def _metrics_from_default_audit(audit_dir: Path, weight: int | None, threshold: float) -> dict[str, Any] | None:
    oof_path = audit_dir / "k4-delivery-oof.npz"
    selection_path = audit_dir / "k4-selection.json"
    selection = _read_json(selection_path)
    if not oof_path.is_file() or selection is None:
        return None
    chosen_w = weight if weight is not None else selection.get("selected_positive_weight")
    if chosen_w is None:
        return None
    key = f"weight_{chosen_w}"
    try:
        with np.load(oof_path, allow_pickle=False) as archive:
            if key not in archive.files or "truth" not in archive.files or "folds" not in archive.files:
                return None
            truth = np.asarray(archive["truth"], dtype=np.uint8)
            folds = np.asarray(archive["folds"], dtype=np.uint8)
            probs = np.asarray(archive[key], dtype=np.float64)
        res = evaluate_threshold(truth, probs, threshold)
        ap = float(average_precision_score(truth, probs))
        fold_rows = []
        for fold in range(1, 6):
            mask = folds == fold
            f_res = evaluate_threshold(truth[mask], probs[mask], threshold)
            f_ap = float(average_precision_score(truth[mask], probs[mask]))
            fold_rows.append(
                {
                    "fold": fold,
                    "rows": int(np.sum(mask)),
                    "positives": int(np.sum(truth[mask] == 1)),
                    "f1": float(f_res.f1),
                    "ap": f_ap,
                    "precision": float(f_res.precision),
                    "recall": float(f_res.recall),
                    "confusion_matrix": dict(f_res.confusion_matrix),
                }
            )
        cache_audit = selection.get("cache_audit", {})
        return {
            "metric_source": "交付設定選擇 OOF（20260914 開發資料五折；非外五內三研究成績或正式測試成績）",
            "rows": int(len(truth)),
            "positives": int(np.sum(truth == 1)),
            "threshold": float(threshold),
            "f1": float(res.f1),
            "ap": ap,
            "precision": float(res.precision),
            "recall": float(res.recall),
            "confusion_matrix": dict(res.confusion_matrix),
            "fold_metrics": fold_rows,
            "cache_reused": len(cache_audit.get("reused", [])) if isinstance(cache_audit, dict) else None,
            "new_oof_fits": len(cache_audit.get("new_fits", [])) if isinstance(cache_audit, dict) else None,
            "weight_candidates": selection.get("weight_candidates"),
        }
    except Exception:
        return None


def _build_entry_from_bundle(
    model_id: str,
    bundle_dir: Path,
    *,
    is_original_default: bool,
    report_path: Path | None = None,
    require_acceptance_receipt: bool = False,
    audit_dir: Path | None = None,
    verify_weights: bool = False,
) -> ModelEntry | None:
    # Statically validate K4 bundle contract without loading CatBoost weights during listing/refresh;
    # only load weights explicitly when `verify_weights=True` (e.g. candidate acceptance).
    try:
        loaded = inference.load_bundle(bundle_dir) if verify_weights else inference.validate_bundle_metadata(bundle_dir)
    except inference.BundleError:
        return None

    manifest = _read_json(bundle_dir / "manifest.json")
    rule = _read_json(bundle_dir / "threshold.json")
    if manifest is None or rule is None:
        return None

    fit_id = str(manifest["fit_id"])
    report = _read_json(report_path) if report_path else None

    if require_acceptance_receipt:
        if report is None or report.get("status") != "accepted" or report.get("fit_id") != fit_id:
            return None
        acceptance = report.get("acceptance")
        if not isinstance(acceptance, dict) or acceptance.get("status") != "passed" or acceptance.get("fit_id") != fit_id:
            return None

    is_synthetic = bool(manifest.get("is_synthetic") or (report and report.get("is_synthetic")))
    selection_scope = str(rule.get("selection_scope", ""))
    if report and report.get("evaluation_protocol"):
        eval_protocol = str(report["evaluation_protocol"])
    elif manifest.get("kind") == "outer_fold":
        eval_protocol = f"外折模型展示（分折 {manifest.get('split_seed')}，外折 {manifest.get('outer_fold')}，內層 OOF 門檻）"
    elif is_synthetic:
        eval_protocol = "人工合成驗收交付設定選擇 OOF（五折病患分組；非正式模型）"
    else:
        eval_protocol = "交付設定選擇 OOF（20260914 病患分組五折；非外五內三研究評估或正式測試分數）"

    created_at = str(manifest.get("created_at") or (report.get("created_at") if report else "") or "")
    if not created_at:
        try:
            mtime = (bundle_dir / "manifest.json").stat().st_mtime
            created_at = datetime.fromtimestamp(mtime, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
        except OSError:
            created_at = "未知"

    weight = manifest.get("positive_weight", rule.get("positive_weight"))
    weight_int = int(weight) if type(weight) is int else None
    training_rows = manifest.get("training_rows", rule.get("oof_rows"))
    positive_rows = manifest.get("positive_rows")
    source_sha = manifest.get("source_sha256")
    split_sha = manifest.get("split_sha256", rule.get("split_sha256"))
    split_seed = manifest.get("split_seed", rule.get("split_seed"))

    metrics = None
    if report and isinstance(report.get("oof_metrics"), dict):
        oof_m = dict(report["oof_metrics"])
        oof_m["metric_source"] = eval_protocol
        oof_m["fold_metrics"] = report.get("fold_metrics", [])
        oof_m["weight_candidates"] = report.get("weight_candidates", {})
        oof_m["cache_reused"] = report.get("cache_reused")
        oof_m["new_oof_fits"] = report.get("new_oof_fits")
        oof_m["timings"] = report.get("timings", {})
        metrics = oof_m
        if positive_rows is None and "positives" in oof_m:
            positive_rows = int(oof_m["positives"])
    elif audit_dir is not None and audit_dir.is_dir():
        metrics = _metrics_from_default_audit(audit_dir, weight_int, loaded.provenance.threshold)
        if metrics and positive_rows is None:
            positive_rows = metrics.get("positives")

    resolved_report = report_path
    if resolved_report is None and is_original_default:
        delivery_doc = contract.PROJECT / "docs" / "ESUR_K4_DESKTOP_DELIVERY_20261201.md"
        if delivery_doc.is_file():
            resolved_report = delivery_doc

    return ModelEntry(
        model_id=model_id,
        name=loaded.provenance.version,
        bundle_path=bundle_dir,
        created_at=created_at,
        fit_id=fit_id,
        positive_weight=weight_int,
        threshold=loaded.provenance.threshold,
        threshold_version=loaded.provenance.threshold_version or "",
        threshold_source=loaded.provenance.source,
        selection_scope=selection_scope,
        evaluation_protocol=eval_protocol,
        acceptance_status="已驗收",
        source_sha256=str(source_sha) if source_sha else None,
        split_sha256=str(split_sha) if split_sha else None,
        split_seed=int(split_seed) if type(split_seed) is int else None,
        training_rows=int(training_rows) if type(training_rows) is int else None,
        positive_rows=int(positive_rows) if type(positive_rows) is int else None,
        is_synthetic=is_synthetic,
        is_original_default=is_original_default,
        report_path=resolved_report,
        metrics=metrics,
        feature_order=loaded.feature_order,
    )


def compare_models(left: ModelEntry, right: ModelEntry) -> ModelComparison:
    reasons: list[str] = []
    if left.metrics is None or right.metrics is None:
        reasons.append("其中一個模型缺少可讀取的本機 OOF 指標")
    if left.is_synthetic != right.is_synthetic:
        reasons.append("人工合成驗收模型與正式開發資料模型不可直接比較分數差值")
    if not left.source_sha256 or not right.source_sha256 or left.source_sha256 != right.source_sha256:
        reasons.append("資料來源指紋不同或缺少來源指紋")
    if not left.split_sha256 or not right.split_sha256 or left.split_sha256 != right.split_sha256:
        reasons.append("病患分組分折指紋不同或缺少分折指紋")
    if left.selection_scope != right.selection_scope:
        reasons.append("門檻選擇與評估協定不同")
    if left.training_rows != right.training_rows:
        reasons.append("資料筆數不同")

    if reasons:
        return ModelComparison(
            left=left,
            right=right,
            comparable=False,
            incomparable_reason="；".join(reasons) + "。僅並列版本與指標來源。",
            deltas=None,
        )

    lm, rm = left.metrics, right.metrics
    assert lm is not None and rm is not None
    deltas = {
        "f1": float(lm["f1"]) - float(rm["f1"]),
        "ap": float(lm["ap"]) - float(rm["ap"]),
        "precision": float(lm["precision"]) - float(rm["precision"]),
        "recall": float(lm["recall"]) - float(rm["recall"]),
    }
    return ModelComparison(
        left=left,
        right=right,
        comparable=True,
        incomparable_reason="",
        deltas=deltas,
    )


class ModelRegistry:
    """Manages verified K4 bundles, trial model selection, and reversible default configuration."""

    def __init__(
        self,
        original_bundle: Path = inference.DEFAULT_BUNDLE,
        *,
        private_dir: Path | None = None,
        historical: bool = True,
    ) -> None:
        self.original_bundle = Path(original_bundle)
        self.historical = historical
        self.private_dir = Path(private_dir) if private_dir is not None else k4_data.research.PRIVATE
        self.candidates_root = self.private_dir / CANDIDATES_DIRNAME
        self.runs_root = self.private_dir / RUNS_DIRNAME
        self.settings_path = self.private_dir / SETTINGS_FILENAME
        self.index_path = self.private_dir / INDEX_FILENAME
        self._models: dict[str, ModelEntry] = {}
        self._order: list[str] = []
        self._default_id: str | None = None
        self._trial_id: str | None = None
        self._settings: dict[str, Any] = {}
        self.refresh()

    @property
    def models(self) -> list[ModelEntry]:
        return [self._models[mid] for mid in self._order if mid in self._models]

    @property
    def default_model(self) -> ModelEntry | None:
        if self._default_id and self._default_id in self._models:
            return self._models[self._default_id]
        if ORIGINAL_DEFAULT_ID in self._models:
            return self._models[ORIGINAL_DEFAULT_ID]
        return None

    @property
    def trial_model(self) -> ModelEntry | None:
        if self._trial_id and self._trial_id in self._models:
            return self._models[self._trial_id]
        return None

    @property
    def active_model(self) -> ModelEntry | None:
        return self.trial_model or self.default_model

    @property
    def active_bundle_path(self) -> Path:
        active = self.active_model
        return active.bundle_path if active is not None else self.original_bundle

    @property
    def is_trialing(self) -> bool:
        return self.trial_model is not None

    @property
    def can_restore_previous_default(self) -> bool:
        history = self._settings.get("history", [])
        return any(item.get("model_id") in self._models for item in reversed(history))

    def _load_index(self) -> dict[str, dict[str, Any]]:
        data = _read_json(self.index_path)
        if not data or not isinstance(data.get("candidates"), dict):
            return {}
        return data["candidates"]

    def _save_index(self, candidates: dict[str, dict[str, Any]]) -> None:
        _atomic_json(self.index_path, {"version": 1, "candidates": candidates})

    def register_candidate(self, report_path: Path) -> ModelEntry:
        """Validate and register a newly completed candidate from its training report."""
        report = _read_json(report_path)
        if report is None or report.get("status") != "accepted":
            raise ValueError("訓練報告不存在或尚未通過驗收，不能列入模型管理。")
        candidate_id = str(report.get("candidate_id", "")).strip()
        bundle_dir = Path(str(report.get("bundle_dir", "")))
        if not candidate_id or not bundle_dir.is_dir():
            raise ValueError("候選模型目錄無效或不存在。")
        entry = _build_entry_from_bundle(
            candidate_id,
            bundle_dir,
            is_original_default=False,
            report_path=report_path,
            require_acceptance_receipt=True,
            verify_weights=True,
        )
        if entry is None:
            raise ValueError("候選套件未通過 K4 契約重載驗收，不能列入模型管理。")
        candidates = self._load_index()
        candidates[candidate_id] = {
            "candidate_id": candidate_id,
            "bundle_dir": str(bundle_dir),
            "report_path": str(report_path),
            "fit_id": entry.fit_id,
            "created_at": entry.created_at,
        }
        self._save_index(candidates)
        self.refresh()
        return self._models[candidate_id]

    def refresh(self) -> list[ModelEntry]:
        found: dict[str, ModelEntry] = {}
        order: list[str] = []

        # 1. Original default bundle (if present & valid K4 bundle).
        default_audit = self.original_bundle.parent / f"{self.original_bundle.name}-audit"
        orig = _build_entry_from_bundle(
            ORIGINAL_DEFAULT_ID,
            self.original_bundle,
            is_original_default=self.historical,
            require_acceptance_receipt=False,
            audit_dir=default_audit if default_audit.is_dir() else None,
        )
        if orig is not None:
            found[ORIGINAL_DEFAULT_ID] = orig
            order.append(ORIGINAL_DEFAULT_ID)

        # 2. Verified candidates from index + scan of runs/candidates (strictly verified!).
        indexed = self._load_index()
        candidate_entries: list[ModelEntry] = []
        seen_ids: set[str] = set()
        for cid, rec in indexed.items():
            if not isinstance(rec, dict):
                continue
            bdir = Path(str(rec.get("bundle_dir", "")))
            rpath = Path(str(rec.get("report_path", ""))) if rec.get("report_path") else None
            entry = _build_entry_from_bundle(
                cid,
                bdir,
                is_original_default=False,
                report_path=rpath,
                require_acceptance_receipt=True,
            )
            if entry is not None:
                candidate_entries.append(entry)
                seen_ids.add(cid)

        # Also discover any accepted training-report.json inside runs_root whose candidate dir wasn't indexed yet.
        if self.runs_root.is_dir():
            for report_file in self.runs_root.glob("*/audit/training-report.json"):
                rep = _read_json(report_file)
                if not rep or rep.get("status") != "accepted":
                    continue
                cid = str(rep.get("candidate_id", "")).strip()
                if not cid or cid in seen_ids:
                    continue
                bdir = Path(str(rep.get("bundle_dir", "")))
                entry = _build_entry_from_bundle(
                    cid,
                    bdir,
                    is_original_default=False,
                    report_path=report_file,
                    require_acceptance_receipt=True,
                )
                if entry is not None:
                    candidate_entries.append(entry)
                    seen_ids.add(cid)

        candidate_entries.sort(key=lambda item: item.created_at, reverse=True)
        for entry in candidate_entries:
            found[entry.model_id] = entry
            order.append(entry.model_id)

        self._models = found
        self._order = order

        # Restore persisted default selection if valid; otherwise fall back to original default.
        settings = _read_json(self.settings_path) or {}
        self._settings = settings
        saved_default_id = settings.get("active_default_id")
        if isinstance(saved_default_id, str) and saved_default_id in found:
            self._default_id = saved_default_id
        elif ORIGINAL_DEFAULT_ID in found:
            self._default_id = ORIGINAL_DEFAULT_ID
        else:
            self._default_id = order[0] if order else None

        # Clear trial if the trialed model disappeared or became invalid.
        if self._trial_id is not None and self._trial_id not in found:
            self._trial_id = None
        return self.models

    def start_trial(self, model_id: str) -> ModelEntry:
        self.refresh()
        if model_id not in self._models:
            raise ModelLookupError(f"找不到已驗收的模型：{model_id}。")
        self._trial_id = model_id
        return self._models[model_id]

    def end_trial(self) -> ModelEntry | None:
        self._trial_id = None
        return self.default_model

    def set_default(self, model_id: str) -> ModelEntry:
        self.refresh()
        if model_id not in self._models:
            raise ModelLookupError(f"找不到已驗收的模型：{model_id}。")
        target = self._models[model_id]
        # Re-verify bundle right before persisting default!
        inference.load_bundle(target.bundle_path)
        history = list(self._settings.get("history", []))
        if self.default_model is not None and self.default_model.model_id != target.model_id:
            history.append(
                {
                    "model_id": self.default_model.model_id,
                    "bundle_path": str(self.default_model.bundle_path),
                    "model_version": self.default_model.name,
                    "changed_at": _now_iso(),
                }
            )
            history = history[-20:]
        new_settings = {
            "version": 1,
            "active_default_id": target.model_id,
            "active_default_bundle": str(target.bundle_path),
            "active_default_fit_id": target.fit_id,
            "updated_at": _now_iso(),
            "history": history,
        }
        _atomic_json(self.settings_path, new_settings)
        self._settings = new_settings
        self._default_id = target.model_id
        if self._trial_id == target.model_id:
            self._trial_id = None
        return target

    def restore_previous_default(self) -> ModelEntry:
        self.refresh()
        history = list(self._settings.get("history", []))
        while history:
            prev = history.pop()
            prev_id = prev.get("model_id")
            if isinstance(prev_id, str) and prev_id in self._models:
                target = self._models[prev_id]
                inference.load_bundle(target.bundle_path)
                new_settings = {
                    "version": 1,
                    "active_default_id": target.model_id,
                    "active_default_bundle": str(target.bundle_path),
                    "active_default_fit_id": target.fit_id,
                    "updated_at": _now_iso(),
                    "history": history,
                }
                _atomic_json(self.settings_path, new_settings)
                self._settings = new_settings
                self._default_id = target.model_id
                return target
        raise ModelLookupError("沒有可回復的上一個預設模型紀錄。")

    def delete_model(self, model_id: str) -> None:
        self.refresh()
        entry = self._models.get(model_id)
        if entry is None:
            raise ModelLookupError("找不到選定的本機模型。")
        private_resolved = self.private_dir.resolve()
        bundle_resolved = entry.bundle_path.resolve()
        try:
            bundle_resolved.relative_to(private_resolved)
        except ValueError as exc:
            raise ValueError("無法刪除工作區外部的模型套件。") from exc
        if bundle_resolved.exists():
            shutil.rmtree(bundle_resolved)
        if model_id != ORIGINAL_DEFAULT_ID:
            candidates = self._load_index()
            if model_id in candidates:
                del candidates[model_id]
                self._save_index(candidates)
        settings = _read_json(self.settings_path)
        if settings:
            history = [item for item in settings.get("history", []) if item.get("model_id") != model_id]
            changed = history != settings.get("history", [])
            if settings.get("active_default_id") == model_id:
                settings = {
                    **settings,
                    "active_default_id": "",
                    "active_default_bundle": "",
                    "active_default_fit_id": "",
                    "history": history,
                    "updated_at": _now_iso(),
                }
                changed = True
            elif changed:
                settings = {**settings, "history": history, "updated_at": _now_iso()}
            if changed:
                _atomic_json(self.settings_path, settings)
        if self._trial_id == model_id:
            self._trial_id = None
        self.refresh()

    def latest_candidate(self) -> ModelEntry | None:
        candidates = [entry for entry in self.models if not entry.is_original_default]
        return candidates[0] if candidates else None

    def resolve_model(self, query: str) -> ModelEntry:
        self.refresh()
        key = query.strip()
        if not key:
            raise ModelLookupError("未指定模型名稱。")
        lowered = key.casefold()
        if lowered in ("active", "current", "這個", "這個模型", "目前", "目前模型", "現在這個"):
            active = self.active_model
            if active is None:
                raise ModelLookupError("目前沒有已載入的已驗收 K4 模型。")
            return active
        if lowered in ("default", "目前預設", "預設", "預設模型"):
            default = self.default_model
            if default is None:
                raise ModelLookupError("目前沒有可用的預設 K4 模型。")
            return default
        if lowered in ("original_default", "預設 k4", "預設k4", "原預設", "原預設 k4", "原預設k4"):
            if ORIGINAL_DEFAULT_ID in self._models:
                return self._models[ORIGINAL_DEFAULT_ID]
            if self.default_model is not None:
                return self.default_model
            raise ModelLookupError("找不到預設 K4 模型。")
        if lowered in ("latest", "最新", "最新模型", "剛訓練好的", "剛訓練好的模型", "剛訓練好的 k4", "剛訓練好的k4", "這次", "這次的模型", "新模型", "候選"):
            latest = self.latest_candidate()
            if latest is None:
                raise ModelLookupError("目前沒有剛訓練好的已驗收候選模型，請先完成訓練。")
            return latest

        if key in self._models:
            return self._models[key]

        exact = [entry for entry in self.models if entry.name.casefold() == lowered or entry.fit_id.startswith(lowered)]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise AmbiguousModelError(key, exact)

        partial = [
            entry
            for entry in self.models
            if lowered in entry.name.casefold() or lowered in entry.model_id.casefold()
        ]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            raise AmbiguousModelError(key, partial)
        raise ModelLookupError(f"找不到符合「{key}」的已驗收 K4 模型，請在模型管理頁確認可用版本。")
