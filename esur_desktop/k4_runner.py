"""Isolated CLI / QProcess runner for fixed-protocol ESUR CatBoost K4 delivery training.

Writes all run artifacts into a dedicated run directory and promotes a candidate
bundle ONLY after bundle reload and synthetic SHAP/threshold acceptance pass.
Existing default bundles, historical caches, and published reports are never overwritten.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import catboost
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from surgery_risk.cross_validation import create_cv_splits
from surgery_risk.threshold_optimizer import evaluate_threshold, optimize_f1_threshold

from . import contract, demo, explanation, inference, k4_data
from .inference import LoadedModel, Provenance


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp.npz")
    np.savez_compressed(pending, **arrays)
    pending.replace(path)


class CancelledError(RuntimeError):
    """Raised cleanly when the desktop app requests cancellation of this run."""


class EventEmitter:
    def __init__(self, run_dir: Path, run_id: str) -> None:
        self.run_dir = run_dir
        self.run_id = run_id
        self.events_path = run_dir / "events.jsonl"
        self.meta_path = run_dir / "run_meta.json"
        self.started = time.perf_counter()
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @property
    def elapsed_sec(self) -> float:
        return round(time.perf_counter() - self.started, 3)

    def emit(self, event: str, **payload: Any) -> None:
        record = {
            "event": event,
            "run_id": self.run_id,
            "timestamp": _now_iso(),
            "elapsed_sec": self.elapsed_sec,
            **payload,
        }
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def update_meta(self, meta: dict[str, Any]) -> None:
        atomic_json(self.meta_path, {**meta, "updated_at": _now_iso(), "elapsed_sec": self.elapsed_sec})


def _check_cancel(run_dir: Path) -> None:
    if (run_dir / ".cancel_requested").is_file():
        raise CancelledError("使用者已請求取消本次訓練任務。")


def _catboost_params(weight: int, seed: int, device: str, *, mode: str, synthetic_iterations: int) -> dict[str, Any]:
    base = dict(k4_data.historical.control_parameters(weight, seed))
    if mode == k4_data.MODE_FORMAL:
        if device != "gpu":
            raise ValueError("正式交付協定僅允許使用 GPU。")
        return base
    # Synthetic acceptance keeps exact K4 hyperparameters except explicit device & optional faster rounds.
    params = dict(base)
    params["iterations"] = int(synthetic_iterations)
    if device == "cpu":
        params.pop("devices", None)
        params.pop("gpu_ram_part", None)
        params["task_type"] = "CPU"
    elif device == "gpu":
        params["task_type"] = "GPU"
        params["devices"] = "0"
        params["gpu_ram_part"] = 0.75
    else:
        raise ValueError(f"不支援的運算裝置：{device}")
    return params


def _binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    res = evaluate_threshold(y_true, probs, threshold)
    positives = int(np.sum(y_true == 1))
    ap = float(average_precision_score(y_true, probs)) if 0 < positives < len(y_true) else 0.0
    return {
        "rows": int(len(y_true)),
        "positives": positives,
        "negatives": int(len(y_true) - positives),
        "threshold": float(res.threshold),
        "f1": float(res.f1),
        "ap": ap,
        "precision": float(res.precision),
        "recall": float(res.recall),
        "confusion_matrix": dict(res.confusion_matrix),
    }


def _compute_fold_metrics(
    truth: np.ndarray,
    probs: np.ndarray,
    fold_ids: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    rows = []
    for fold in range(1, 6):
        mask = fold_ids == fold
        m = _binary_metrics(truth[mask], probs[mask], threshold)
        rows.append({"fold": fold, **m})
    return rows


def _make_known_levels(raw_rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    hierarchy = contract.diagnosis_levels(raw_rows)
    levels = {name: sorted({str(value) for value in hierarchy[name].dropna().tolist()}) for name in contract.LEVELS}
    if set(levels) != set(contract.LEVELS) or not all(values and len(values) == len(set(values)) for values in levels.values()):
        raise ValueError("K4_ICD_LEVELS_EMPTY")
    return levels


def _validate_staging_bundle(
    staging_dir: Path,
    original_model: catboost.CatBoostClassifier,
    known_levels: dict[str, list[str]],
    model_version: str,
    threshold: float,
    weight: int,
    fit_id: str,
) -> dict[str, Any]:
    reloaded = inference.load_bundle(staging_dir)
    original = LoadedModel(
        original_model,
        {name: frozenset(values) for name, values in known_levels.items()},
        Provenance(model_version, threshold, "開發資料 delivery OOF"),
        reloaded.feature_order,
    )
    if not inference.score_matches(reloaded.provenance.threshold, threshold) or reloaded.provenance.version != model_version:
        raise ValueError("套件重載後的版本或門檻與匯出設定不一致。")

    zero_column = next(name for name in contract.NUMERICAL if name.startswith("LAB_"))
    missing_column = next(name for name in contract.NUMERICAL if name != zero_column)
    cases = {
        "built_in_artificial": demo.example_fields(),
        "all_missing_with_zero": {name: "" for name in contract.RAW_ORDER},
    }
    cases["all_missing_with_zero"][zero_column] = "0"

    results = {}
    for case_name, fields in cases.items():
        parsed = contract.parse_input(fields)
        panel = contract.prepare_rows([parsed], reloaded.known_levels)
        if panel.shape != (1, 182) or tuple(panel.columns) != contract.FEATURE_ORDER:
            raise ValueError(f"人工驗收前處理特徵順序不符：{case_name}")
        if case_name == "all_missing_with_zero":
            if float(panel[zero_column].iat[0]) != 0.0:
                raise ValueError("有效零值未保留。")
            if not math.isnan(float(panel[missing_column].iat[0])):
                raise ValueError("缺失欄位未保留為缺失。")
        before, before_pool = inference.predict(original, panel)
        after, after_pool = inference.predict(reloaded, panel)
        if not (
            inference.score_matches(before.score, after.score)
            and inference.score_matches(before.raw_score, after.raw_score)
            and before.positive == after.positive
        ):
            raise ValueError(f"重載後預測結果與匯出前不一致：{case_name}")
        before_exp = explanation.explain(original, panel, before_pool, fields, before)
        after_exp = explanation.explain(reloaded, panel, after_pool, fields, after)
        if not (
            inference.score_matches(before_exp.total, after_exp.total)
            and inference.score_matches(before_exp.reconstructed, after_exp.reconstructed)
            and before_exp.narrative == after_exp.narrative
        ):
            raise ValueError(f"重載後 SHAP 結果與匯出前不一致：{case_name}")
        results[case_name] = {
            "prediction_reload_equal": True,
            "shap_reload_equal": True,
            "score": float(after.score),
            "positive": bool(after.positive),
            "feature_count": len(reloaded.feature_order),
            "shap_group_count": int(len(after_exp.factors)),
            "class_matches_threshold": bool(after.positive == (after.score >= threshold)),
        }

    probe_panel = contract.prepare_rows([contract.parse_input(cases["built_in_artificial"])], reloaded.known_levels)
    probe = inference.predict(reloaded, probe_panel)[0]
    if not inference.classify(probe.score, probe.score):
        raise ValueError("門檻等值邊界檢查失敗（score == threshold 須判為陽性）。")
    below = math.nextafter(probe.score, 0.0)
    if probe.score > 0.0 and inference.classify(below, probe.score):
        raise ValueError("門檻下界檢查失敗。")

    return {
        "status": "passed",
        "model_version": model_version,
        "fit_id": fit_id,
        "positive_weight": weight,
        "threshold": threshold,
        "test_data_opened": False,
        "synthetic_cases": results,
        "threshold_boundary_ge_passed": True,
        "python_reload_prediction_and_shap_match": True,
        "shap_addition_verified_by_desktop_contract": True,
        "feature_order_verified": True,
        "valid_zero_preserved": True,
        "explanation_language": "Traditional Chinese",
    }


def _write_staging_bundle(
    staging_dir: Path,
    model: catboost.CatBoostClassifier,
    known_levels: dict[str, list[str]],
    *,
    model_version: str,
    training_scope: str,
    threshold_source: str,
    source_sha: str,
    split_seed: int,
    split_sha: str,
    training_rows: int,
    positive_rows: int,
    weight: int,
    threshold: float,
    model_parameters: dict[str, Any],
    mode: str,
    run_id: str,
    created_at: str,
    feature_order: tuple[str, ...],
) -> tuple[str, str, dict[str, str]]:
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    model_path = staging_dir / "model.cbm"
    model.save_model(str(model_path), format="cbm")
    model_sha = k4_data.sha_file(model_path)

    preprocessing_body = {
        "contract": contract.CONTRACT_VERSION,
        "training_scope": training_scope,
        "source_sha256": source_sha,
        "split_seed": split_seed,
        "split_sha256": split_sha,
        "raw_feature_order": list(contract.RAW_ORDER),
        "feature_order": list(feature_order),
        "categorical_features": list(contract.selected_categories(feature_order)),
        "icd_reference_sha256": contract.REFERENCE_HASHES,
        "known_icd_levels": known_levels,
        "model_parameters": model_parameters,
    }
    preprocessing_sha = k4_data.sha_bytes(k4_data.canonical_json(preprocessing_body))
    fit_basis = {
        "contract": contract.CONTRACT_VERSION,
        "model_sha256": model_sha,
        "preprocessing_body_sha256": preprocessing_sha,
        "source_sha256": source_sha,
        "split_sha256": split_sha,
        "model_version": model_version,
        "catboost_version": catboost.__version__,
        "positive_weight": weight,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "selection_scope": "delivery_oof",
        "training_mode": mode,
        "run_id": run_id,
    }
    fit_id = k4_data.sha_bytes(k4_data.canonical_json(fit_basis))
    preprocessing = {**preprocessing_body, "fit_id": fit_id, "model_sha256": model_sha}
    threshold_rule = {
        "fit_id": fit_id,
        "model_sha256": model_sha,
        "threshold": threshold,
        "comparison": ">=",
        "source": threshold_source,
        "selection_scope": "delivery_oof",
        "split_seed": split_seed,
        "split_sha256": split_sha,
        "oof_rows": training_rows,
        "positive_weight": weight,
        "selection_rule": "positive-class F1; threshold ties choose closest to 0.5, then lower threshold",
    }
    atomic_json(staging_dir / "preprocessing.json", preprocessing)
    atomic_json(staging_dir / "threshold.json", threshold_rule)
    hashes = {name: k4_data.sha_file(staging_dir / name) for name in ("model.cbm", "preprocessing.json", "threshold.json")}
    manifest = {
        "contract": contract.CONTRACT_VERSION,
        "kind": "delivery",
        "model_version": model_version,
        "catboost_version": catboost.__version__,
        "fit_id": fit_id,
        "positive_weight": weight,
        "training_rows": training_rows,
        "positive_rows": positive_rows,
        "source_sha256": source_sha,
        "split_seed": split_seed,
        "split_sha256": split_sha,
        "training_mode": mode,
        "is_synthetic": mode == k4_data.MODE_SYNTHETIC,
        "run_id": run_id,
        "created_at": created_at,
        "sha256": hashes,
    }
    if feature_order != contract.FEATURE_ORDER:
        manifest["feature_selection"] = contract.SELECTED_FEATURE_SCHEMA
    atomic_json(staging_dir / "manifest.json", manifest)
    return fit_id, model_sha, hashes


def _estimate_eta(fit_durations: list[float], remaining_new_fits: int) -> float | None:
    if remaining_new_fits <= 0 or not fit_durations:
        return None
    avg = sum(fit_durations) / len(fit_durations)
    # Include 1 full refit estimate (~1.15x fold fit).
    return round(avg * (remaining_new_fits + 1.15), 2)


def run_training(
    *,
    mode: str,
    data_path: Path,
    run_dir: Path,
    candidate_root: Path,
    private_dir: Path,
    device: str,
    run_id: str,
    model_label: str = "",
    synthetic_iterations: int = 60,
    allow_cache_reuse: bool = True,
    features: list[str] | tuple[str, ...] | None = None,
) -> int:
    emitter = EventEmitter(run_dir, run_id)
    created_at = _now_iso()
    staging_dir = run_dir / "staging-bundle"
    audit_dir = run_dir / "audit"
    oof_cache_dir = run_dir / "oof-caches"
    oof_cache_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "run_id": run_id,
        "mode": mode,
        "device": device,
        "data_display_name": data_path.name,
        "status": "running",
        "started_at": created_at,
        "completed_folds": 0,
        "total_folds": 15,
        "cache_hits": 0,
        "new_fits": 0,
        "full_refit_done": False,
        "resume_supported": False,
    }

    try:
        feature_order = contract.select_features(features)
        feature_columns = list(feature_order)
        full_categories = list(contract.selected_categories(feature_order))
        feature_plan = contract.feature_plan_name(feature_order)
        allow_cache_reuse = allow_cache_reuse and feature_order == contract.FEATURE_ORDER
        meta.update(feature_plan=feature_plan, feature_order=feature_columns)
        # 0. Strict hardware / version check (never silent fallback to CPU).
        if device == "gpu":
            gpu = k4_data.inspect_gpu()
            if not gpu.available:
                raise ValueError(f"GPU 不可用：{gpu.reason}")
        elif mode == k4_data.MODE_FORMAL:
            raise ValueError("正式交付訓練請使用可用的 CUDA GPU。")
        if catboost.__version__ != k4_data.EXPECTED_CATBOOST_VERSION:
            raise ValueError(f"CatBoost 版本為 {catboost.__version__}，K4 契約要求 {k4_data.EXPECTED_CATBOOST_VERSION}。")

        emitter.emit(
            "started",
            mode=mode,
            device=device,
            total_folds=15,
            full_refits=1,
            started_at=created_at,
            resume_supported=False,
        )
        emitter.update_meta(meta)

        # 1. Inspect & validate dataset.
        _check_cancel(run_dir)
        emitter.emit("stage", stage="inspect_data", message="正在檢查資料契約、分折與 ICD 參照檔…")
        t_inspect = time.perf_counter()
        report = k4_data.inspect_dataset(data_path, mode=mode, private_dir=private_dir)
        if not report.ok:
            raise ValueError("資料檢查未通過：" + "；".join(report.blocking_reasons))

        if not allow_cache_reuse:
            report = replace(report, cache_plan={
                **report.cache_plan, "reusable_historical": 0, "reusable_prior_build": 0,
                "estimated_new_fits": 15, "note": "此設定將重新擬合 15 組折級模型。",
            })
        task_fingerprint = k4_data.sha_bytes(
            k4_data.canonical_json(
                {
                    "mode": mode,
                    "device": device,
                    "source_sha256": report.source_sha256,
                    "split_sha256": report.split_sha256,
                    "split_seed": report.split_seed,
                    "weights": list(k4_data.WEIGHTS),
                    "catboost_version": catboost.__version__,
                    "feature_order": feature_columns,
                }
            )
        )
        meta["task_fingerprint"] = task_fingerprint
        meta["source_sha256"] = report.source_sha256
        meta["split_sha256"] = report.split_sha256
        meta["rows"] = report.rows
        meta["positive_rows"] = report.positive_rows
        emitter.update_meta(meta)
        inspect_elapsed = round(time.perf_counter() - t_inspect, 3)
        emitter.emit(
            "data_checked",
            summary=report.to_safe_dict(),
            cache_plan=report.cache_plan,
            task_fingerprint=task_fingerprint,
            inspect_elapsed_sec=inspect_elapsed,
        )

        # 2. Load data & build 5-fold patient-grouped delivery OOF for fixed weights 1 / 2 / 4.
        _check_cancel(run_dir)
        emitter.emit("stage", stage="oof_crossfit", message="正在建立或重用五折病患分組 delivery OOF（權重 1／2／4）…")
        t_oof = time.perf_counter()
        reused_records: list[dict[str, Any]] = []
        fitted_records: list[dict[str, Any]] = []
        rejected_records: list[dict[str, Any]] = []
        fit_durations: list[float] = []
        completed_folds = 0

        if mode == k4_data.MODE_FORMAL:
            source, feature, config = k4_data.research.load_inputs()
            _, _, fold_ids, plans, _ = k4_data.historical.check_source(source)
            truth = np.asarray(source["truth"], dtype=np.uint8)
            groups = np.asarray(source["patient_group_sha256"], dtype=str)
            split_seed = int(config["seed"])
            split_sha = str(config["split_sha"])
            source_sha = report.source_sha256
            candidate_scores = {w: np.full(len(truth), np.nan, dtype=np.float64) for w in k4_data.WEIGHTS}

            # Prepare read-only historical cache verification context.
            hist_root = private_dir / "esur-block-record-k-20260914-v1"
            build_root = private_dir / "esur-k4-desktop-v1-build" / "oof-caches"
            verified_path = hist_root / "K4-oof-verified.npz"
            report_doc = contract.PROJECT / "docs" / "ESUR_ICD_BLOCK_RECORD_K_20260914.json"
            engine_identity = None
            historical_weights: dict[int, int] = {}
            verified_cat = None
            if allow_cache_reuse and verified_path.is_file() and report_doc.is_file():
                try:
                    preflight = k4_data.research.read(hist_root / "preflight.json")
                    complete = k4_data.research.read(hist_root / "catboost" / "complete.json")
                    cfg_digest = k4_data.research.bytes_digest(config)
                    cand_engine_id = k4_data.research.bytes_digest(
                        dict(frozen=config, engine="catboost", version=catboost.__version__)
                    )
                    if (
                        preflight.get("status") == "passed"
                        and preflight.get("identity") == cfg_digest
                        and complete.get("identity") == cfg_digest
                        and complete.get("engine_identity") == cand_engine_id
                    ):
                        with np.load(verified_path, allow_pickle=False) as verified:
                            if np.array_equal(verified["truth"], truth) and np.array_equal(verified["folds"], fold_ids):
                                engine_identity = cand_engine_id
                                verified_cat = np.asarray(verified["cat"], dtype=np.float64)
                                historical_weights = {
                                    int(item["fold"]): int(item["cat_positive_weight"])
                                    for item in k4_data.research.read(report_doc)["results"]["K4"]["folds"]
                                }
                except Exception:
                    engine_identity = None

            estimated_new_total = int(report.cache_plan.get("estimated_new_fits", 15)) if allow_cache_reuse else 15
            for plan in plans:
                fold = int(plan["fold"])
                train = np.asarray(plan["train"], dtype=np.int64)
                valid = np.asarray(plan["valid"], dtype=np.int64)
                for weight in k4_data.WEIGHTS:
                    _check_cancel(run_dir)
                    t_step = time.perf_counter()
                    probability = None
                    action = "fitted"
                    cache_source = ""

                    if allow_cache_reuse and engine_identity is not None:
                        hist_file = hist_root / "catboost" / f"K4-fold{fold}-outer-w{weight}.npz"
                        prob = k4_data._read_verified_cache(hist_file, engine_identity, train, valid)
                        if prob is not None:
                            if weight == historical_weights.get(fold) and verified_cat is not None:
                                if not np.array_equal(prob, verified_cat[valid]):
                                    rejected_records.append({"fold": fold, "weight": weight, "reason": "verified OOF mismatch"})
                                    prob = None
                            if prob is not None:
                                probability = prob
                                action = "reused"
                                cache_source = "historical_research"
                                reused_records.append({"fold": fold, "weight": weight, "source": cache_source, "sha256": k4_data.sha_file(hist_file)})
                        elif hist_file.is_file():
                            rejected_records.append({"fold": fold, "weight": weight, "reason": "identity/train/query mismatch"})

                        if probability is None:
                            build_file = build_root / f"K4-fold{fold}-outer-w{weight}.npz"
                            local_id = k4_data.research.bytes_digest(
                                {
                                    "engine_identity": engine_identity,
                                    "panel": "K4",
                                    "fold": fold,
                                    "weight": weight,
                                    "train": train.tolist(),
                                    "query": valid.tolist(),
                                }
                            )
                            prob = k4_data._read_verified_cache(build_file, local_id, train, valid)
                            if prob is not None:
                                probability = prob
                                action = "reused"
                                cache_source = "prior_delivery_build"
                                reused_records.append({"fold": fold, "weight": weight, "source": cache_source, "sha256": k4_data.sha_file(build_file)})

                    if probability is None:
                        x, _ = k4_data.research.make_view(source, feature, "K4", train, valid, "catboost")
                        x = x.loc[:, feature_columns]
                        params = _catboost_params(weight, split_seed, device, mode=mode, synthetic_iterations=synthetic_iterations)
                        model = catboost.CatBoostClassifier(**params, verbose=False)
                        model.fit(x.iloc[: len(train)], truth[train], cat_features=full_categories)
                        if list(model.classes_) != [0, 1]:
                            raise ValueError(f"折次 {fold} 權重 {weight} 的類別順序異常。")
                        probability = np.asarray(model.predict_proba(x.iloc[len(train) :])[:, 1], dtype=np.float64)
                        if probability.shape != (len(valid),) or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
                            raise ValueError(f"折次 {fold} 權重 {weight} 的預測機率無效。")
                        local_cache = oof_cache_dir / f"K4-fold{fold}-outer-w{weight}.npz"
                        local_id = k4_data.sha_bytes(
                            k4_data.canonical_json({"task_fingerprint": task_fingerprint, "fold": fold, "weight": weight})
                        )
                        atomic_npz(local_cache, identity=np.asarray(local_id), train=train, query=valid, probability=probability)
                        step_sec = time.perf_counter() - t_step
                        fit_durations.append(step_sec)
                        fitted_records.append({"fold": fold, "weight": weight, "elapsed_sec": round(step_sec, 3)})
                    else:
                        step_sec = time.perf_counter() - t_step

                    if np.isfinite(candidate_scores[weight][valid]).any():
                        raise ValueError(f"OOF 折次重疊：fold={fold}, weight={weight}")
                    candidate_scores[weight][valid] = probability
                    completed_folds += 1
                    remaining_new = max(estimated_new_total - len(fitted_records), 0)
                    eta = _estimate_eta(fit_durations, remaining_new)
                    meta.update(
                        completed_folds=completed_folds,
                        cache_hits=len(reused_records),
                        new_fits=len(fitted_records),
                    )
                    emitter.update_meta(meta)
                    emitter.emit(
                        "fold_progress",
                        completed_folds=completed_folds,
                        total_folds=15,
                        fold=fold,
                        weight=weight,
                        action=action,
                        cache_source=cache_source,
                        cache_hits=len(reused_records),
                        new_fits=len(fitted_records),
                        fold_elapsed_sec=round(step_sec, 3),
                        eta_sec=eta,
                    )

            raw_rows = source["frame"].to_dict(orient="records")
            known_levels = _make_known_levels(raw_rows)
            full_panel = contract.prepare_rows(raw_rows, {k: frozenset(v) for k, v in known_levels.items()})
            evaluation_protocol = "交付設定選擇 OOF（20260914 病患分組五折；非外五內三研究評估或正式測試分數）"
            training_scope = f"完整 {len(truth):,} 筆 ESUR 開發資料；未使用正式測試資料"
            threshold_source = (
                "開發資料 delivery OOF｜20260914 病患分組預先固定五折；"
                "固定 CatBoost 陽性權重候選 1/2/4；依原版 optimize_f1_threshold 最大化正類 F1。"
            )
            default_label = f"ESUR CatBoost {feature_plan} 交付候選｜{created_at[:16].replace('T', ' ')}"
        else:
            # Synthetic acceptance real-fit K4 pipeline (identical K4 feature & CV contract).
            raw_frame, truth, groups, split_seed, source_sha = k4_data.load_synthetic_dataset_arrays(data_path)
            splits, splitter = create_cv_splits(truth, groups, n_splits=5, seed=split_seed)
            if splitter != "StratifiedGroupKFold" or len(splits) != 5:
                raise ValueError("人工驗收資料無法建立五折病患分組。")
            fold_ids = np.zeros(len(truth), dtype=np.uint8)
            for fold_no, (_, valid_idx) in enumerate(splits, start=1):
                fold_ids[valid_idx] = fold_no
            split_sha = k4_data.sha_bytes(fold_ids.tobytes())
            raw_rows = [contract.parse_input({col: ("" if pd.isna(row[col]) else str(row[col])) for col in contract.RAW_ORDER}) for row in raw_frame.to_dict(orient="records")]
            full_hierarchy = contract.diagnosis_levels(raw_rows)
            candidate_scores = {w: np.full(len(truth), np.nan, dtype=np.float64) for w in k4_data.WEIGHTS}

            for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
                train = np.asarray(train_idx, dtype=np.int64)
                valid = np.asarray(valid_idx, dtype=np.int64)
                # Fold-local I1 diagnosis levels learned ONLY from training split!
                fold_known = {
                    lvl: frozenset(full_hierarchy[lvl].iloc[train].dropna().astype(str))
                    for lvl in contract.LEVELS
                }
                fold_rows = [raw_rows[i] for i in np.r_[train, valid]]
                fold_panel = contract.prepare_rows(fold_rows, fold_known).loc[:, feature_columns]
                x_train = fold_panel.iloc[: len(train)]
                x_valid = fold_panel.iloc[len(train) :]

                for weight in k4_data.WEIGHTS:
                    _check_cancel(run_dir)
                    t_step = time.perf_counter()
                    params = _catboost_params(weight, split_seed, device, mode=mode, synthetic_iterations=synthetic_iterations)
                    model = catboost.CatBoostClassifier(**params, verbose=False)
                    model.fit(x_train, truth[train], cat_features=full_categories)
                    if list(model.classes_) != [0, 1]:
                        raise ValueError(f"折次 {fold} 權重 {weight} 的類別順序異常。")
                    probability = np.asarray(model.predict_proba(x_valid)[:, 1], dtype=np.float64)
                    if probability.shape != (len(valid),) or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
                        raise ValueError(f"折次 {fold} 權重 {weight} 的預測機率無效。")
                    local_cache = oof_cache_dir / f"K4-fold{fold}-outer-w{weight}.npz"
                    local_id = k4_data.sha_bytes(
                        k4_data.canonical_json({"task_fingerprint": task_fingerprint, "fold": fold, "weight": weight})
                    )
                    atomic_npz(local_cache, identity=np.asarray(local_id), train=train, query=valid, probability=probability)
                    step_sec = time.perf_counter() - t_step
                    fit_durations.append(step_sec)
                    fitted_records.append({"fold": fold, "weight": weight, "elapsed_sec": round(step_sec, 3)})

                    if np.isfinite(candidate_scores[weight][valid]).any():
                        raise ValueError(f"OOF 折次重疊：fold={fold}, weight={weight}")
                    candidate_scores[weight][valid] = probability
                    completed_folds += 1
                    remaining_new = max(15 - len(fitted_records), 0)
                    eta = _estimate_eta(fit_durations, remaining_new)
                    meta.update(
                        completed_folds=completed_folds,
                        cache_hits=0,
                        new_fits=len(fitted_records),
                    )
                    emitter.update_meta(meta)
                    emitter.emit(
                        "fold_progress",
                        completed_folds=completed_folds,
                        total_folds=15,
                        fold=fold,
                        weight=weight,
                        action="fitted",
                        cache_source="",
                        cache_hits=0,
                        new_fits=len(fitted_records),
                        fold_elapsed_sec=round(step_sec, 3),
                        eta_sec=eta,
                    )

            known_levels = _make_known_levels(raw_rows)
            full_panel = contract.prepare_rows(raw_rows, {k: frozenset(v) for k, v in known_levels.items()})
            evaluation_protocol = "人工合成驗收交付設定選擇 OOF（五折病患分組；僅供流程驗收，非正式研究或測試成績）"
            training_scope = f"人工合成驗收資料 {len(truth):,} 筆（{report.distinct_patients} 位合成病患）；未使用正式開發或測試資料"
            threshold_source = (
                "人工合成驗收 delivery OOF｜病患分組五折；"
                "固定 CatBoost 陽性權重候選 1/2/4；依原版 optimize_f1_threshold 最大化正類 F1。"
            )
            default_label = f"人工合成驗收｜CatBoost {feature_plan}｜{created_at[:16].replace('T', ' ')}"

        oof_elapsed = round(time.perf_counter() - t_oof, 3)

        # 3. Select fixed positive weight & delivery threshold via optimize_f1_threshold.
        _check_cancel(run_dir)
        emitter.emit("stage", stage="select_weight_threshold", message="正在以 delivery OOF 選擇固定陽性權重與 F1 門檻…")
        for w in k4_data.WEIGHTS:
            if not np.isfinite(candidate_scores[w]).all():
                raise ValueError(f"權重 {w} 的 delivery OOF 預測不完整。")

        weight_candidates: dict[str, dict[str, Any]] = {}
        for w in k4_data.WEIGHTS:
            opt = optimize_f1_threshold(truth, candidate_scores[w])
            metrics = _binary_metrics(truth, candidate_scores[w], float(opt.threshold))
            weight_candidates[str(w)] = metrics

        selected_weight = max(k4_data.WEIGHTS, key=lambda w: (weight_candidates[str(w)]["f1"], -w))
        selected_metrics = weight_candidates[str(selected_weight)]
        selected_threshold = float(selected_metrics["threshold"])
        fold_metrics = _compute_fold_metrics(truth, candidate_scores[selected_weight], fold_ids, selected_threshold)

        atomic_npz(
            audit_dir / "k4-delivery-oof.npz",
            truth=truth,
            patient_group_sha256=groups,
            folds=fold_ids,
            **{f"weight_{w}": candidate_scores[w] for w in k4_data.WEIGHTS},
        )
        selection_doc = {
            "status": "locked",
            "mode": mode,
            "evaluation_protocol": evaluation_protocol,
            "protocol": {
                "source_sha256": source_sha,
                "split_seed": split_seed,
                "split_sha256": split_sha,
                "rows": int(len(truth)),
                "positive_rows": int(np.sum(truth == 1)),
                "negative_rows": int(np.sum(truth == 0)),
                "distinct_patients": int(len(np.unique(groups))),
                "outer_folds": 5,
                "patient_grouped": True,
            },
            "feature_contract": {
                "raw_input_count": 143,
                "processed_feature_count": len(feature_columns),
                "categorical_count": len(full_categories),
                "feature_order_sha256": k4_data.sha_bytes(k4_data.canonical_json(feature_columns)),
            },
            "weight_candidates": weight_candidates,
            "selected_positive_weight": selected_weight,
            "selected_threshold": selected_threshold,
            "selected_oof_metrics": selected_metrics,
            "fold_metrics": fold_metrics,
            "selection_rule": "positive-class F1 on fixed-weight 5-fold patient-disjoint delivery OOF; threshold ties choose closest to 0.5 then lower; weight ties choose smaller weight.",
            "oof_is_selection_data_not_an_independent_result": True,
            "cache_audit": {
                "reused": reused_records,
                "new_fits": fitted_records,
                "rejected": rejected_records,
            },
            "full_refit_rows": int(len(truth)),
            "official_test_file_read": False,
        }
        atomic_json(audit_dir / "k4-selection.json", selection_doc)
        emitter.emit(
            "selection_done",
            selected_weight=selected_weight,
            selected_threshold=selected_threshold,
            candidates=weight_candidates,
            oof_metrics=selected_metrics,
            fold_metrics=fold_metrics,
            evaluation_protocol=evaluation_protocol,
        )

        # 4. Full development data refit with selected weight.
        _check_cancel(run_dir)
        emitter.emit("stage", stage="full_refit", message=f"正在使用選定權重 {selected_weight} 進行全量資料擬合（{len(truth):,} 筆）…")
        emitter.emit("full_refit_started", weight=selected_weight, rows=int(len(truth)))
        t_full = time.perf_counter()
        full_params = _catboost_params(selected_weight, split_seed, device, mode=mode, synthetic_iterations=synthetic_iterations)
        full_model = catboost.CatBoostClassifier(**full_params, verbose=False)
        full_model.fit(full_panel.loc[:, feature_columns], truth, cat_features=full_categories)
        inference.validate_model(full_model, feature_order)
        full_elapsed = round(time.perf_counter() - t_full, 3)
        meta["full_refit_done"] = True
        emitter.update_meta(meta)
        emitter.emit("full_refit_done", fit_elapsed_sec=full_elapsed)

        # 5. Stage bundle & run reload + synthetic acceptance validation.
        _check_cancel(run_dir)
        emitter.emit("stage", stage="bundle_validate", message="正在寫入候選套件並以人工資料驗收重載、特徵順序、零值、門檻與 SHAP…")
        t_val = time.perf_counter()
        model_version = model_label.strip() if model_label.strip() else default_label
        fit_id, model_sha, hashes = _write_staging_bundle(
            staging_dir,
            full_model,
            known_levels,
            model_version=model_version,
            training_scope=training_scope,
            threshold_source=threshold_source,
            source_sha=source_sha,
            split_seed=split_seed,
            split_sha=split_sha,
            training_rows=int(len(truth)),
            positive_rows=int(np.sum(truth == 1)),
            weight=selected_weight,
            threshold=selected_threshold,
            model_parameters=full_params,
            mode=mode,
            run_id=run_id,
            created_at=created_at,
            feature_order=feature_order,
        )
        acceptance = _validate_staging_bundle(
            staging_dir,
            full_model,
            known_levels,
            model_version,
            selected_threshold,
            selected_weight,
            fit_id,
        )
        val_elapsed = round(time.perf_counter() - t_val, 3)
        atomic_json(audit_dir / "synthetic-acceptance.json", acceptance)
        emitter.emit("validation_done", status="passed", checks=acceptance, validation_elapsed_sec=val_elapsed)

        # Final cancel gate BEFORE promoting candidate into candidate_root.
        _check_cancel(run_dir)
        candidate_id = f"{run_id}-{fit_id[:8]}"
        candidate_root.mkdir(parents=True, exist_ok=True)
        final_bundle = candidate_root / candidate_id
        if final_bundle.exists():
            raise ValueError(f"候選模型目錄已存在：{candidate_id}")
        staging_dir.replace(final_bundle)

        total_elapsed = emitter.elapsed_sec
        report_doc_out = {
            "status": "accepted",
            "candidate_id": candidate_id,
            "run_id": run_id,
            "task_fingerprint": task_fingerprint,
            "mode": mode,
            "is_synthetic": mode == k4_data.MODE_SYNTHETIC,
            "device": device,
            "created_at": created_at,
            "model_version": model_version,
            "feature_plan": feature_plan,
            "feature_order": feature_columns,
            "bundle_dir": str(final_bundle),
            "fit_id": fit_id,
            "model_sha256": model_sha,
            "threshold_version": hashes["threshold.json"][:12],
            "positive_weight": selected_weight,
            "threshold": selected_threshold,
            "threshold_source": threshold_source,
            "selection_scope": "delivery_oof",
            "evaluation_protocol": evaluation_protocol,
            "source_sha256": source_sha,
            "split_seed": split_seed,
            "split_sha256": split_sha,
            "training_rows": int(len(truth)),
            "positive_rows": int(np.sum(truth == 1)),
            "negative_rows": int(np.sum(truth == 0)),
            "distinct_patients": int(len(np.unique(groups))),
            "oof_metrics": selected_metrics,
            "weight_candidates": weight_candidates,
            "fold_metrics": fold_metrics,
            "cache_reused": len(reused_records),
            "new_oof_fits": len(fitted_records),
            "rejected_caches": len(rejected_records),
            "total_fold_requests": 15,
            "full_refits": 1,
            "timings": {
                "inspect_sec": inspect_elapsed,
                "oof_sec": oof_elapsed,
                "full_refit_sec": full_elapsed,
                "validation_sec": val_elapsed,
                "total_sec": total_elapsed,
            },
            "acceptance": acceptance,
            "official_test_file_read": False,
        }
        report_path = audit_dir / "training-report.json"
        atomic_json(report_path, report_doc_out)

        meta.update(
            status="accepted",
            candidate_id=candidate_id,
            bundle_dir=str(final_bundle),
            report_path=str(report_path),
            fit_id=fit_id,
            model_version=model_version,
        )
        emitter.update_meta(meta)
        emitter.emit("stage", stage="completed", message="訓練與套件驗收已完成，已加入模型管理清單。")
        emitter.emit(
            "completed",
            status="accepted",
            candidate_id=candidate_id,
            bundle_dir=str(final_bundle),
            report_path=str(report_path),
            summary=report_doc_out,
        )
        return 0

    except CancelledError as error:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        for tmp_file in oof_cache_dir.glob("*.tmp*"):
            tmp_file.unlink(missing_ok=True)
        saved_checkpoints = sorted(p.name for p in oof_cache_dir.glob("*.npz"))
        meta.update(
            status="cancelled",
            cancel_reason=str(error),
            saved_checkpoints=saved_checkpoints,
        )
        emitter.update_meta(meta)
        emitter.emit("stage", stage="cancelled", message="訓練任務已安全取消，保留已完成寫入的折級檢查點。")
        emitter.emit(
            "cancelled",
            status="cancelled",
            completed_folds=meta.get("completed_folds", 0),
            saved_checkpoints=len(saved_checkpoints),
            message=str(error),
        )
        return 130

    except Exception as error:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        for tmp_file in oof_cache_dir.glob("*.tmp*"):
            tmp_file.unlink(missing_ok=True)
        message = str(error) or type(error).__name__
        meta.update(status="failed", error_type=type(error).__name__, error_message=message)
        emitter.update_meta(meta)
        emitter.emit("stage", stage="failed", message=f"訓練失敗：{message}")
        emitter.emit("failed", status="failed", error_code=type(error).__name__, message=message)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ESUR CatBoost K4 isolated delivery training runner")
    parser.add_argument("--mode", choices=(k4_data.MODE_FORMAL, k4_data.MODE_SYNTHETIC), required=True)
    parser.add_argument("--data", type=Path, required=True, help="Path to validated dataset")
    parser.add_argument("--run-dir", type=Path, required=True, help="Dedicated isolated run directory")
    parser.add_argument("--candidate-root", type=Path, required=True, help="Directory for accepted candidate bundles")
    parser.add_argument("--private-dir", type=Path, default=k4_data.research.PRIVATE, help="Read-only private cache root")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--model-label", type=str, default="")
    parser.add_argument("--synthetic-iterations", type=int, default=60)
    parser.add_argument("--no-cache-reuse", action="store_true")
    parser.add_argument("--features", type=json.loads, help="JSON list of model columns")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_training(
        mode=args.mode,
        data_path=args.data,
        run_dir=args.run_dir,
        candidate_root=args.candidate_root,
        private_dir=args.private_dir,
        device=args.device,
        run_id=args.run_id,
        model_label=args.model_label,
        synthetic_iterations=args.synthetic_iterations,
        allow_cache_reuse=not args.no_cache_reuse,
        features=args.features,
    )


if __name__ == "__main__":
    raise SystemExit(main())
