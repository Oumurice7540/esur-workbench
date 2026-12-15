"""Tests for strict K4 data validation, GPU guards, model registry, and comparison rules."""

from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from esur_desktop import contract, demo, inference, k4_data, registry
def _write_verified_synthetic_bundle(
    bundle_dir: Path,
    report_path: Path,
    *,
    candidate_id: str,
    model_version: str,
    source_sha: str,
    split_sha: str,
    threshold: float = 0.58,
    weight: int = 2,
    f1: float = 0.88,
    ap: float = 0.91,
    is_synthetic: bool = True,
    rows: int = 120,
    positives: int = 60,
    corrupt_hash: bool = False,
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    loaded = demo.load_demo()
    model_path = bundle_dir / "model.cbm"
    loaded.model.save_model(str(model_path), format="cbm")
    model_sha = k4_data.sha_file(model_path)
    fit_id = k4_data.sha_bytes(f"{candidate_id}:{model_version}:{threshold}:{source_sha}".encode("utf-8"))
    preprocessing = {
        "contract": contract.CONTRACT_VERSION,
        "fit_id": fit_id,
        "model_sha256": model_sha,
        "feature_order": list(contract.FEATURE_ORDER),
        "categorical_features": list(contract.CATEGORICAL),
        "icd_reference_sha256": contract.REFERENCE_HASHES,
        "known_icd_levels": {lvl: sorted(vals) for lvl, vals in loaded.known_levels.items()},
    }
    threshold_rule = {
        "fit_id": fit_id,
        "model_sha256": model_sha,
        "threshold": threshold,
        "comparison": ">=",
        "source": "人工合成驗收 delivery OOF",
        "selection_scope": "delivery_oof",
        "split_seed": 20260914,
        "split_sha256": split_sha,
        "oof_rows": rows,
        "positive_weight": weight,
    }
    (bundle_dir / "preprocessing.json").write_text(json.dumps(preprocessing, ensure_ascii=False), encoding="utf-8")
    (bundle_dir / "threshold.json").write_text(json.dumps(threshold_rule, ensure_ascii=False), encoding="utf-8")
    hashes = {name: k4_data.sha_file(bundle_dir / name) for name in ("model.cbm", "preprocessing.json", "threshold.json")}
    if corrupt_hash:
        hashes["threshold.json"] = "0" * 64
    manifest = {
        "contract": contract.CONTRACT_VERSION,
        "kind": "delivery",
        "model_version": model_version,
        "catboost_version": inference.catboost.__version__,
        "fit_id": fit_id,
        "positive_weight": weight,
        "training_rows": rows,
        "positive_rows": positives,
        "source_sha256": source_sha,
        "split_seed": 20260914,
        "split_sha256": split_sha,
        "is_synthetic": is_synthetic,
        "created_at": "2026-12-01T23:00:00+08:00",
        "sha256": hashes,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "accepted",
        "candidate_id": candidate_id,
        "model_version": model_version,
        "bundle_dir": str(bundle_dir),
        "fit_id": fit_id,
        "positive_weight": weight,
        "threshold": threshold,
        "is_synthetic": is_synthetic,
        "created_at": "2026-12-01T23:00:00+08:00",
        "evaluation_protocol": "人工合成驗收交付設定選擇 OOF" if is_synthetic else "交付設定選擇 OOF（20260914）",
        "source_sha256": source_sha,
        "split_sha256": split_sha,
        "training_rows": rows,
        "positive_rows": positives,
        "oof_metrics": {
            "f1": f1,
            "ap": ap,
            "precision": 0.87,
            "recall": 0.89,
            "confusion_matrix": {"tn": 52, "fp": 8, "fn": 6, "tp": 54},
        },
        "fold_metrics": [],
        "acceptance": {"status": "passed", "fit_id": fit_id},
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
