"""Six-step manual CatBoost training pipeline with patient-grouped splits and zero leakage."""

from __future__ import annotations

import csv
from pathlib import Path
import re
from time import time
from uuid import uuid4

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from surgery_risk.cross_validation import create_cv_splits
from surgery_risk.real_data_spec import (
    FEATURE_ORDER as CLEANING_FEATURE_ORDER,
    is_missing,
    parse_binary_label,
    parse_numeric,
)
from surgery_risk.threshold_optimizer import optimize_f1_threshold

from . import autonomous_training, contract, exploration_features, prepared_quality, prepared_training
from .k4_runner import _binary_metrics, atomic_json


SUPPORTED_ENCODINGS = ("utf-8-sig", "cp950", "latin1")
LEAKAGE_EXCLUDED = prepared_training.EXCLUDED | frozenset({
    "optm_hr", "op_tm_hr", "surgery_interval", "surgery_time",
    "outcome", "y_true", "y_pred",
})
_EMERGENCY_REQUIRED = frozenset(CLEANING_FEATURE_ORDER) | frozenset({"hisnummark", "hcaseno", "OPwithin72hr"})


def _iter_source_rows(path: Path, encoding: str):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        if encoding not in SUPPORTED_ENCODINGS:
            raise ValueError("請選擇支援的檔案編碼（UTF-8、Big5 或 Latin-1）。")
        try:
            with path.open(encoding=encoding, newline="") as stream:
                yield from csv.reader(stream, strict=True)
        except (UnicodeError, csv.Error) as exc:
            raise ValueError("無法以目前編碼解析 CSV，請切換編碼或確認檔案格式。") from exc
        return
    if suffix != ".xlsx":
        raise ValueError("請選擇 CSV 或 Excel（.xlsx）檔案。")
    try:
        book = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    except Exception:
        raise ValueError("無法以唯讀方式開啟這個 Excel 檔。") from None
    try:
        if len(book.worksheets) < 1:
            raise ValueError("Excel 檔沒有可用的工作表。")
        yield from book.worksheets[0].values
    finally:
        book.close()


def _detect_emergency_csv(first: tuple[str, ...], second: tuple[str, ...], suffix: str) -> tuple[bool, int]:
    if suffix != ".csv":
        return False, 1
    if _EMERGENCY_REQUIRED.issubset(second):
        return True, 2
    if _EMERGENCY_REQUIRED.issubset(first):
        return True, 1
    return False, 1


def inspect_source(path: Path, *, encoding: str = "utf-8-sig", header_row: int | None = None) -> dict:
    """Inspect the first two rows of a CSV or Excel file for Step 1 of manual training."""
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".xlsx"):
        raise ValueError("請選擇 CSV 或 Excel（.xlsx）檔案。")
    if suffix == ".xlsx":
        encoding = "utf-8-sig"

    rows_iter = _iter_source_rows(path, encoding)
    first = tuple(contract.text(v).strip() for v in next(rows_iter, ()))
    second = tuple(contract.text(v).strip() for v in next(rows_iter, ()))
    if not any(first) and not any(second):
        raise ValueError("檔案內容為空，請選擇包含資料的 CSV 或 Excel。")

    is_emergency, detected_header = _detect_emergency_csv(first, second, suffix)
    chosen_header = detected_header if header_row is None else int(header_row)
    if chosen_header not in (1, 2):
        raise ValueError("表頭列只支援第 1 列或第 2 列。")
    if chosen_header == 2 and not any(second):
        raise ValueError("檔案沒有第 2 列可供作為表頭。")

    header = second if chosen_header == 2 else first
    columns = [name for name in header if name]
    row_before_header = ""
    if chosen_header == 2:
        non_empty = [cell for cell in first if cell]
        row_before_header = " · ".join(non_empty[:6])

    suggested = prepared_training._suggest_mapping(header) if columns else {
        "label": "", "group": "", "encounter": "", "positive": None, "negative": None,
    }
    return {
        "name": path.name,
        "suffix": suffix,
        "encoding": encoding,
        "headerRow": chosen_header,
        "rowBeforeHeader": row_before_header,
        "columns": columns,
        "hasDuplicateColumns": len({c.casefold() for c in columns}) != len(columns),
        "suggestedMapping": suggested,
        "isEmergencyCsv": is_emergency,
    }


def read_table_with_options(
    path: Path,
    mapping: dict,
    *,
    encoding: str = "utf-8-sig",
    header_row: int = 1,
) -> prepared_training.PreparedTable:
    """Read a prepared or raw CSV/Excel table with configurable encoding, header row, and leakage exclusions."""
    suffix = path.suffix.lower()
    if header_row not in (1, 2):
        raise ValueError("表頭列只支援第 1 列或第 2 列。")
    rows_iter = _iter_source_rows(path, encoding if suffix == ".csv" else "utf-8-sig")
    if header_row == 2:
        next(rows_iter, ())
    header = tuple(contract.text(value).strip() for value in next(rows_iter, ()))
    named = [name.casefold() for name in header if name]
    if not named or len(named) != len(set(named)):
        raise ValueError("選定的表頭列沒有有效欄名，或包含重複欄名。")

    schema = prepared_training._validate_mapping(header, mapping)
    label_index = header.index(schema["label"])
    group_index = header.index(schema["group"])
    encounter_index = header.index(schema["encounter"]) if schema["encounter"] else None
    removed = {label_index, group_index, encounter_index}
    custom_labels = {schema["positive"]: 1, schema["negative"]: 0} if schema["positive"] is not None else None
    lowered = [name.casefold() for name in header]
    fields = [
        index for index, name in enumerate(lowered)
        if name and name not in LEAKAGE_EXCLUDED and index not in removed
    ]
    if not fields or len(fields) > 2048:
        raise ValueError("排除角色與洩漏欄位後，沒有可用的特徵欄（需 1 至 2,048 欄）。")
    names = tuple(header[index] for index in fields)
    excluded = tuple(
        name for index, name in enumerate(header)
        if name and (name.casefold() in LEAKAGE_EXCLUDED or index in removed)
    )

    values, truth, patient_groups = [], [], []
    source_rows, encounters = [], []
    digest_by_group: dict[str, str] = {}
    csv_width = len(header) if suffix == ".csv" else None
    start_row = header_row + 1
    for number, record in enumerate(rows_iter, start=start_row):
        if csv_width is not None:
            if not record:
                continue
            if len(record) != csv_width:
                raise ValueError(f"來源第 {number} 列欄數與標頭不符，請檢查資料清洗設定。")
        elif not any(value is not None for value in record):
            continue
        cells = tuple(contract.text(value).strip() for value in record)
        if not any(cells):
            continue
        if len(cells) < len(header):
            cells += ("",) * (len(header) - len(cells))
        raw_label, patient = cells[label_index], cells[group_index]
        label = parse_binary_label(raw_label) if custom_labels is None else custom_labels.get(raw_label)
        if label is None or is_missing(patient) or patient.startswith("="):
            raise ValueError(f"來源第 {number} 列的結果值未符合正／負類設定，或缺少有效病患分組。")
        row = tuple(cells[index] for index in fields)
        if any(value.startswith("=") for value in row):
            raise ValueError(f"來源第 {number} 列特徵含公式，請在 Excel 貼上值或另存 UTF-8 CSV 後再匯入。")
        if patient not in digest_by_group:
            import hashlib
            digest_by_group[patient] = hashlib.sha256(patient.encode()).hexdigest()
        values.append(row)
        truth.append(label)
        patient_groups.append(digest_by_group[patient])
        source_rows.append(number)
        encounter = cells[encounter_index] if encounter_index is not None else ""
        encounters.append(None if is_missing(encounter) else encounter)

    if set(truth) != {0, 1}:
        raise ValueError("資料需要同時包含陽性與陰性個案。")
    return prepared_training.PreparedTable(
        pd.DataFrame.from_records(values, columns=list(names)),
        np.asarray(truth, dtype=np.uint8),
        np.asarray(patient_groups),
        excluded,
        tuple(name for name in names if name.casefold() in prepared_training.KNOWN_CATEGORICAL),
        tuple(source_rows),
        tuple(fields),
        schema["encounter"] or None,
        tuple(encounters),
        schema,
    )


def summarize_columns_for_manual(table: prepared_training.PreparedTable) -> tuple[dict, list[dict]]:
    """Return quality summary plus per-feature inferred types and missing counts for Steps 2, 3, and 5."""
    quality = prepared_quality.summarize(table)
    profiles = {col["name"]: col for col in quality["columns"]}
    declared_cat = set(table.categorical)
    feature_info = []
    for name in table.frame.columns:
        profile = profiles[name]
        values = set(table.frame[name].tolist())
        auto_numeric = (
            name not in declared_cat
            and all(parse_numeric(value).accepted for value in values)
        )
        feature_info.append({
            "name": name,
            "autoType": "numeric" if auto_numeric else "categorical",
            "missing": int(profile["missing"]),
            "numeric": int(profile["numeric"]),
            "text": int(profile["text"]),
            "mixed": bool(profile["mixed"]),
            "numericErrorRows": profile["numericErrorRows"],
        })
    return quality, feature_info


def group_holdout_split(
    truth: np.ndarray,
    groups: np.ndarray,
    *,
    holdout_ratio: float = 0.2,
    seed: int = 20260914,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Deterministically split rows into patient-disjoint dev and holdout sets with target ratio."""
    if type(holdout_ratio) not in (int, float) or not np.isfinite(holdout_ratio) or not 0.05 <= holdout_ratio <= 0.50:
        raise ValueError("保留集比例須介於 5% 至 50%（0.05–0.50）。")
    if type(seed) is not int or not 0 <= seed <= 2_147_483_647:
        raise ValueError("亂數種子須為 0 到 2,147,483,647 的整數。")

    n_rows = len(truth)
    if n_rows < 6:
        raise ValueError("資料筆數過少（至少需 6 筆），無法建立開發集與保留集。")

    by_group: dict[str, list[int]] = {}
    for idx, g in enumerate(groups):
        by_group.setdefault(str(g), []).append(idx)

    pos_groups: list[tuple[str, list[int]]] = []
    neg_groups: list[tuple[str, list[int]]] = []
    for g, indices in sorted(by_group.items()):
        if any(truth[i] == 1 for i in indices):
            pos_groups.append((g, indices))
        else:
            neg_groups.append((g, indices))

    if len(pos_groups) < 3:
        raise ValueError("包含陽性個案的不同病患分組不足（至少需 3 位陽性病患，以確保開發集內部驗證與保留集皆有陽性）。")
    if len(neg_groups) < 3:
        raise ValueError("僅含陰性個案的不同病患分組不足（至少需 3 位陰性病患，以確保開發集與保留集皆有陰性）。")

    rng = np.random.default_rng(seed)
    pos_order = [pos_groups[i] for i in rng.permutation(len(pos_groups))]
    neg_order = [neg_groups[i] for i in rng.permutation(len(neg_groups))]

    def pick_holdout(group_list: list[tuple[str, list[int]]], min_dev_groups: int) -> tuple[list[int], list[int]]:
        total_rows = sum(len(idxs) for _, idxs in group_list)
        target_rows = max(1, int(round(total_rows * holdout_ratio)))
        hold_idxs: list[int] = []
        dev_idxs: list[int] = []
        max_hold_groups = len(group_list) - min_dev_groups
        chosen_groups = 0
        for _, idxs in group_list:
            if chosen_groups == 0:
                hold_idxs.extend(idxs)
                chosen_groups += 1
            elif chosen_groups < max_hold_groups and len(hold_idxs) < target_rows:
                # Pick group if adding it moves us closer to target_rows
                if abs((len(hold_idxs) + len(idxs)) - target_rows) <= abs(len(hold_idxs) - target_rows):
                    hold_idxs.extend(idxs)
                    chosen_groups += 1
                else:
                    dev_idxs.extend(idxs)
            else:
                dev_idxs.extend(idxs)
        return sorted(dev_idxs), sorted(hold_idxs)

    dev_pos, hold_pos = pick_holdout(pos_order, min_dev_groups=2)
    dev_neg, hold_neg = pick_holdout(neg_order, min_dev_groups=2)

    dev = np.asarray(sorted(dev_pos + dev_neg), dtype=int)
    holdout = np.asarray(sorted(hold_pos + hold_neg), dtype=int)

    overlap = np.intersect1d(groups[dev], groups[holdout])
    if overlap.size > 0:
        raise ValueError("內部驗證失敗：開發集與保留集出現病患分組重疊。")
    if set(truth[dev].tolist()) != {0, 1}:
        raise ValueError("開發集缺少陽性或陰性個案，無法進行模型訓練，請調整比例或檢查資料。")
    if set(truth[holdout].tolist()) != {0, 1}:
        raise ValueError("保留集缺少陽性或陰性個案，無法進行保留集評估，請調整比例或亂數種子。")

    def _stats(indices: np.ndarray) -> dict:
        y = truth[indices]
        return {
            "rows": int(len(indices)),
            "patients": int(len(set(groups[indices].tolist()))),
            "positives": int(y.sum()),
            "negatives": int(len(y) - int(y.sum())),
        }

    summary = {
        "holdoutRatio": float(holdout_ratio),
        "actualHoldoutRatio": float(len(holdout) / n_rows),
        "seed": int(seed),
        "overlapPatients": 0,
        "dev": _stats(dev),
        "holdout": _stats(holdout),
    }
    return dev, holdout, summary


def validate_hyperparams(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("超參數格式無效。")
    iterations = raw.get("iterations", 100)
    depth = raw.get("depth", 5)
    learning_rate = raw.get("learningRate", raw.get("learning_rate", 0.05))
    class_weight = raw.get("classWeight", raw.get("class_weight", 1.0))
    optimize_threshold = raw.get("optimizeThreshold", raw.get("optimize_threshold", True))
    fixed_threshold = raw.get("fixedThreshold", raw.get("fixed_threshold", 0.5))

    if type(iterations) is not int or not 10 <= iterations <= 2000:
        raise ValueError("迭代次數須為 10 到 2,000 的整數。")
    if type(depth) is not int or not 2 <= depth <= 10:
        raise ValueError("樹深度須為 2 到 10 的整數。")
    if type(learning_rate) not in (int, float) or not np.isfinite(learning_rate) or not 0.001 <= learning_rate <= 0.5:
        raise ValueError("學習率須介於 0.001 和 0.5。")
    if type(class_weight) not in (int, float) or not np.isfinite(class_weight) or not 0.1 <= class_weight <= 50.0:
        raise ValueError("陽性類別權重須介於 0.1 和 50。")
    if type(optimize_threshold) is not bool:
        raise ValueError("門檻最佳化設定無效。")
    if type(fixed_threshold) not in (int, float) or not np.isfinite(fixed_threshold) or not 0.0 <= fixed_threshold <= 1.0:
        raise ValueError("固定分類門檻須介於 0 和 1。")

    return {
        "iterations": int(iterations),
        "depth": int(depth),
        "learning_rate": float(learning_rate),
        "class_weight": float(class_weight),
        "optimize_threshold": bool(optimize_threshold),
        "fixed_threshold": float(fixed_threshold),
    }


def _fit_single_catboost(
    table: prepared_training.PreparedTable,
    features: tuple[str, ...],
    train: np.ndarray,
    valid: np.ndarray,
    overrides: dict[str, str],
    missing_strategy: str,
    params: dict,
    seed: int,
):
    from catboost import CatBoostClassifier

    panel, original_cats = prepared_training.feature_view(table, features, train, valid, overrides)
    count = len(train)
    recipe = {"engine": "catboost", "preprocessing": missing_strategy, "ablation": "all"}
    panel, transform = exploration_features.fit_transform(panel, original_cats, count, recipe)
    cats = [name for name in original_cats if name in panel]
    clf = CatBoostClassifier(
        iterations=params["iterations"],
        depth=params["depth"],
        learning_rate=params["learning_rate"],
        class_weights=[1.0, params["class_weight"]],
        random_seed=seed,
        thread_count=autonomous_training._fit_threads(),
        verbose=False,
        allow_writing_files=False,
    )
    clf.fit(panel.iloc[:count], table.truth[train], cat_features=cats)
    if list(clf.classes_) != [0, 1]:
        raise ValueError("模型的分類順序不符。")
    probs = np.asarray(clf.predict_proba(panel.iloc[count:])[:, 1], dtype=float)
    return clf, probs, {
        "categorical": original_cats,
        "vocabulary": {},
        "transform": transform,
        "linear": None,
    }


def train_catboost_manual(
    table: prepared_training.PreparedTable,
    dev: np.ndarray,
    holdout: np.ndarray,
    *,
    features: list[str],
    feature_types: dict[str, str],
    missing_strategy: str,
    hyperparams: dict,
    seed: int,
):
    """Train one CatBoost model on dev, optionally optimize threshold via dev-only grouped CV, then evaluate holdout."""
    selected = prepared_training.select_columns(table, features)
    if any(name.casefold() in LEAKAGE_EXCLUDED for name in selected):
        raise ValueError("特徵清單包含角色或結果洩漏欄位，已阻擋訓練。")
    if missing_strategy not in ("native", "median"):
        raise ValueError("缺值處理方式只支援保留缺值（native）或數值中位數補值（median）。")
    if not isinstance(feature_types, dict):
        raise ValueError("欄位型態設定格式無效。")
    overrides: dict[str, str] = {}
    for name in selected:
        chosen = feature_types.get(name, "auto")
        if chosen not in ("auto", "numeric", "categorical"):
            raise ValueError(f"欄位 {name} 的型態設定無效。")
        if chosen in ("numeric", "categorical"):
            overrides[name] = chosen
    params = validate_hyperparams(hyperparams)

    dev_metrics = None
    threshold_source = "固定門檻"
    if params["optimize_threshold"]:
        dev_truth = table.truth[dev]
        dev_groups = table.groups[dev]
        n_pos_groups = len(set(dev_groups[dev_truth == 1].tolist()))
        n_neg_groups = len(set(dev_groups[dev_truth == 0].tolist()))
        n_splits = 3 if min(n_pos_groups, n_neg_groups) >= 3 else 2
        if min(n_pos_groups, n_neg_groups) < 2:
            raise ValueError("開發集內各類別的病患分組不足 2 位，無法執行內部驗證以最佳化門檻。請改用固定門檻或調整資料拆分。")
        inner, _ = create_cv_splits(dev_truth, dev_groups, n_splits=n_splits, seed=seed)
        oof = np.full(len(dev), np.nan, dtype=float)
        for in_tr, in_va in inner:
            if set(dev_truth[in_tr].tolist()) != {0, 1}:
                raise ValueError("開發集內部驗證分折缺少其中一類，請調整拆分或改用固定門檻。")
            _, fold_probs, _ = _fit_single_catboost(
                table, selected, dev[in_tr], dev[in_va], overrides, missing_strategy, params, seed,
            )
            oof[in_va] = fold_probs
        threshold = float(optimize_f1_threshold(dev_truth, oof).threshold)
        dev_metrics = _binary_metrics(dev_truth, oof, threshold)
        threshold_source = f"開發集內 {n_splits} 折病患分組驗證最佳化 F1"
    else:
        threshold = params["fixed_threshold"]

    model, holdout_probs, preprocessing = _fit_single_catboost(
        table, selected, dev, holdout, overrides, missing_strategy, params, seed,
    )
    holdout_metrics = _binary_metrics(table.truth[holdout], holdout_probs, threshold)

    cat_set = set(preprocessing["categorical"])
    resolved_types = {
        name: ("categorical" if f"feature_{idx}" in cat_set else "numeric")
        for idx, name in enumerate(selected, 1)
    }
    medians = preprocessing["transform"].get("medians", {})
    named_medians = {
        selected[int(safe_name.split("_")[1]) - 1]: value
        for safe_name, value in medians.items()
        if safe_name.startswith("feature_")
    }

    bundle_spec = {
        "format": autonomous_training.FORMAT,
        "features": list(selected),
        "feature_types": resolved_types,
        "type_overrides": overrides,
        "missing_strategy": missing_strategy,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "mapping": table.schema,
        "members": [{"engine": "catboost", **preprocessing}],
        "winner": "manual",
        "action": "fit",
        "hyperparameters": params,
    }
    summary = {
        "threshold": threshold,
        "thresholdSource": threshold_source,
        "devMetrics": dev_metrics,
        "holdoutMetrics": holdout_metrics,
        "featureCount": len(selected),
        "resolvedTypes": resolved_types,
        "typeOverrides": overrides,
        "missingStrategy": missing_strategy,
        "computedMediansCount": len(named_medians),
        "hyperparameters": params,
    }
    return model, bundle_spec, holdout_probs, summary


def save_manual_model(
    root: Path,
    *,
    name: str,
    model,
    bundle_spec: dict,
    holdout_frame: pd.DataFrame,
    holdout_probs: np.ndarray,
    split_summary: dict,
    train_summary: dict,
) -> dict:
    """Persist a trained manual CatBoost bundle compatible with autonomous_training.predict_bundle."""
    cleaned_name = re.sub(r"[\s\x00-\x1f]+", " ", str(name or "")).strip()
    if not cleaned_name or len(cleaned_name) > 80:
        raise ValueError("請輸入 1 到 80 字的模型名稱。")

    root.mkdir(parents=True, exist_ok=True)
    model_id = f"manual-{uuid4().hex}"
    folder = root / model_id
    bundle = folder / "bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    try:
        model.save_model(str(bundle / "model-0.cbm"))
        atomic_json(bundle / "bundle.json", bundle_spec)
        reloaded = autonomous_training.predict_bundle(bundle, holdout_frame, use_cache=False)
        if not np.allclose(reloaded, holdout_probs, rtol=0, atol=1e-12):
            raise ValueError("儲存後重載的模型機率不一致。")
        meta = {
            "id": model_id,
            "name": cleaned_name,
            "created": time(),
            "features": bundle_spec["features"],
            "feature_types": bundle_spec["feature_types"],
            "type_overrides": bundle_spec["type_overrides"],
            "missing_strategy": bundle_spec["missing_strategy"],
            "threshold": bundle_spec["threshold"],
            "threshold_source": bundle_spec["threshold_source"],
            "hyperparameters": bundle_spec["hyperparameters"],
            "mapping": bundle_spec["mapping"],
            "split": split_summary,
            "dev_metrics": train_summary["devMetrics"],
            "holdout": train_summary["holdoutMetrics"],
        }
        atomic_json(folder / "meta.json", meta)
    except Exception:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)
        raise

    return {
        "id": model_id,
        "name": cleaned_name,
        "threshold": bundle_spec["threshold"],
        "features": len(bundle_spec["features"]),
        "holdout": train_summary["holdoutMetrics"],
    }


def list_manual_models(root: Path) -> list[dict]:
    if not root.is_dir():
        return []
    models = []
    for folder in sorted(root.glob("manual-*")):
        meta_path = folder / "meta.json"
        bundle_path = folder / "bundle" / "bundle.json"
        if not meta_path.is_file() or not bundle_path.is_file():
            continue
        try:
            meta = autonomous_training.read_json(meta_path)
            models.append(meta)
        except (OSError, ValueError, KeyError):
            continue
    return sorted(models, key=lambda item: item.get("created", 0), reverse=True)
