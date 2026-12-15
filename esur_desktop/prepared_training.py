"""Read already prepared feature tables and build fold-local model inputs."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from surgery_risk.cross_validation import create_cv_splits
from surgery_risk.real_data_spec import MISSING_CATEGORY, is_missing, parse_binary_label, parse_numeric

from . import contract
from .tabular import data_rows, table_rows


MODE = "prepared"
LABELS = {"opwithin72hr", "label"}
GROUPS = {"hisnummark", "patient_id", "__patient_group"}
ENCOUNTER_IDS = ("hcaseno", "encounter_id", "record_id")
EXCLUDED = LABELS | GROUPS | {"no", "id", "hcaseno", "encounter_id", "row_id", "record_id",
                            "patient_group_sha256", "prediction", "prediction_score", "predicted_label",
                            "probability", "fold", "fold_id", "target", "answer"}
KNOWN_CATEGORICAL = frozenset(name.casefold() for name in (*contract.CATEGORICAL, *contract.BINARY))


@dataclass
class PreparedTable:
    frame: pd.DataFrame
    truth: np.ndarray
    groups: np.ndarray
    excluded: tuple[str, ...]
    categorical: tuple[str, ...]
    source_rows: tuple[int, ...]
    feature_positions: tuple[int, ...]
    encounter_column: str | None
    encounters: tuple[str | None, ...]
    schema: dict


def _header(records):
    header = tuple(contract.text(value).strip() for value in next(records, ()))
    named = [name.casefold() for name in header if name]
    if not named or len(named) != len(set(named)):
        raise ValueError("請使用第一列作為標頭，欄位名稱不得重複。")
    return header


def _suggest_mapping(header):
    labels = [name for name in header if name.casefold() in LABELS]
    groups = [name for name in header if name.casefold() in GROUPS]
    encounter = next((name for candidate in ENCOUNTER_IDS for name in header if name.casefold() == candidate), "")
    return dict(label=labels[0] if len(labels) == 1 else "", group=groups[0] if len(groups) == 1 else "",
                encounter=encounter, positive=None, negative=None)


def inspect_header(path: Path):
    with table_rows(path) as records:
        header = _header(records)
    return {"columns": [name for name in header if name], "mapping": _suggest_mapping(header)}


def _validate_mapping(header, mapping):
    if mapping is None:
        mapping = _suggest_mapping(header)
    if (not isinstance(mapping, dict) or set(mapping) != {"label", "group", "encounter", "positive", "negative"}
            or any(not isinstance(mapping[key], str) for key in ("label", "group", "encounter"))):
        raise ValueError("欄位對應格式無效。")
    label, group, encounter = (mapping[key] for key in ("label", "group", "encounter"))
    required = (label, group, encounter) if encounter else (label, group)
    if any(not name or name not in header for name in required) or len(set(required)) != len(required):
        raise ValueError("請指定不同的結果欄、病患分組欄與選用的就診識別欄。")
    positive, negative = mapping["positive"], mapping["negative"]
    if positive is not None or negative is not None:
        if not all(isinstance(value, str) and 0 < len(value.strip()) <= 100 and not is_missing(value)
                   and not value.strip().startswith("=") for value in (positive, negative)):
            raise ValueError("自訂標籤需要填寫有效的正類與負類值。")
        positive, negative = positive.strip(), negative.strip()
        if positive == negative:
            raise ValueError("正類與負類值必須不同。")
    return dict(label=label, group=group, encounter=encounter, positive=positive, negative=negative)


def read_table(path: Path, mapping=None) -> PreparedTable:
    # Keep cell values as supplied, then infer unspecified types from each train fold.
    with table_rows(path) as records:
        header = _header(records)
        lowered = [name.casefold() for name in header]
        schema = _validate_mapping(header, mapping)
        label_index, group_index = header.index(schema["label"]), header.index(schema["group"])
        encounter_index = header.index(schema["encounter"]) if schema["encounter"] else None
        removed = {label_index, group_index, encounter_index}
        custom_labels = {schema["positive"]: 1, schema["negative"]: 0} if schema["positive"] is not None else None
        # Unnamed columns are excluded; bracket characters are valid input names and
        # converted to engine-safe positional identifiers only at model fit time.
        fields = [index for index, name in enumerate(lowered) if name and name not in EXCLUDED and index not in removed]
        if not fields or len(fields) > 2048:
            raise ValueError("請提供 1 到 2,048 個已命名的特徵欄。")
        names = tuple(header[index] for index in fields)
        excluded = tuple(name for index, name in enumerate(header) if name and (name.casefold() in EXCLUDED or index in removed))
        values, truth, patient_groups = [], [], []
        source_rows, encounters = [], []
        digest_by_group = {}
        csv_width = len(header) if path.suffix.lower() == ".csv" else None
        for number, record in enumerate(records, start=2):
            try:
                row_cells = next(data_rows(iter((record,)), csv_width=csv_width), None)
            except ValueError as error:
                raise ValueError(f"來源第 {number} 列：{error}") from None
            if row_cells is None:
                continue
            cells = tuple(contract.text(value).strip() for value in row_cells)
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
                digest_by_group[patient] = hashlib.sha256(patient.encode()).hexdigest()
            values.append(row)
            truth.append(label)
            patient_groups.append(digest_by_group[patient])
            source_rows.append(number)
            encounter = cells[encounter_index] if encounter_index is not None else ""
            encounters.append(None if is_missing(encounter) else encounter)
    if set(truth) != {0, 1}:
        raise ValueError("開發資料需要同時包含陽性與陰性。")
    return PreparedTable(pd.DataFrame.from_records(values, columns=list(names)),
                         np.asarray(truth, dtype=np.uint8), np.asarray(patient_groups),
                         excluded, tuple(name for name in names if name.casefold() in KNOWN_CATEGORICAL),
                         tuple(source_rows), tuple(fields),
                         schema["encounter"] or None, tuple(encounters), schema)


def grouped_plans(y, groups, seed):
    outer, _ = create_cv_splits(y, groups, n_splits=5, seed=seed)
    plans = []
    for fold, (train, valid) in enumerate(outer, 1):
        inner, _ = create_cv_splits(y[train], groups[train], n_splits=3, seed=seed)
        if any(len(np.unique(y[train[fit]])) != 2 for fit, _ in inner):
            raise ValueError("病患分組後部分內折訓練資料缺少陽性或陰性，無法執行外五內三。")
        plans.append(dict(fold=fold, train=train, valid=valid,
                          inner=[(fit, query, train[fit], train[query]) for fit, query in inner]))
    return plans


def select_columns(table, requested):
    if (not isinstance(requested, list) or not requested
            or any(not isinstance(name, str) for name in requested)
            or len(requested) != len(set(requested)) or not set(requested).issubset(table.frame.columns)):
        raise ValueError("ITERATION_PREPARED_FEATURES")
    selected = set(requested)
    return tuple(name for name in table.frame.columns if name in selected)


def validate_feature_types(features, overrides):
    if not isinstance(overrides, dict) or not overrides.keys() <= set(features):
        raise ValueError("ITERATION_PREPARED_FEATURE_TYPES")
    if any(value not in ("numeric", "categorical") for value in overrides.values()):
        raise ValueError("ITERATION_PREPARED_FEATURE_TYPES")
    return overrides


def feature_view(table, features, train, valid, overrides=None):
    frame = table.frame.iloc[np.r_[train, valid]]
    columns, cats = {}, []
    for index, name in enumerate(features, 1):
        safe_name = f"feature_{index}"
        values = frame[name].tolist()
        requested = (overrides or {}).get(name, "auto")
        numeric = requested == "numeric" or (
            requested == "auto" and name not in table.categorical
            and all(parse_numeric(value).accepted for value in set(values[:len(train)]))
        )
        if numeric:
            columns[safe_name] = [parse_numeric(value).value for value in values]
            columns[safe_name] = np.asarray(columns[safe_name], dtype=float)
        else:
            cats.append(safe_name)
            columns[safe_name] = [value if not is_missing(value) else MISSING_CATEGORY for value in values]
    return pd.DataFrame(columns), cats
