"""Adapt desktop input to the historical ESUR CatBoost K4 feature path."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from surgery_risk.real_data_spec import MISSING_CATEGORY, is_missing, parse_numeric

from . import k4_features as record
from .file_revision import file_revision
from .k4_features import DX, LEVELS, UNKNOWN, diagnosis_sources, feature_spec, official_codes, text

PROJECT = Path(__file__).resolve().parents[1]


CONTRACT_VERSION = "esur-catboost-f3-i1-k4-v1"
RAW_ORDER, NUMERICAL = feature_spec("B")
RAW_CATEGORICAL = tuple(name for name in RAW_ORDER if name not in NUMERICAL)
ICD_ORDER = tuple(f"icd_{level}" for level in LEVELS)
F3_ORDER = tuple(f"f3__{metric}__{stat}" for metric in ("si", "msi", "map", "pp")
                 for stat in ("first", "max", "last", "delta"))
K_ORDER = record.K_FEATURES["K4"]
K_CATEGORICAL = (record.BLOCK, *(name for name, _ in record.INTERACTIONS))
FEATURE_ORDER = (*RAW_ORDER, *F3_ORDER, *ICD_ORDER, *K_ORDER)
CATEGORICAL = (*RAW_CATEGORICAL, *ICD_ORDER, *K_CATEGORICAL)
FEATURE_PRESETS = {"B": RAW_ORDER, "I1": (*RAW_ORDER, *ICD_ORDER), "K4": FEATURE_ORDER}
SELECTED_FEATURE_SCHEMA = "esur-feature-selection-v1"
BINARY = frozenset((*record.IMAGES, *record.PROCEDURES, "consult"))
REFERENCE_DIR = record.REFERENCE_DIR
REFERENCE_HASHES = {
    "2014.zip": "cac52fb8f2673097295a9a21b2999857f32365085b4173a92d9930d2b629def8",
    "2023.zip": "a7bfd4511dc154bff96fe0ced5fcd633bd26f997ccd6ae386f5c24595e1789b5",
    "tabular-2014.zip": "5f428f8cd2394c515a5673705a01a735a3d54d4d241d1f746eb22129f1f2b2f9",
    "tabular-2023.zip": "1055e88500773e4929eade254d1ec005d86b6b2737fce87fe504a9dc16793967",
}
TABULAR_HASHES = {str(year): REFERENCE_HASHES[f"tabular-{year}.zip"] for year in (2014, 2023)}

VITAL_LABELS = dict(hbp="收縮壓", lbp="舒張壓", pulse="脈搏", temper="體溫", breathe="呼吸速率", spo2="血氧飽和度")
LABELS = {
    "hage_y": "年齡", "psex": "性別代碼", "ER_hemgtype": "急診就醫類別代碼", "ER_hintype": "來診方式代碼",
    "TRI_etgcs": "GCS 總分", "TRI_etrts": "RTS 分數", "TRI_hurt": "疼痛分數", "TRI_gcschang": "GCS 變化代碼",
    "TRI_systemid": "檢傷分類系統代碼", "TRI_ccompid": "主訴代碼", "TRI_triageid": "檢傷級別代碼",
    "TRI_etgcse": "GCS 睜眼代碼", "TRI_etgcsv": "GCS 語言代碼", "TRI_etgcsm": "GCS 動作代碼",
    "ER_hsect": "急診科別代碼", DX: "急診主診斷 ICD-10-CM",
    "IMG_chestXray": "胸部 X 光", "IMG_Xray": "X 光", "IMG_CT": "電腦斷層 CT", "IMG_MRI": "磁振造影 MRI",
    "IMG_ECG": "心電圖 ECG", "IMG_SONO": "超音波", "PROC_transfusion": "輸血", "PROC_intub": "氣管插管",
    "PROC_endo": "內視鏡代碼", "PROC_chestintub": "胸管置入", "consult": "會診指示",
    "orcatgy": "會診類別代碼", "orfreqn": "會診頻次代碼", "orclsect": "會診科別代碼", "orselect": "會診選項代碼",
    **{f"VS_{key}{i}": f"{label} {i}" for key, label in VITAL_LABELS.items() for i in range(1, 11)},
    **{f"TRI_gturn{i}": f"檢傷判定代碼 {i}" for i in range(1, 15)},
}


def select_features(features=None):
    """Validate and order a subset of the supported CatBoost feature panel."""
    if features is None:
        return FEATURE_ORDER
    if not isinstance(features, (list, tuple)) or not features or not all(isinstance(name, str) for name in features):
        raise ValueError("請至少選擇一個模型特徵。")
    selected = set(features)
    if len(selected) != len(features) or not selected.issubset(FEATURE_ORDER):
        raise ValueError("特徵清單含有不支援或重複的欄位。")
    return tuple(name for name in FEATURE_ORDER if name in selected)


def selected_categories(features):
    return tuple(name for name in features if name in CATEGORICAL)


def feature_plan_name(features):
    return next((name for name, columns in FEATURE_PRESETS.items() if columns == features), "自訂")


def field_label(name):
    return LABELS.get(name, name.removeprefix("LAB_"))


def raw_group(name):
    if name == DX:
        return "診斷資訊"
    if name.startswith("VS_"):
        return "生命徵象"
    if name.startswith("LAB_"):
        return "檢驗結果"
    if name.startswith("IMG_"):
        return "影像與檢查"
    if name.startswith("PROC_"):
        return "處置紀錄"
    if name.startswith("or") or name == "consult":
        return "會診紀錄"
    return "基本與檢傷"


@dataclass(frozen=True)
class FieldValue:
    value: str | float | None
    error: str = ""


def parse_field(name, value):
    raw = text(value)
    if is_missing(raw):
        return FieldValue(None)
    if name in NUMERICAL:
        parsed = parse_numeric(raw)
        errors = {
            "censored_bound": "請輸入確切數值，或留白。",
            "numeric_underflow": "數值絕對值過小，請核對原值。",
            "nonfinite_or_float32_overflow": "數值超出模型支援範圍。",
        }
        return FieldValue(parsed.value, "" if parsed.accepted else errors.get(parsed.status, "請輸入數值。"))
    if raw == MISSING_CATEGORY:
        return FieldValue(None)
    if name in BINARY:
        parsed = parse_numeric(raw)
        if not parsed.accepted or parsed.value not in (0, 1):
            return FieldValue(None, "請輸入 0、1 或留白。")
    if raw == UNKNOWN or raw.startswith("=") or any(ord(char) < 32 for char in raw):
        return FieldValue(None, "請輸入來源代碼。")
    # Keep the source spelling even for binary categories such as 1.0.
    return FieldValue(raw)


class InputError(ValueError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__("\n".join(f"{field_label(name)}（{name}）　{error}" for name, error in errors.items()))


def inspect_input(fields):
    return {name: parse_field(name, fields.get(name)) for name in RAW_ORDER}


def parse_input(fields):
    unknown = fields.keys() - set(RAW_ORDER)
    if unknown:
        raise InputError(dict.fromkeys(sorted(unknown), "此欄位不在原始輸入契約中。"))
    parsed = inspect_input(fields)
    errors = {name: value.error for name, value in parsed.items() if value.error}
    if errors:
        raise InputError(errors)
    return {name: value.value for name, value in parsed.items()}


def check_references(root=None):
    root = root or REFERENCE_DIR
    try:
        stamp = tuple(file_revision(root / name) for name in REFERENCE_HASHES)
    except OSError as exc:
        raise ValueError("無法讀取公開 ICD-10-CM 參照檔。") from exc
    _verify_references(root, stamp, tuple(REFERENCE_HASHES.items()))


@lru_cache(maxsize=4)
def _verify_references(root, stamp, hashes):
    for name, expected in hashes:
        path = root / name
        if not path.is_file():
            raise ValueError(f"缺少公開 ICD-10-CM 參照檔 {name}。請依操作說明放入本機參照資料夾。")
        if record.digest(path) != expected:
            raise ValueError(f"公開 ICD-10-CM 參照檔版本不符（{name}）。")


@lru_cache(maxsize=1)
def _official_codes(root=REFERENCE_DIR):
    return frozenset(official_codes(root / "2014.zip") | official_codes(root / "2023.zip"))


def _base_frame(rows):
    columns = {}
    for name in RAW_ORDER:
        values = [row[name] for row in rows]
        if name in NUMERICAL:
            columns[name] = np.asarray(values, dtype=float)
        else:
            columns[name] = [MISSING_CATEGORY if value is None else value for value in values]
    return pd.DataFrame(columns, columns=RAW_ORDER)


def diagnosis_levels(rows):
    return diagnosis_sources(_base_frame(rows)[DX], _official_codes())


def warm_references(root=None):
    """Load only public ICD lookup data, without running inference."""
    root = root or REFERENCE_DIR
    check_references(root)
    record._prefixes(_official_codes(root))
    record._tables(root, tuple(TABULAR_HASHES.items()))


def prepare_rows(rows, known_levels, *, reference_dir=None, interactions=None):
    """Apply the B + F3 + I1 + K4 transform, with I1 vocabularies frozen at fit time."""
    root = reference_dir or REFERENCE_DIR
    check_references(root)
    raw = _base_frame(rows)
    f3 = record.f3_features(raw)
    hierarchy = diagnosis_sources(raw[DX], _official_codes(root))
    i1 = pd.DataFrame({f"icd_{level}": hierarchy[level].map(
        lambda value: MISSING_CATEGORY if pd.isna(value) else value if value in known_levels[level] else UNKNOWN
    ) for level in LEVELS})
    # The frozen Block lookup expects normalize() to keep Python None for an
    # unavailable diagnosis. Pandas 3 infers a string series with NaN by default.
    with pd.option_context("future.infer_string", False):
        tables = record._tables(root, tuple(TABULAR_HASHES.items()))
        additions = record.augment({"frame": raw}, TABULAR_HASHES, tables=tables, interactions=interactions)
    for name in K_CATEGORICAL:
        additions[name] = additions[name].fillna(MISSING_CATEGORY)
    panel = pd.concat((raw, f3, i1, additions), axis=1)
    if tuple(panel) != FEATURE_ORDER or panel.shape[1] != 182 or len(CATEGORICAL) != 51:
        raise RuntimeError("K4 欄位順序或類別欄位不符。")
    numeric = [name for name in FEATURE_ORDER if name not in CATEGORICAL]
    values = panel[numeric].to_numpy(dtype=float)
    invalid = np.abs(values) > np.finfo(np.float32).max
    if invalid.any():
        name = numeric[invalid.any(axis=0).argmax()]
        raise ValueError(f"衍生欄位 {name} 超出模型數值範圍。")
    return panel


def vital_fields(*signals):
    return tuple(f"VS_{signal}{i}" for signal in signals for i in range(1, 11))


INTERACTION_SOURCES = {
    "k_block_hbp_bin": vital_fields("hbp"), "k_block_breathe_bin": vital_fields("breathe"),
    "k_block_img_cross": ("IMG_CT", "IMG_MRI"), "k_block_img_plain": ("IMG_chestXray", "IMG_Xray"),
    "k_block_consult": ("consult",), "k_block_proc_support": ("PROC_intub", "PROC_chestintub"),
}
RECORD_SOURCES = {
    **{f"k_count_{signal}": vital_fields(signal) for signal in record.VITALS},
    "k_img_count": record.IMAGES, "k_img_cross": ("IMG_CT", "IMG_MRI"),
    "k_img_plain": ("IMG_chestXray", "IMG_Xray"), "k_img_cross_and_plain": record.IMAGES[:4],
    "k_proc_support_count": record.PROCEDURES, "k_proc_airway_or_drain": record.PROCEDURES[1:],
    "k_proc_transfusion_and_support": record.PROCEDURES,
}
F3_SOURCES = {"si": vital_fields("pulse", "hbp"), "msi": vital_fields("pulse", "hbp", "lbp"),
              "map": vital_fields("hbp", "lbp"), "pp": vital_fields("hbp", "lbp")}


def feature_origin(name):
    if name in (*ICD_ORDER, record.BLOCK):
        return "診斷資訊", (DX,)
    if name in INTERACTION_SOURCES:
        return "診斷與紀錄交互作用", (DX, *INTERACTION_SOURCES[name])
    if name in RECORD_SOURCES:
        fields = RECORD_SOURCES[name]
        return raw_group(fields[0]), fields
    if name in F3_ORDER:
        return "生命徵象", F3_SOURCES[name.split("__")[1]]
    if name in RAW_ORDER:
        return raw_group(name), (name,)
    raise KeyError(name)
