"""Frozen ESUR feature transforms required by imported K4 models."""

from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

from surgery_risk.real_data_spec import VITALS_PROFILE


_LOCAL_APP = os.environ.get("LOCALAPPDATA")
PRIVATE = (Path(_LOCAL_APP) if _LOCAL_APP else Path.home()) / "ESURWorkbench"
REFERENCE_DIR = PRIVATE / "reference" / "icd10cm"
VITAL = re.compile(r"VS_(hbp|lbp|pulse|temper|breathe|spo2)(10|[1-9])$")


def text(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def new_name(old_name):
    if old_name in {"age", "psex", "hemgtype", "hintype"}:
        return {"age": "hage_y", "psex": "psex",
                "hemgtype": "ER_hemgtype", "hintype": "ER_hintype"}[old_name]
    vital_name = "VS_" + old_name
    if VITAL.fullmatch(vital_name):
        return vital_name
    if old_name.startswith("RT"):
        return "LAB_" + old_name[2:]
    return "TRI_" + old_name


OMIT = {"LAB_ANTI", "LAB_MCB", "LAB_MPV", "LAB_PDW"}


EXTRA = (
    "ER_hsect", "ER_hicd10_0",
    "PROC_transfusion", "PROC_intub", "PROC_endo", "PROC_chestintub",
    "IMG_chestXray", "IMG_Xray", "IMG_CT", "IMG_MRI", "IMG_ECG", "IMG_SONO",
    "orcatgy", "orfreqn", "orclsect", "orselect", "consult",
)


STATS = tuple(
    f"VS_{signal}_{stat}"
    for stat in ("mean", "sd", "var")
    for signal in ("hbp", "lbp", "pulse", "temper", "breathe", "spo2")
)


TEAM = tuple(
    f"TRI_teamon{group}{i}" for group in ("_N", "_T", "") for i in range(1, 6)
) + ("TRI_teamflag",)


def feature_spec(arm):
    names = tuple(
        new_name(old) for old in VITALS_PROFILE.feature_order if new_name(old) not in OMIT
    )
    numeric = {new_name(old) for old in VITALS_PROFILE.numerical_features} - OMIT
    if arm in ("B", "D", "E"):
        names += EXTRA
    if arm in ("D", "E"):
        names += STATS
        numeric.update(STATS)
    if arm == "E":
        names += TEAM
    if len(names) != {"A": 126, "B": 143, "D": 161, "E": 177}[arm] or len(names) != len(set(names)):
        raise ValueError("FEATURE_COUNT_MISMATCH")
    return names, numeric


VITALS = ("hbp", "lbp", "pulse", "temper", "breathe", "spo2")


def vital_values(frame):
    return {
        vital: frame[[f"VS_{vital}{i}" for i in range(1, 11)]].to_numpy(dtype=float)
        for vital in VITALS
    }


def summarize_series(values, names):
    result = np.full((len(values), len(names)), np.nan)
    for row, series in enumerate(values):
        positions = np.flatnonzero(np.isfinite(series))
        if not positions.size:
            continue
        observed = series[positions]
        metrics = {"first": observed[0], "last": observed[-1], "max": observed.max(),
                   "min": observed.min(), "mean": observed.mean(), "sd": observed.std(),
                   "range": np.ptp(observed)}
        if len(positions) > 1:
            centered = positions - positions.mean()
            steps = np.abs(np.diff(observed))
            metrics.update(delta=observed[-1] - observed[0],
                           slot_slope=np.dot(centered, observed) / np.dot(centered, centered),
                           max_abs_step=steps.max(), mean_abs_step=steps.mean())
        result[row] = [metrics.get(name, np.nan) for name in names]
    return dict(zip(names, result.T, strict=True))


def clinical_series(vitals):
    systolic, diastolic, pulse = (vitals[name] for name in ("hbp", "lbp", "pulse"))
    # Equal ordinal slots are paired provisionally. The sheet has no clock timestamps.
    pressure_ok = (systolic > 0) & (diastolic > 0) & (systolic >= diastolic)
    map_value = np.where(pressure_ok, (systolic + 2 * diastolic) / 3, np.nan)
    pulse_ok = pulse > 0
    si = np.divide(pulse, systolic, out=np.full_like(pulse, np.nan),
                   where=pulse_ok & (systolic > 0))
    msi = np.divide(pulse, map_value, out=np.full_like(pulse, np.nan),
                    where=pulse_ok & pressure_ok)
    return {"si": si, "msi": msi, "map": map_value,
            "pp": np.where(pressure_ok, systolic - diastolic, np.nan)}


DX = "ER_hicd10_0"


LEVELS = ("chapter", "category3", "subcategory4")


UNKNOWN = "__ICD_UNSEEN__"


CODE = re.compile(r"[A-Z][0-9][A-Z0-9](?:\.?[A-Z0-9]{1,4})?")


def normalize(value):
    token = str(value).strip().upper()
    return token.replace(".", "") if CODE.fullmatch(token) else None


def chapter(code):
    letter = code[0]
    if letter == "D":
        return "neoplasm" if code[1] < "5" else "blood"
    if letter == "H":
        return "eye" if code[1] < "6" else "ear"
    return {"A": "infectious", "B": "infectious", "C": "neoplasm",
            "S": "injury", "T": "injury", "V": "external", "W": "external",
            "X": "external", "Y": "external"}.get(letter, letter)


@lru_cache(maxsize=2)
def _prefixes(official):
    prefix3 = {code[:3] for code in official}
    prefix4 = {code[:4] for code in official if len(code) >= 4}
    return prefix3, prefix4


def diagnosis_sources(raw, official):
    tokens = raw.map(normalize)
    prefix3, prefix4 = _prefixes(frozenset(official))
    category = tokens.str[:3]
    subcategory = tokens.str[:4]
    # Arrow isin re-materializes the entire ICD vocabulary on each call.
    category = category.where(category.map(prefix3.__contains__))
    subcategory = subcategory.where(subcategory.map(prefix4.__contains__))
    return pd.DataFrame({
        "full": tokens,
        "chapter": category.map(lambda v: chapter(v) if isinstance(v, str) else None),
        "category3": category,
        "subcategory4": subcategory,
    }, index=raw.index)


def official_codes(path):
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist()
                   if "order" in name.lower() and name.endswith(".txt") and "addenda" not in name.lower()]
        if len(members) != 1:
            raise ValueError("OFFICIAL_ORDER_FILE_MISMATCH")
        codes = set()
        for line in archive.read(members[0]).decode("latin-1").splitlines():
            if line[:5].isdigit() and (code := normalize(line[6:13].strip())):
                codes.add(code)
    if len(codes) < 60000:
        raise ValueError("OFFICIAL_CODE_COUNT_INVALID")
    return codes


def official_table(path: Path, year: int):
    """Read the official section IDs and diagnosis nodes, without expanding ranges."""
    with ZipFile(path) as archive:
        member, = [n for n in archive.namelist() if "tabular" in n.lower() and n.lower().endswith(".xml")]
        with archive.open(member) as stream:
            root = ET.parse(stream).getroot()
    if root.findtext("version") != str(year) or root.tag != "ICD10CM.tabular":
        raise ValueError("UNEXPECTED_ICD_TABULAR_RELEASE")
    table = {}

    def collect(node, chapter, block, category=None, subcategory=None):
        code = normalize(node.findtext("name"))
        if code is None or code in table:
            raise ValueError("INVALID_OFFICIAL_ICD_NODE")
        category = code if len(code) == 3 else category
        subcategory = code if len(code) == 4 else subcategory
        table[code] = (chapter, block, category, subcategory)
        for child in node.findall("diag"):
            collect(child, chapter, block, category, subcategory)

    for chapter in root.findall("chapter"):
        chapter_id = chapter.findtext("name")
        for section in chapter.findall("section"):
            block = section.attrib["id"]
            for diagnosis in section.findall("diag"):
                collect(diagnosis, chapter_id, block)
    if len(table) < 40000:
        raise ValueError("INCOMPLETE_ICD_TABULAR_RELEASE")
    return table


def official_hierarchy(raw, table):
    rows = []
    for value in raw.map(normalize):
        node = table.get(value)
        if node is None and value:
            # Only actual nodes listed in official Tabular XML are eligible parents.
            node = next((table[value[:n]] for n in range(len(value) - 1, 2, -1)
                         if value[:n] in table), None)
        rows.append((*(node or (None, None, None, None)), value if value in table else None))
    return pd.DataFrame(rows, index=raw.index, columns=("chapter", "block", "category3", "subcategory4", "full"))


IMAGES = ("IMG_chestXray", "IMG_Xray", "IMG_CT", "IMG_MRI", "IMG_ECG", "IMG_SONO")


PROCEDURES = ("PROC_transfusion", "PROC_intub", "PROC_chestintub")


VITAL_COUNTS = tuple(f"k_count_{name}" for name in VITALS)


RECORDS = (*VITAL_COUNTS, "k_img_count", "k_proc_support_count", "k_img_cross",
           "k_img_plain", "k_img_cross_and_plain", "k_proc_airway_or_drain", "k_proc_transfusion_and_support")


BLOCK = "k_icd_block"


INTERACTIONS = (
    ("k_block_hbp_bin", "k_count_hbp"), ("k_block_breathe_bin", "k_count_breathe"),
    ("k_block_img_cross", "k_img_cross"), ("k_block_img_plain", "k_img_plain"),
    ("k_block_consult", "consult"), ("k_block_proc_support", "k_proc_airway_or_drain"),
)


K_FEATURES = {
    "K0": (), "K1": (BLOCK,), "K2": RECORDS, "K3": (BLOCK, *RECORDS),
    "K4": (BLOCK, *RECORDS, *(name for name, _ in INTERACTIONS)),
}


BIN_EDGES = (-1, 0, 1, 3, 6, 10)


BIN_LABELS = ("0", "1", "2-3", "4-6", "7-10")


def require(condition, code):
    if not condition:
        raise ValueError(code)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tri_or(x):
    return np.where((x == 1).any(axis=1), 1., np.where((x == 0).all(axis=1), 0., np.nan))


def tri_and(x):
    return np.where((x == 0).any(axis=1), 0., np.where((x == 1).all(axis=1), 1., np.nan))


def flags(frame, names):
    raw = frame[list(names)].replace({"__MISSING__": None, "": None})
    out = raw.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    require(not np.any(np.isfinite(out) & ~np.isin(out, (0, 1))), "UNEXPECTED_NONBINARY_RECORD_FLAG")
    require(np.array_equal(raw.isna().to_numpy(), np.isnan(out)), "RECORD_FLAG_PARSE_MISMATCH")
    return out


@lru_cache(maxsize=2)
def _tables(root, hashes):
    archives = dict(hashes)
    tables = {}
    for year in (2014, 2023):
        archive = root / f"tabular-{year}.zip"
        require(digest(archive) == archives[str(year)], "OFFICIAL_ICD_ARCHIVE_MISMATCH")
        tables.update(official_table(archive, year))
    return tables


def augment(source, archives, *, tables=None, interactions=None):
    frame = source["frame"]
    if tables is None:
        tables = _tables(REFERENCE_DIR, tuple(archives.items()))
    mapping = official_hierarchy(frame["ER_hicd10_0"], tables)
    feature = pd.DataFrame({BLOCK: mapping["block"]}, index=frame.index)
    for signal in VITALS:
        values = frame[[f"VS_{signal}{i}" for i in range(1, 11)]].to_numpy(dtype=float)
        require(not np.isinf(values).any(), "NONFINITE_VITAL")
        feature[f"k_count_{signal}"] = np.isfinite(values).sum(axis=1).astype(float)
    image = flags(frame, IMAGES)
    proc = flags(frame, PROCEDURES)
    feature["k_img_count"] = image.sum(axis=1)
    feature["k_proc_support_count"] = proc.sum(axis=1)
    feature["k_img_cross"] = tri_or(image[:, 2:4])
    feature["k_img_plain"] = tri_or(image[:, :2])
    feature["k_img_cross_and_plain"] = tri_and(feature[["k_img_cross", "k_img_plain"]].to_numpy())
    feature["k_proc_airway_or_drain"] = tri_or(proc[:, 1:])
    feature["k_proc_transfusion_and_support"] = tri_and(
        np.column_stack([proc[:, 0], feature["k_proc_airway_or_drain"]]))
    base = feature
    if interactions is not None:
        feature = feature.loc[interactions].copy()
        frame = frame.loc[interactions]
    for name, col in INTERACTIONS:
        if feature.empty:
            feature[name] = pd.Series(dtype="string")
            continue
        if col.startswith("k_count_"):
            v = pd.cut(feature[col], bins=BIN_EDGES, labels=BIN_LABELS).astype("string")
        else:
            raw = flags(frame, ("consult",))[:, 0] if col == "consult" else feature[col]
            v = pd.Series(raw, index=frame.index).astype("Int64").astype("string")
        feature[name] = feature[BLOCK].astype("string").str.cat(v, sep="|")
    require(feature.index.equals(frame.index) and feature.columns.is_unique, "DERIVED_FEATURE_SCHEMA")
    if interactions is not None:
        return pd.concat([base, feature[[name for name, _ in INTERACTIONS]]],axis=1)
    return feature


def control_parameters(weight, seed):
    return {
        "loss_function": "Logloss",
        "boosting_type": "Plain",
        "border_count": 128,
        "max_ctr_complexity": 1,
        "one_hot_max_size": 2,
        "task_type": "GPU",
        "devices": "0",
        "gpu_ram_part": 0.75,
        "thread_count": 2,
        "allow_writing_files": False,
        "random_seed": int(seed),
        "iterations": 180,
        "depth": 6,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3.0,
        "class_weights": [1, weight],
    }


def f3_features(frame):
    return pd.DataFrame({
        f"f3__{metric}__{stat}": values
        for metric, series in clinical_series(vital_values(frame)).items()
        for stat, values in summarize_series(series, ("first", "max", "last", "delta")).items()
    }, index=frame.index)


def load_inputs():
    raise ValueError("空白工作台請匯入已備妥特徵的 CSV 或 Excel。固定研究資料由舊版工作台管理。")
