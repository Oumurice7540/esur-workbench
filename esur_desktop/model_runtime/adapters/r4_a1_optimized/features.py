"""Independent R4-A1-Optimized feature engineering (143 raw -> 182 K4 + 175 K2 + official ICD-10-CM blocks)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from surgery_risk.real_data_spec import MISSING_CATEGORY

from .... import contract, k4_features
from ...r4_diagnostics import stage
from ...schema import FieldSchema, InputSchema


RAW_ORDER: tuple[str, ...] = tuple(contract.RAW_ORDER)
RAW_NUMERICAL: frozenset[str] = frozenset(contract.NUMERICAL)
RAW_CATEGORICAL: tuple[str, ...] = tuple(contract.RAW_CATEGORICAL)
LAB_FIELDS: tuple[str, ...] = tuple(name for name in RAW_ORDER if name.startswith("LAB_"))

K2_RECORDS: tuple[str, ...] = tuple(k4_features.K_FEATURES["K2"])
K2_ORDER: tuple[str, ...] = (*RAW_ORDER, *contract.F3_ORDER, *contract.ICD_ORDER, *K2_RECORDS)
K2_CATEGORICAL: tuple[str, ...] = (*RAW_CATEGORICAL, *contract.ICD_ORDER)
K2_CATEGORICAL_SET: frozenset[str] = frozenset(K2_CATEGORICAL)
K2_CATEGORICAL_INDICES: tuple[int, ...] = tuple(K2_ORDER.index(col) for col in K2_CATEGORICAL)
K2_NUMERICAL: tuple[str, ...] = tuple(col for col in K2_ORDER if col not in K2_CATEGORICAL_SET)

K4_ORDER: tuple[str, ...] = tuple(contract.FEATURE_ORDER)
K4_CATEGORICAL: tuple[str, ...] = tuple(contract.CATEGORICAL)

RESCUE_BLOCKS: frozenset[str] = frozenset({"S00-S09", "S20-S29", "T07"})

assert len(RAW_ORDER) == 143
assert len(LAB_FIELDS) == 38
assert len(K2_ORDER) == 175
assert len(K2_CATEGORICAL) == 44
assert len(K2_NUMERICAL) == 131
assert len(K4_ORDER) == 182
assert len(K4_CATEGORICAL) == 51


def k2_feature_order_sha256() -> str:
    payload = json.dumps(
        {"k2_order": list(K2_ORDER), "k2_categorical": list(K2_CATEGORICAL)},
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_CATEGORY_OPTIONS: dict[str, tuple[str, ...]] = {
    "psex": ("1", "2"),
    "TRI_triageid": ("1", "2", "3", "4", "5"),
}


def _field_unit(name: str) -> str:
    if name == "hage_y":
        return "歲"
    if name.startswith("VS_hbp") or name.startswith("VS_lbp"):
        return "mmHg"
    if name.startswith("VS_pulse") or name.startswith("VS_breathe"):
        return "次/分"
    if name.startswith("VS_temper"):
        return "°C"
    if name.startswith("VS_spo2"):
        return "%"
    return ""


def build_r4_input_schema() -> InputSchema:
    """Build the standardized 143-field input schema for R4-A1-Optimized."""
    fields: list[FieldSchema] = []
    for name in RAW_ORDER:
        if name in contract.NUMERICAL:
            ftype = "numeric"
            options: tuple[str, ...] = ()
        elif name in contract.BINARY:
            ftype = "binary"
            options = ("0", "1")
        else:
            ftype = "categorical"
            options = _CATEGORY_OPTIONS.get(name, ())
        fields.append(
            FieldSchema(
                name=name,
                display_name=contract.field_label(name),
                type=ftype,  # type: ignore[arg-type]
                unit=_field_unit(name),
                required=True,
                allow_missing=True,
                options=options,
                group=contract.raw_group(name),
            )
        )
    return InputSchema(fields=tuple(fields), schema_version="1.0", uses_legacy_k4_form=True)


R4_INPUT_SCHEMA = build_r4_input_schema()


@dataclass(frozen=True)
class R4PreparedPanels:
    """Aligned K4 (CatBoost), K2 (TabPFN), K2 (Causilo), LAB+ flags, and official ICD blocks."""

    k4_panel: pd.DataFrame
    k2_tabpfn: pd.DataFrame
    k2_causilo: pd.DataFrame
    has_lab: np.ndarray
    icd_blocks: tuple[str | None, ...]


def resolve_icd_reference_dir(bundle_root: Path | None = None) -> Path:
    if bundle_root is not None:
        for rel in ("references/icd10cm", "references/icd-nhi-public-20261127"):
            cand = bundle_root / rel
            if cand.is_dir() and all((cand / f).is_file() for f in contract.REFERENCE_HASHES):
                return cand
    return contract.REFERENCE_DIR


def parse_raw_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse raw 143-field input records strictly via ESUR contract (preserving numeric 0 vs missing None)."""
    return [contract.parse_input(rec) for rec in records]


def compute_has_lab(parsed_rows: list[dict[str, Any]]) -> np.ndarray:
    """Return boolean mask: True iff at least one of the 38 LAB_* fields is non-missing (numeric 0 counts as LAB+)."""
    return np.asarray(
        [any(row[name] is not None for name in LAB_FIELDS) for row in parsed_rows],
        dtype=bool,
    )


@dataclass(frozen=True)
class RoutedPanels:
    k4_panel: pd.DataFrame
    has_lab: np.ndarray
    icd_blocks: tuple[str | None, ...]

    def k2(self, indices, *, engine):
        frame = self.k4_panel.iloc[indices].loc[:, list(K2_ORDER)]
        if engine == "synthetic":
            return frame
        for name in K2_CATEGORICAL:
            series = frame[name].astype(object)
            series = series.where(series != MISSING_CATEGORY, np.nan)
            frame[name] = series.astype("string") if engine == "causilo" else series
        return frame


def prepare_r4_panels(
    parsed_rows: list[dict[str, Any]],
    known_levels: dict[str, frozenset[str] | set[str] | list[str]],
    *,
    reference_dir: Path | None = None,
    routed: bool = False,
) -> R4PreparedPanels | RoutedPanels:
    """Transform parsed raw rows into exact R4-A1-Optimized K4 (182), K2-TabPFN (175), K2-Causilo (175), LAB+, and official ICD blocks."""
    if not parsed_rows:
        raise ValueError("沒有可轉換的預測資料列。")

    has_lab = compute_has_lab(parsed_rows)
    known = {k: frozenset(known_levels[k]) for k in contract.LEVELS}
    k4_panel = contract.prepare_rows(parsed_rows, known, reference_dir=reference_dir,
                                     interactions=has_lab if routed else None)
    icd_blocks = tuple(None if v == MISSING_CATEGORY else str(v) for v in k4_panel[k4_features.BLOCK])
    if routed:
        # Native CatBoost categoricals already use __MISSING__. Real engines
        # convert only their selected rows, after the L2 decision.
        return RoutedPanels(k4_panel, has_lab, icd_blocks)

    # K2 Panel for TabPFN-3.5-Fast K2: exact 175 columns, missing categoricals -> np.nan
    k2_tabpfn = k4_panel.loc[:, list(K2_ORDER)].copy()
    for col in K2_CATEGORICAL:
        series = k2_tabpfn[col].astype(object)
        k2_tabpfn[col] = series.where(series != MISSING_CATEGORY, np.nan)

    # K2 Panel for Causilo 1.5.1 K2: same 175 columns, all 44 categoricals cast to pandas "string" dtype
    k2_causilo = k2_tabpfn.copy()
    for col in K2_CATEGORICAL:
        k2_causilo[col] = k2_causilo[col].astype("string")

    return R4PreparedPanels(
        k4_panel=k4_panel,
        k2_tabpfn=k2_tabpfn,
        k2_causilo=k2_causilo,
        has_lab=has_lab,
        icd_blocks=icd_blocks,
    )


def save_safe_k2_context(
    context_dir: Path,
    k2_frame: pd.DataFrame,
    truth: np.ndarray,
    *,
    is_synthetic: bool,
    source_description: str = "",
    source_sha256: str = "",
    split_sha256: str = "",
) -> dict[str, Any]:
    """Serialize a K2 training context safely without pickle (NPZ allow_pickle=False + JSON manifest)."""
    if tuple(k2_frame.columns) != K2_ORDER:
        raise ValueError("K2 上下文欄位順序與 R4 契約（175 欄）不符。")
    y = np.asarray(truth, dtype=np.uint8)
    if y.ndim != 1 or len(y) != len(k2_frame) or not np.isin(y, (0, 1)).all():
        raise ValueError("K2 上下文標籤必須為長度相符的二元 0/1 向量。")

    num_matrix = np.column_stack([k2_frame[col].to_numpy(dtype=np.float64) for col in K2_NUMERICAL])
    cat_missing = np.zeros((len(k2_frame), len(K2_CATEGORICAL)), dtype=bool)
    cat_cols_str: list[list[str]] = []
    for idx, col in enumerate(K2_CATEGORICAL):
        vals = k2_frame[col].tolist()
        cleaned: list[str] = []
        for row_i, val in enumerate(vals):
            if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val) or str(val) == MISSING_CATEGORY:
                cat_missing[row_i, idx] = True
                cleaned.append("")
            else:
                cleaned.append(str(val))
        cat_cols_str.append(cleaned)
    cat_matrix = np.asarray(cat_cols_str, dtype=str).T  # shape (N, 44) unicode array (non-object!)

    context_dir = Path(context_dir)
    context_dir.mkdir(parents=True, exist_ok=True)
    npz_path = context_dir / "context_k2.npz"
    tmp_npz = context_dir / "context_k2.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        numeric_values=num_matrix,
        cat_values=cat_matrix,
        cat_missing=cat_missing,
        truth=y,
    )
    tmp_npz.replace(npz_path)

    npz_sha = k4_features.digest(npz_path)
    manifest = {
        "format": "r4_k2_context_npz_v1",
        "rows": int(len(k2_frame)),
        "positive_rows": int(y.sum()),
        "columns": len(K2_ORDER),
        "numeric_columns": len(K2_NUMERICAL),
        "categorical_columns": len(K2_CATEGORICAL),
        "feature_order_sha256": k2_feature_order_sha256(),
        "is_synthetic": bool(is_synthetic),
        "source_description": source_description,
        "source_sha256": source_sha256,
        "split_sha256": split_sha256,
        "sha256": {
            "context_k2.npz": npz_sha,
        },
    }
    manifest_path = context_dir / "context_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_safe_k2_context(
    context_dir: Path, *, expected_hash: str | None = None, expected_rows: int | None = None,
    expected_positives: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Load verified safe K2 context (zero pickle) and return (k2_tabpfn, k2_causilo, truth, manifest)."""
    context_dir = Path(context_dir)
    manifest_path = context_dir / "context_manifest.json"
    npz_path = context_dir / "context_k2.npz"
    if not manifest_path.is_file() or not npz_path.is_file():
        raise ValueError("推論上下文資料夾缺少 context_manifest.json 或 context_k2.npz。")
    if any(path.is_symlink() for path in (context_dir, manifest_path, npz_path)):
        raise ValueError("推論上下文不可使用符號連結。")
    with stage("context_manifest"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("format") != "r4_k2_context_npz_v1":
        raise ValueError("推論上下文格式不符（僅支援 r4_k2_context_npz_v1 非 pickle 安全格式）。")
    if manifest.get("feature_order_sha256") != k2_feature_order_sha256():
        raise ValueError("推論上下文 K2 特徵順序指紋與 R4 契約不符。")
    expected_sha = (manifest.get("sha256") or {}).get("context_k2.npz")
    with stage("context_sha256"):
        if (not isinstance(expected_sha, str)
                or (expected_hash and expected_sha.lower() != expected_hash.lower())
                or k4_features.digest(npz_path).lower() != expected_sha.lower()):
            raise ValueError("推論上下文 context_k2.npz 的 SHA-256 驗證失敗。")

    with stage("context_npz_decode"):
        with np.load(npz_path, allow_pickle=False) as archive:
            num_values = archive["numeric_values"]
            cat_values = archive["cat_values"]
            cat_missing = archive["cat_missing"]
            truth = archive["truth"]

    n_rows = manifest["rows"]
    if (
        type(n_rows) is not int or n_rows <= 0
        or (expected_rows is not None and n_rows != expected_rows)
        or num_values.dtype != np.dtype("float64")
        or cat_values.dtype.kind != "U"
        or cat_missing.dtype != np.dtype("bool")
        or truth.dtype != np.dtype("uint8")
        or num_values.shape != (n_rows, len(K2_NUMERICAL))
        or cat_values.shape != (n_rows, len(K2_CATEGORICAL))
        or cat_missing.shape != (n_rows, len(K2_CATEGORICAL))
        or truth.shape != (n_rows,)
        or not np.isin(truth, (0, 1)).all()
    ):
        raise ValueError("推論上下文矩陣維度或二元標籤內容與清單不符。")
    positives = int(truth.sum())
    if (type(manifest.get("positive_rows")) is not int or manifest["positive_rows"] != positives
            or (expected_positives is not None and positives != expected_positives)):
        raise ValueError("推論上下文的實際標籤計數不符。")
    if np.isinf(num_values).any():
        raise ValueError("推論上下文數值特徵包含非有限數值。")

    with stage("context_category_decode"):
        cols: dict[str, Any] = {}
        for idx, col in enumerate(K2_NUMERICAL):
            cols[col] = num_values[:, idx]
        for idx, col in enumerate(K2_CATEGORICAL):
            arr = cat_values[:, idx].astype(object)
            arr[cat_missing[:, idx]] = np.nan
            cols[col] = arr
    with stage("context_dataframe"):
        k2_tabpfn = pd.DataFrame(cols, columns=list(K2_ORDER))
        k2_causilo = k2_tabpfn.copy()
        for col in K2_CATEGORICAL:
            k2_causilo[col] = k2_causilo[col].astype("string")
    return k2_tabpfn, k2_causilo, truth, manifest
