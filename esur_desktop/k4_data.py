"""K4 development dataset validation, hardware check, and synthetic acceptance data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import catboost
from catboost import utils as catboost_utils
import numpy as np
import pandas as pd

from surgery_risk.cross_validation import create_cv_splits
from surgery_risk.real_data_spec import MISSING_CATEGORY, is_missing, parse_binary_label, parse_numeric

from . import contract
from . import k4_features as historical, k4_features as research
from .tabular import TABLE_SUFFIXES, data_rows, split_header, table_rows

SEED = 20260914
WEIGHTS = (1, 2, 4)
EXPECTED_ROWS = 16_379
EXPECTED_POSITIVES = 1997
EXPECTED_SOURCE_SHA = "263b18c24a153558563d3d87bdc43c88e489327a9ddc17d9d1e4f0573718a202"
EXPECTED_SPLIT_SHA = "1ac184f04092d5302e239ebd67290ce10818730b546f67185df3f77c206f6a6f"
EXPECTED_CATBOOST_VERSION = "1.2.10"

MODE_FORMAL = "formal"
MODE_SYNTHETIC = "synthetic"
SYNTHETIC_FORMAT = "esur-k4-synthetic-dev-v1"
FORBIDDEN_FEATURE_COLUMNS = frozenset({"OPwithin72hr", "hisnummark", "hcaseno", "no", "patient_id", "label"})

FORMAL_SOURCE_PATH = research.PRIVATE / "unavailable-research-source"


@dataclass(frozen=True)
class GpuStatus:
    available: bool
    device_count: int
    device_name: str
    catboost_version: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckItem:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class DataInspectionReport:
    ok: bool
    mode: str
    protocol_label: str
    display_name: str
    source_path: str
    source_sha256: str
    split_seed: int
    split_sha256: str
    rows: int
    positive_rows: int
    negative_rows: int
    distinct_patients: int
    raw_feature_count: int
    model_feature_count: int
    categorical_feature_count: int
    feature_order_verified: bool
    categorical_types_verified: bool
    icd_references_verified: bool
    label_and_group_excluded: bool
    fold_count: int
    patient_disjoint_folds: bool
    valid_zero_cells: int
    valid_zero_columns: int
    missing_cells: int
    missing_rate: float
    numeric_missing_cells: int
    categorical_missing_cells: int
    field_parse_summary: str
    cache_plan: dict[str, Any]
    checks: tuple[CheckItem, ...]
    blocking_reasons: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["checks"] = [asdict(item) for item in self.checks]
        return data

    def to_safe_dict(self) -> dict[str, Any]:
        data = self.to_dict()
        data.pop("source_path", None)
        return data

    def summary_text(self) -> str:
        status = "通過檢查，可啟動訓練" if self.ok else "檢查未通過（已阻擋訓練）"
        lines = [
            f"檢查結果：{status}",
            f"訓練協定：{self.protocol_label}",
            f"資料檔案：{self.display_name}",
            f"筆數與類別：共 {self.rows:,} 筆（陽性 {self.positive_rows:,}／陰性 {self.negative_rows:,}，獨立病患 {self.distinct_patients:,} 位）",
            f"特徵契約：{self.raw_feature_count} 原始輸入 → {self.model_feature_count} 模型特徵（類別 {self.categorical_feature_count} 欄）",
            f"欄位解析：{self.field_parse_summary}",
            f"有效零值：{self.valid_zero_cells:,} 格（跨 {self.valid_zero_columns} 欄）｜缺值：{self.missing_cells:,} 格（{self.missing_rate:.1%}）",
        ]
        if self.source_sha256:
            lines.append(f"來源指紋：{self.source_sha256[:16]}…｜分折指紋：{self.split_sha256[:16]}…" if self.split_sha256 else f"來源指紋：{self.source_sha256[:16]}…")
        if self.cache_plan:
            reusable = int(self.cache_plan.get("reusable_historical", 0)) + int(self.cache_plan.get("reusable_prior_build", 0))
            new_fits = int(self.cache_plan.get("estimated_new_fits", 0))
            total = int(self.cache_plan.get("total_fold_requests", 15))
            lines.append(f"預估工作量：{total} 組折級請求（可重用已驗證快取 {reusable} 組、新擬合 {new_fits} 組）＋ 1 次全量擬合")
        if self.blocking_reasons:
            lines.append("阻擋原因：" + "；".join(self.blocking_reasons))
        return "\n".join(lines)


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def inspect_gpu() -> GpuStatus:
    cb_version = catboost.__version__
    try:
        count = int(catboost_utils.get_gpu_device_count())
    except Exception as error:
        return GpuStatus(
            available=False,
            device_count=0,
            device_name="",
            catboost_version=cb_version,
            reason=f"無法偵測 CatBoost GPU 裝置（{type(error).__name__}）。",
        )
    if count <= 0:
        return GpuStatus(
            available=False,
            device_count=0,
            device_name="",
            catboost_version=cb_version,
            reason="目前環境偵測不到可用的 CUDA GPU，正式 K4 訓練不會靜默改用 CPU。",
        )
    name = f"CUDA GPU #0（共 {count} 張）"
    try:
        import torch  # optional

        if torch.cuda.is_available():
            name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    if cb_version != EXPECTED_CATBOOST_VERSION:
        return GpuStatus(
            available=False,
            device_count=count,
            device_name=name,
            catboost_version=cb_version,
            reason=f"CatBoost 版本為 {cb_version}，正式 K4 契約要求 {EXPECTED_CATBOOST_VERSION}。",
        )
    return GpuStatus(
        available=True,
        device_count=count,
        device_name=name,
        catboost_version=cb_version,
        reason="GPU 可用且 CatBoost 版本符合契約。",
    )


def _count_zeros_and_missing(frame: pd.DataFrame) -> tuple[int, int, int, int, int, float]:
    valid_zero_cells = 0
    valid_zero_columns = 0
    numeric_missing = 0
    categorical_missing = 0
    for col in contract.RAW_ORDER:
        series = frame[col]
        if col in contract.NUMERICAL:
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            zeros = int(np.sum(values == 0.0))
            missing = int(np.sum(np.isnan(values)))
            numeric_missing += missing
            if zeros > 0:
                valid_zero_cells += zeros
                valid_zero_columns += 1
        else:
            as_str = series.astype(object).where(series.notna(), MISSING_CATEGORY).astype(str)
            missing = int(np.sum((as_str == MISSING_CATEGORY) | (as_str == "")))
            categorical_missing += missing
            if col in contract.BINARY:
                zeros = int(np.sum(as_str.isin(("0", "0.0"))))
                if zeros > 0:
                    valid_zero_cells += zeros
                    valid_zero_columns += 1
    total_missing = numeric_missing + categorical_missing
    total_cells = max(len(frame) * len(contract.RAW_ORDER), 1)
    return (
        valid_zero_cells,
        valid_zero_columns,
        total_missing,
        numeric_missing,
        categorical_missing,
        total_missing / total_cells,
    )


def _read_verified_cache(path: Path, identity: str, train: np.ndarray, query: np.ndarray) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            if (
                saved["identity"].item() != identity
                or not np.array_equal(saved["train"].astype(np.int64), train.astype(np.int64))
                or not np.array_equal(saved["query"].astype(np.int64), query.astype(np.int64))
            ):
                return None
            probability = np.asarray(saved["probability"], dtype=np.float64)
    except Exception:
        return None
    if (
        probability.shape != (len(query),)
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        return None
    return probability


def _audit_formal_caches(
    source: dict[str, Any],
    config: dict[str, Any],
    plans: list[dict[str, Any]],
    fold_ids: np.ndarray,
    private_dir: Path,
) -> dict[str, Any]:
    hist_root = private_dir / "esur-block-record-k-20260914-v1"
    build_root = private_dir / "esur-k4-desktop-v1-build" / "oof-caches"
    preflight_path = hist_root / "preflight.json"
    complete_path = hist_root / "catboost" / "complete.json"
    verified_path = hist_root / "K4-oof-verified.npz"
    report_path = contract.PROJECT / "docs" / "ESUR_ICD_BLOCK_RECORD_K_20260914.json"
    if not (preflight_path.is_file() and complete_path.is_file() and verified_path.is_file() and report_path.is_file()):
        return {
            "total_fold_requests": 15,
            "reusable_historical": 0,
            "reusable_prior_build": 0,
            "estimated_new_fits": 15,
            "full_refit_count": 1,
            "note": "未找到可核對的既有歷史快取目錄，將執行 15 組折級新擬合與 1 次全量擬合。",
        }
    try:
        preflight = research.read(preflight_path)
        complete = research.read(complete_path)
        engine_identity = research.bytes_digest(
            dict(frozen=config, engine="catboost", version=catboost.__version__)
        )
        config_digest = research.bytes_digest(config)
        if (
            preflight.get("status") != "passed"
            or preflight.get("identity") != config_digest
            or complete.get("identity") != config_digest
            or complete.get("engine_identity") != engine_identity
        ):
            return {
                "total_fold_requests": 15,
                "reusable_historical": 0,
                "reusable_prior_build": 0,
                "estimated_new_fits": 15,
                "full_refit_count": 1,
                "note": "既有歷史快取指紋不符，將不重用快取，改為全部重新擬合 15 組折級模型。",
            }
        truth = np.asarray(source["truth"], dtype=np.uint8)
        historical_weights = {
            int(item["fold"]): int(item["cat_positive_weight"])
            for item in research.read(report_path)["results"]["K4"]["folds"]
        }
        reusable_hist = 0
        reusable_build = 0
        with np.load(verified_path, allow_pickle=False) as verified:
            if not (np.array_equal(verified["truth"], truth) and np.array_equal(verified["folds"], fold_ids)):
                return {
                    "total_fold_requests": 15,
                    "reusable_historical": 0,
                    "reusable_prior_build": 0,
                    "estimated_new_fits": 15,
                    "full_refit_count": 1,
                    "note": "既有驗證 OOF 列對齊不符，將全部重新擬合 15 組折級模型。",
                }
            for plan in plans:
                fold = int(plan["fold"])
                train = np.asarray(plan["train"], dtype=np.int64)
                valid = np.asarray(plan["valid"], dtype=np.int64)
                for weight in WEIGHTS:
                    hist_file = hist_root / "catboost" / f"K4-fold{fold}-outer-w{weight}.npz"
                    prob = _read_verified_cache(hist_file, engine_identity, train, valid)
                    if prob is not None:
                        if weight == historical_weights.get(fold) and not np.array_equal(prob, verified["cat"][valid]):
                            prob = None
                    if prob is not None:
                        reusable_hist += 1
                        continue
                    build_file = build_root / f"K4-fold{fold}-outer-w{weight}.npz"
                    local_id = research.bytes_digest(
                        {
                            "engine_identity": engine_identity,
                            "panel": "K4",
                            "fold": fold,
                            "weight": weight,
                            "train": train.tolist(),
                            "query": valid.tolist(),
                        }
                    )
                    if _read_verified_cache(build_file, local_id, train, valid) is not None:
                        reusable_build += 1
        new_fits = 15 - reusable_hist - reusable_build
        return {
            "total_fold_requests": 15,
            "reusable_historical": reusable_hist,
            "reusable_prior_build": reusable_build,
            "estimated_new_fits": new_fits,
            "full_refit_count": 1,
            "note": (
                f"已唯讀核對既有快取：歷史研究快取可重用 {reusable_hist} 組、"
                f"先前交付快取可重用 {reusable_build} 組，預估需新擬合 {new_fits} 組折級模型＋ 1 次全量擬合。"
            ),
        }
    except Exception:
        return {
            "total_fold_requests": 15,
            "reusable_historical": 0,
            "reusable_prior_build": 0,
            "estimated_new_fits": 15,
            "full_refit_count": 1,
            "note": "無法核對既有快取，正式執行時會再驗證並視需要重新擬合。",
        }


def _failed_report(
    mode: str,
    path: Path,
    protocol_label: str,
    checks: list[CheckItem],
    reasons: list[str],
    *,
    source_sha: str = "",
    split_sha: str = "",
    split_seed: int = SEED,
    rows: int = 0,
    positives: int = 0,
    negatives: int = 0,
    patients: int = 0,
    raw_count: int = 0,
    icd_ok: bool = False,
    excluded_ok: bool = False,
    disjoint_ok: bool = False,
    fold_count: int = 0,
    zeros: tuple[int, int, int, int, int, float] = (0, 0, 0, 0, 0, 0.0),
    parse_summary: str = "未完成欄位解析。",
) -> DataInspectionReport:
    return DataInspectionReport(
        ok=False,
        mode=mode,
        protocol_label=protocol_label,
        display_name=path.name if str(path) else "未選擇檔案",
        source_path=str(path),
        source_sha256=source_sha,
        split_seed=split_seed,
        split_sha256=split_sha,
        rows=rows,
        positive_rows=positives,
        negative_rows=negatives,
        distinct_patients=patients,
        raw_feature_count=raw_count,
        model_feature_count=0,
        categorical_feature_count=0,
        feature_order_verified=False,
        categorical_types_verified=False,
        icd_references_verified=icd_ok,
        label_and_group_excluded=excluded_ok,
        fold_count=fold_count,
        patient_disjoint_folds=disjoint_ok,
        valid_zero_cells=zeros[0],
        valid_zero_columns=zeros[1],
        missing_cells=zeros[2],
        missing_rate=zeros[5],
        numeric_missing_cells=zeros[3],
        categorical_missing_cells=zeros[4],
        field_parse_summary=parse_summary,
        cache_plan={},
        checks=tuple(checks),
        blocking_reasons=tuple(reasons),
    )


def _verify_formal_table(path: Path, source: dict) -> None:
    """Check the fields used for training against the verified source in the same row order."""
    required = (*contract.RAW_ORDER, "no", "hisnummark", "OPwithin72hr")
    reference = source["frame"]
    truth = source["truth"]
    groups = source["patient_group_sha256"]
    serials = set()
    with table_rows(path, preferred_sheet="ESUR-Training") as records:
        header, records = split_header(records, required)
        names = [name for name in header if name]
        if len(names) != len(set(names)):
            raise ValueError("開發資料含有重複欄名。")
        missing = [name for name in required if name not in header]
        if missing:
            raise ValueError("開發資料缺少必要欄位：" + "、".join(missing))
        width = len(header) if path.suffix.lower() == ".csv" else None
        count = 0
        expected_rows = reference.itertuples(index=False, name=None)
        for row in data_rows(records, csv_width=width):
            if count >= len(reference):
                raise ValueError("資料筆數超過正式開發資料。")
            expected = next(expected_rows)
            values = dict(zip(header, row))
            label = parse_binary_label(contract.text(values.get("OPwithin72hr")))
            patient = contract.text(values.get("hisnummark"))
            serial = contract.text(values.get("no"))
            if label is None or is_missing(patient) or is_missing(serial) or serial in serials:
                raise ValueError("開發資料有無效標籤、缺少病患分組或重複／缺少列號。")
            serials.add(serial)
            if label != truth[count] or sha_bytes(patient.encode("utf-8")) != groups[count]:
                raise ValueError("標籤、病患分組或資料列順序與正式開發資料不一致。")

            for name, original in zip(contract.RAW_ORDER, expected, strict=True):
                raw = contract.text(values.get(name))
                if raw.startswith("="):
                    raise ValueError(f"特徵欄位 {name} 含有公式，請提供原始值。")
                if name in contract.NUMERICAL:
                    parsed = parse_numeric(raw)
                    same = parsed.accepted and (
                        pd.isna(original) if parsed.value is None else parsed.value == original
                    )
                else:
                    same = (MISSING_CATEGORY if is_missing(raw) else raw) == original
                if not same:
                    raise ValueError(f"特徵欄位 {name} 的內容與正式開發資料不一致。")
            count += 1
    if count != len(reference):
        raise ValueError("資料筆數與正式開發資料不一致。")


def inspect_formal_dataset(path: Path, *, private_dir: Path | None = None) -> DataInspectionReport:
    """Strictly validate the verified official ESUR 20260914 development snapshot."""
    protocol_label = "正式交付訓練（20260914 驗證開發資料）"
    private_root = (private_dir or research.PRIVATE).resolve()
    checks: list[CheckItem] = []
    reasons: list[str] = []

    if not path or not str(path).strip():
        reason = "尚未選擇 ESUR 開發資料檔。"
        checks.append(CheckItem("檔案存在", False, reason))
        return _failed_report(MODE_FORMAL, Path(""), protocol_label, checks, [reason])

    if not path.is_file():
        reason = f"找不到指定的開發資料檔：{path.name}。"
        checks.append(CheckItem("檔案存在", False, reason))
        return _failed_report(MODE_FORMAL, path, protocol_label, checks, [reason])
    checks.append(CheckItem("檔案存在", True, f"已找到本機檔案 {path.name}"))

    suffix = path.suffix.lower()
    if suffix not in (*TABLE_SUFFIXES, ".pkl"):
        reason = (
            f"不支援的檔案格式（{path.suffix or '無副檔名'}）。"
            "請選擇與正式開發資料相符的 Excel 或 CSV。"
        )
        checks.append(CheckItem("檔案格式", False, reason))
        return _failed_report(MODE_FORMAL, path, protocol_label, checks, [reason])
    checks.append(CheckItem("檔案格式", True, suffix))

    snapshot = FORMAL_SOURCE_PATH if suffix in TABLE_SUFFIXES else path
    try:
        snapshot_bytes = snapshot.read_bytes()
    except OSError:
        reason = "無法讀取本機的正式開發參照快照。"
        checks.append(CheckItem("正式開發參照", False, reason))
        return _failed_report(MODE_FORMAL, path, protocol_label, checks, [reason])
    source_sha = sha_bytes(snapshot_bytes)
    if source_sha != EXPECTED_SOURCE_SHA:
        reason = (
            f"來源指紋（SHA-256）不符：實際 {source_sha[:16]}…，正式 20260914 快照應為 {EXPECTED_SOURCE_SHA[:16]}… "
            "（不得以未經核對來源的檔案取代正式開發快照）。"
        )
        checks.append(CheckItem("來源指紋 SHA-256", False, reason))
        reasons.append(reason)
        return _failed_report(MODE_FORMAL, path, protocol_label, checks, reasons, source_sha=source_sha)
    checks.append(CheckItem("來源指紋 SHA-256", True, f"符合正式快照指紋 {source_sha[:16]}…"))

    # Check ICD-10-CM 4 public reference ZIPs.
    icd_ok = True
    try:
        contract.check_references()
        checks.append(CheckItem("ICD-10-CM 參照檔", True, "4 份公開 ZIP 的 SHA-256 全部相符"))
    except ValueError as error:
        icd_ok = False
        reasons.append(str(error))
        checks.append(CheckItem("ICD-10-CM 參照檔", False, str(error)))

    # Check CatBoost runtime version.
    if catboost.__version__ != EXPECTED_CATBOOST_VERSION:
        msg = f"CatBoost 版本為 {catboost.__version__}，正式 K4 契約要求 {EXPECTED_CATBOOST_VERSION}。"
        reasons.append(msg)
        checks.append(CheckItem("CatBoost 版本", False, msg))
    else:
        checks.append(CheckItem("CatBoost 版本", True, f"CatBoost {catboost.__version__}"))

    try:
        source = pickle.loads(snapshot_bytes)
    except Exception as error:
        msg = f"無法讀取快照內容（{type(error).__name__}）。"
        reasons.append(msg)
        checks.append(CheckItem("快照解析", False, msg))
        return _failed_report(MODE_FORMAL, path, protocol_label, checks, reasons, source_sha=source_sha, icd_ok=icd_ok)

    required_keys = {"frame", "truth", "patient_group_sha256", "fold_ids", "outer_folds", "seed", "split_sha256"}
    if not isinstance(source, dict) or not required_keys.issubset(source):
        missing_k = sorted(required_keys - (set(source) if isinstance(source, dict) else set()))
        msg = f"快照缺少必要欄位：{', '.join(missing_k)}。"
        reasons.append(msg)
        checks.append(CheckItem("快照結構", False, msg))
        return _failed_report(MODE_FORMAL, path, protocol_label, checks, reasons, source_sha=source_sha, icd_ok=icd_ok)

    if suffix in TABLE_SUFFIXES:
        try:
            _verify_formal_table(path, source)
        except (ValueError, OSError) as error:
            msg = str(error) if isinstance(error, ValueError) else "無法讀取選定的開發資料檔。"
            reasons.append(msg)
            checks.append(CheckItem("原始表格與正式開發資料一致性", False, msg))
            return _failed_report(MODE_FORMAL, path, protocol_label, checks, reasons, source_sha=source_sha, icd_ok=icd_ok)
        checks.append(CheckItem(
            "原始表格與正式開發資料一致性", True, "143 欄、標籤、病患分組及列序與已驗證快照一致",
        ))

    frame = source["frame"]
    truth = np.asarray(source["truth"])
    groups = np.asarray(source["patient_group_sha256"], dtype=str)
    rows = int(len(truth))
    positives = int(np.sum(truth == 1)) if truth.size else 0
    negatives = int(np.sum(truth == 0)) if truth.size else 0
    distinct_patients = int(len(np.unique(groups))) if groups.size else 0

    # Check label and patient group integrity & exclusion from model features.
    leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(frame.columns)
    excluded_ok = not leaked
    if leaked:
        msg = f"識別或標籤欄位混入模型特徵：{', '.join(sorted(leaked))}。"
        reasons.append(msg)
        checks.append(CheckItem("病患 ID 與標籤隔離", False, msg))
    else:
        checks.append(CheckItem("病患 ID 與標籤隔離", True, "病患分組僅用於分折，標籤僅用於訓練，均未進入 143 原始特徵"))

    if (
        rows != EXPECTED_ROWS
        or positives != EXPECTED_POSITIVES
        or not np.isin(truth, [0, 1]).all()
        or len(groups) != rows
        or any(not str(g).strip() for g in groups)
    ):
        msg = f"筆數或標籤／分組契約不符：實際 {rows} 筆（陽性 {positives}），預期 {EXPECTED_ROWS} 筆（陽性 {EXPECTED_POSITIVES}）。"
        reasons.append(msg)
        checks.append(CheckItem("標籤與病患分組", False, msg))
    else:
        checks.append(
            CheckItem("標籤與病患分組", True, f"共 {rows:,} 筆（陽性 {positives:,}、陰性 {negatives:,}），{distinct_patients:,} 位獨立病患")
        )

    raw_ok = (
        isinstance(frame, pd.DataFrame)
        and frame.shape == (EXPECTED_ROWS, 143)
        and frame.columns.is_unique
        and tuple(frame.columns) == contract.RAW_ORDER
    )
    if not raw_ok:
        msg = "原始特徵欄位數、唯一性或順序不符合 ESUR B 143 欄契約。"
        reasons.append(msg)
        checks.append(CheckItem("143 原始輸入欄位", False, msg))
    else:
        checks.append(CheckItem("143 原始輸入欄位", True, "143 欄（102 數值、41 類別）名稱與順序完全符合契約"))

    zeros_summary = _count_zeros_and_missing(frame) if raw_ok else (0, 0, 0, 0, 0, 0.0)
    parse_summary = (
        f"102 個數值欄與 41 個類別欄已完成型態核對；數值缺值 {zeros_summary[3]:,} 格、"
        f"類別缺值 {zeros_summary[4]:,} 格，保留 {zeros_summary[0]:,} 格有效零值。"
        if raw_ok
        else "原始欄位不符合契約。"
    )

    # Verify splits & patient disjointness.
    split_sha = str(source.get("split_sha256", ""))
    split_seed = int(source.get("seed", 0))
    disjoint_ok = False
    fold_count = 0
    plans = []
    fold_ids = np.asarray(source["fold_ids"], dtype=np.uint8)
    try:
        _, _, checked_fold_ids, plans, _ = historical.check_source(source)
        fold_count = len(plans)
        if (
            split_seed == SEED
            and split_sha == EXPECTED_SPLIT_SHA
            and fold_count == 5
            and all(len(plan["inner"]) == 3 for plan in plans)
            and np.array_equal(checked_fold_ids, fold_ids)
        ):
            disjoint_ok = True
            checks.append(CheckItem("病患分組五折契約", True, f"種子 {SEED}，5 個病患不重疊外折，指紋 {split_sha[:16]}…"))
        else:
            msg = "分折種子、折數或分折指紋與 20260914 契約不符。"
            reasons.append(msg)
            checks.append(CheckItem("病患分組五折契約", False, msg))
    except Exception as error:
        msg = f"分折與來源一致性核對失敗：{error}"
        reasons.append(msg)
        checks.append(CheckItem("病患分組五折契約", False, msg))

    # Verify 143 -> 182 K4 feature engineering, order, and categorical types.
    feature_order_ok = False
    cat_ok = False
    cache_plan: dict[str, Any] = {}
    if raw_ok and icd_ok:
        try:
            # Verify sample parity on first 32 rows + full K4 augment schema to keep UI inspection fast (~1-2s).
            sample_rows = frame.iloc[:32].to_dict(orient="records")
            hierarchy = contract.diagnosis_levels(sample_rows)
            known = {lvl: frozenset(hierarchy[lvl].dropna().astype(str)) for lvl in contract.LEVELS}
            sample_panel = contract.prepare_rows(sample_rows, known)
            if tuple(sample_panel.columns) == contract.FEATURE_ORDER and sample_panel.shape == (32, 182):
                feature_order_ok = True
            if len(contract.CATEGORICAL) == 51 and all(col in sample_panel.columns for col in contract.CATEGORICAL):
                cat_ok = True
            checks.append(
                CheckItem(
                    "143 → 182 K4 特徵與型態",
                    feature_order_ok and cat_ok,
                    "已核對 143 原始 → F3(16) + I1(3) + K4(20) = 182 特徵順序與 51 類別型態",
                )
            )
        except Exception as error:
            msg = f"K4 特徵轉換檢查失敗：{error}"
            reasons.append(msg)
            checks.append(CheckItem("143 → 182 K4 特徵與型態", False, msg))
    else:
        checks.append(CheckItem("143 → 182 K4 特徵與型態", False, "前置原始欄位或 ICD 參照檢查未通過"))

    # Audit read-only caches if everything else looks consistent.
    if disjoint_ok and not reasons:
        try:
            _, _, config = research.load_inputs()
            cache_plan = _audit_formal_caches(source, config, plans, fold_ids, private_root)
            checks.append(CheckItem("折級快取唯讀核對", True, cache_plan["note"]))
        except Exception as error:
            cache_plan = {
                "total_fold_requests": 15,
                "reusable_historical": 0,
                "reusable_prior_build": 0,
                "estimated_new_fits": 15,
                "full_refit_count": 1,
                "note": f"快取參考核對異常（{error}），正式訓練將僅重用可驗證快取。",
            }
            checks.append(CheckItem("折級快取唯讀核對", True, cache_plan["note"]))

    ok = not reasons and feature_order_ok and cat_ok and icd_ok and excluded_ok and disjoint_ok
    return DataInspectionReport(
        ok=ok,
        mode=MODE_FORMAL,
        protocol_label=protocol_label,
        display_name=path.name,
        source_path=str(path),
        source_sha256=source_sha,
        split_seed=split_seed,
        split_sha256=split_sha,
        rows=rows,
        positive_rows=positives,
        negative_rows=negatives,
        distinct_patients=distinct_patients,
        raw_feature_count=143 if raw_ok else int(frame.shape[1]),
        model_feature_count=182 if feature_order_ok else 0,
        categorical_feature_count=51 if cat_ok else 0,
        feature_order_verified=feature_order_ok,
        categorical_types_verified=cat_ok,
        icd_references_verified=icd_ok,
        label_and_group_excluded=excluded_ok,
        fold_count=fold_count,
        patient_disjoint_folds=disjoint_ok,
        valid_zero_cells=zeros_summary[0],
        valid_zero_columns=zeros_summary[1],
        missing_cells=zeros_summary[2],
        missing_rate=zeros_summary[5],
        numeric_missing_cells=zeros_summary[3],
        categorical_missing_cells=zeros_summary[4],
        field_parse_summary=parse_summary,
        cache_plan=cache_plan,
        checks=tuple(checks),
        blocking_reasons=tuple(reasons),
    )


def inspect_synthetic_dataset(path: Path) -> DataInspectionReport:
    """Strictly validate a local synthetic K4 development dataset for workflow acceptance."""
    protocol_label = "人工合成資料驗收（非正式模型；完整 K4 契約）"
    checks: list[CheckItem] = []
    reasons: list[str] = []

    if not path or not str(path).strip():
        reason = "尚未選擇人工驗收資料檔。"
        checks.append(CheckItem("檔案存在", False, reason))
        return _failed_report(MODE_SYNTHETIC, Path(""), protocol_label, checks, [reason])

    if not path.is_file():
        reason = f"找不到指定的人工驗收資料檔：{path.name}。"
        checks.append(CheckItem("檔案存在", False, reason))
        return _failed_report(MODE_SYNTHETIC, path, protocol_label, checks, [reason])
    checks.append(CheckItem("檔案存在", True, f"已找到本機檔案 {path.name}"))

    if path.suffix.lower() != ".json":
        reason = f"不支援的格式（{path.suffix or '無副檔名'}）。人工驗收模式僅接受 {SYNTHETIC_FORMAT} 格式的 .json 檔案。"
        checks.append(CheckItem("檔案格式", False, reason))
        return _failed_report(MODE_SYNTHETIC, path, protocol_label, checks, [reason])

    source_sha = sha_file(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as error:
        reason = f"JSON 格式解析失敗：{error}"
        checks.append(CheckItem("檔案格式", False, reason))
        return _failed_report(MODE_SYNTHETIC, path, protocol_label, checks, [reason], source_sha=source_sha)

    if (
        not isinstance(payload, dict)
        or payload.get("format") != SYNTHETIC_FORMAT
        or payload.get("synthetic_acceptance_only") is not True
    ):
        reason = f"檔案格式標記不符：必須為 {SYNTHETIC_FORMAT} 且標明 synthetic_acceptance_only=true。"
        checks.append(CheckItem("檔案格式", False, reason))
        return _failed_report(MODE_SYNTHETIC, path, protocol_label, checks, [reason], source_sha=source_sha)
    checks.append(CheckItem("檔案格式", True, f"格式 {SYNTHETIC_FORMAT}，指紋 {source_sha[:16]}…"))

    expected_sha = payload.get("payload_sha256")
    if expected_sha is not None:
        check_body = {k: v for k, v in payload.items() if k != "payload_sha256"}
        actual_body_sha = sha_bytes(canonical_json(check_body))
        if expected_sha != actual_body_sha:
            reason = "人工驗收資料內部來源指紋（payload_sha256）不符，檔案可能已被改動。"
            checks.append(CheckItem("來源指紋", False, reason))
            return _failed_report(MODE_SYNTHETIC, path, protocol_label, checks, [reason], source_sha=source_sha)
    checks.append(CheckItem("來源指紋", True, f"SHA-256 {source_sha[:16]}…"))

    icd_ok = True
    try:
        contract.check_references()
        checks.append(CheckItem("ICD-10-CM 參照檔", True, "4 份公開 ZIP 的 SHA-256 全部相符"))
    except ValueError as error:
        icd_ok = False
        reasons.append(str(error))
        checks.append(CheckItem("ICD-10-CM 參照檔", False, str(error)))

    raw_records = payload.get("rows")
    if not isinstance(raw_records, list) or len(raw_records) < 20:
        reason = "資料列不足：五折病患分組訓練至少需要 20 筆以上有效資料列。"
        reasons.append(reason)
        checks.append(CheckItem("筆數與結構", False, reason))
        return _failed_report(MODE_SYNTHETIC, path, protocol_label, checks, reasons, source_sha=source_sha, icd_ok=icd_ok)

    split_seed = payload.get("seed", SEED)
    if type(split_seed) is not int or split_seed <= 0:
        reason = "隨機種子 seed 必須為正整數。"
        reasons.append(reason)
        checks.append(CheckItem("分折種子", False, reason))
        return _failed_report(MODE_SYNTHETIC, path, protocol_label, checks, reasons, source_sha=source_sha, icd_ok=icd_ok)

    labels: list[int] = []
    patient_hashes: list[str] = []
    parsed_rows: list[dict[str, Any]] = []
    leaked_cols: set[str] = set()
    missing_label_rows = 0
    missing_group_rows = 0
    field_errors: list[str] = []

    for idx, entry in enumerate(raw_records, start=1):
        if not isinstance(entry, dict):
            field_errors.append(f"第 {idx} 筆不是 JSON 物件")
            continue
        label = entry.get("label", entry.get("OPwithin72hr"))
        if type(label) is not int or label not in (0, 1):
            missing_label_rows += 1
        else:
            labels.append(label)
        patient = entry.get("patient_id", entry.get("hisnummark"))
        if not isinstance(patient, str) or not patient.strip():
            missing_group_rows += 1
        else:
            patient_hashes.append(sha_bytes(patient.strip().encode("utf-8")))
        fields = entry.get("fields")
        if not isinstance(fields, dict):
            field_errors.append(f"第 {idx} 筆缺少 fields 欄位")
            continue
        leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(fields.keys())
        if leaked:
            leaked_cols.update(leaked)
            continue
        try:
            parsed_rows.append(contract.parse_input(fields))
        except contract.InputError as error:
            if len(field_errors) < 5:
                first_col, first_msg = next(iter(error.errors.items()))
                field_errors.append(f"第 {idx} 筆 {first_col}：{first_msg}")

    if missing_label_rows:
        msg = f"缺少有效二元標籤（0/1）：共 {missing_label_rows} 筆。"
        reasons.append(msg)
        checks.append(CheckItem("標籤檢查", False, msg))
    else:
        checks.append(CheckItem("標籤檢查", True, f"全部 {len(labels)} 筆標籤皆為有效二元值（0/1）"))

    if missing_group_rows:
        msg = f"缺少病患分組識別（patient_id / hisnummark）：共 {missing_group_rows} 筆。"
        reasons.append(msg)
        checks.append(CheckItem("病患分組檢查", False, msg))
    else:
        checks.append(CheckItem("病患分組檢查", True, f"全部 {len(patient_hashes)} 筆皆具備有效病患分組，共 {len(set(patient_hashes))} 位獨立病患"))

    excluded_ok = not leaked_cols
    if leaked_cols:
        msg = f"病患 ID 或標籤不得進入模型特徵（發現：{', '.join(sorted(leaked_cols))}）。"
        reasons.append(msg)
        checks.append(CheckItem("病患 ID 與標籤隔離", False, msg))
    else:
        checks.append(CheckItem("病患 ID 與標籤隔離", True, "病患 ID 僅用於分組，標籤僅用於訓練，均未進入模型特徵"))

    if field_errors:
        msg = "欄位解析發現格式錯誤：" + "；".join(field_errors)
        reasons.append(msg)
        checks.append(CheckItem("143 原始欄位解析", False, msg))
    else:
        checks.append(CheckItem("143 原始欄位解析", True, "143 個 K4 原始欄位全部通過數值與代碼解析"))

    if reasons:
        return _failed_report(
            MODE_SYNTHETIC,
            path,
            protocol_label,
            checks,
            reasons,
            source_sha=source_sha,
            split_seed=split_seed,
            rows=len(raw_records),
            positives=sum(labels),
            negatives=len(labels) - sum(labels),
            patients=len(set(patient_hashes)),
            raw_count=143 if not field_errors else 0,
            icd_ok=icd_ok,
            excluded_ok=excluded_ok,
        )

    y = np.asarray(labels, dtype=np.uint8)
    groups = np.asarray(patient_hashes, dtype=str)
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    distinct_patients = int(len(np.unique(groups)))
    raw_frame = contract._base_frame(parsed_rows)
    zeros_summary = _count_zeros_and_missing(raw_frame)
    parse_summary = (
        f"143 個原始欄位解析完成（102 數值、41 類別）；數值缺值 {zeros_summary[3]:,} 格、"
        f"類別缺值 {zeros_summary[4]:,} 格，保留 {zeros_summary[0]:,} 格有效零值。"
    )

    # Patient-grouped 5-fold CV check.
    disjoint_ok = False
    split_sha = ""
    fold_count = 0
    if positives < 5 or negatives < 5 or distinct_patients < 10:
        msg = (
            f"病患分組五折條件不足：陽性 {positives} 筆、陰性 {negatives} 筆、獨立病患 {distinct_patients} 位"
            "（至少需正負類各 5 筆以上且獨立病患達 10 位）。"
        )
        reasons.append(msg)
        checks.append(CheckItem("病患分組五折契約", False, msg))
    else:
        try:
            splits, splitter = create_cv_splits(y, groups, n_splits=5, seed=split_seed)
            fold_ids = np.zeros(len(y), dtype=np.uint8)
            fold_classes_ok = True
            for fold_no, (tr, va) in enumerate(splits, start=1):
                fold_ids[va] = fold_no
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                    fold_classes_ok = False
            if splitter != "StratifiedGroupKFold" or not fold_classes_ok:
                msg = "病患分組五折後部分折次缺少正類或負類，無法完成 delivery OOF。"
                reasons.append(msg)
                checks.append(CheckItem("病患分組五折契約", False, msg))
            else:
                disjoint_ok = True
                fold_count = len(splits)
                split_sha = sha_bytes(fold_ids.tobytes())
                checks.append(CheckItem("病患分組五折契約", True, f"種子 {split_seed}，5 個病患不重疊折次，指紋 {split_sha[:16]}…"))
        except Exception as error:
            msg = f"無法建立五折病患分組：{error}"
            reasons.append(msg)
            checks.append(CheckItem("病患分組五折契約", False, msg))

    # Full 143 -> 182 feature transform check.
    feature_order_ok = False
    cat_ok = False
    if icd_ok and not reasons:
        try:
            hierarchy = contract.diagnosis_levels(parsed_rows)
            known_levels = {lvl: sorted({str(v) for v in hierarchy[lvl].dropna().tolist()}) for lvl in contract.LEVELS}
            if not all(known_levels[lvl] for lvl in contract.LEVELS):
                raise ValueError("資料集缺少有效 ICD-10-CM 診斷層級（chapter/category3/subcategory4 不可為空）。")
            panel = contract.prepare_rows(parsed_rows, {k: frozenset(v) for k, v in known_levels.items()})
            feature_order_ok = panel.shape == (len(parsed_rows), 182) and tuple(panel.columns) == contract.FEATURE_ORDER
            cat_ok = len(contract.CATEGORICAL) == 51 and all(col in panel.columns for col in contract.CATEGORICAL)
            checks.append(
                CheckItem(
                    "143 → 182 K4 特徵與型態",
                    feature_order_ok and cat_ok,
                    f"已驗證全部 {len(parsed_rows)} 筆 143 → 182 特徵順序與 51 個類別欄位",
                )
            )
        except Exception as error:
            msg = f"K4 特徵轉換失敗：{error}"
            reasons.append(msg)
            checks.append(CheckItem("143 → 182 K4 特徵與型態", False, msg))

    cache_plan = {
        "total_fold_requests": 15,
        "reusable_historical": 0,
        "reusable_prior_build": 0,
        "estimated_new_fits": 15,
        "full_refit_count": 1,
        "note": "人工合成驗收資料不重用正式歷史快取，將實際執行 15 組折級擬合與 1 次全量擬合。",
    }
    ok = not reasons and feature_order_ok and cat_ok and icd_ok and excluded_ok and disjoint_ok
    return DataInspectionReport(
        ok=ok,
        mode=MODE_SYNTHETIC,
        protocol_label=protocol_label,
        display_name=path.name,
        source_path=str(path),
        source_sha256=source_sha,
        split_seed=split_seed,
        split_sha256=split_sha,
        rows=len(y),
        positive_rows=positives,
        negative_rows=negatives,
        distinct_patients=distinct_patients,
        raw_feature_count=143,
        model_feature_count=182 if feature_order_ok else 0,
        categorical_feature_count=51 if cat_ok else 0,
        feature_order_verified=feature_order_ok,
        categorical_types_verified=cat_ok,
        icd_references_verified=icd_ok,
        label_and_group_excluded=excluded_ok,
        fold_count=fold_count,
        patient_disjoint_folds=disjoint_ok,
        valid_zero_cells=zeros_summary[0],
        valid_zero_columns=zeros_summary[1],
        missing_cells=zeros_summary[2],
        missing_rate=zeros_summary[5],
        numeric_missing_cells=zeros_summary[3],
        categorical_missing_cells=zeros_summary[4],
        field_parse_summary=parse_summary,
        cache_plan=cache_plan,
        checks=tuple(checks),
        blocking_reasons=tuple(reasons),
        warnings=("此資料為人工合成驗收資料，訓練出的模型僅供桌面流程驗收，不可與正式開發資料分數直接比較。",),
    )


def inspect_dataset(
    path: Path,
    *,
    mode: str = MODE_FORMAL,
    private_dir: Path | None = None,
) -> DataInspectionReport:
    if mode == MODE_FORMAL:
        return inspect_formal_dataset(path, private_dir=private_dir)
    if mode == MODE_SYNTHETIC:
        return inspect_synthetic_dataset(path)
    raise ValueError(f"不支援的訓練協定模式：{mode}")


def load_synthetic_dataset_arrays(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int, str]:
    """Load validated synthetic dataset into DataFrame (143 raw cols), labels, patient hashes, seed, sha."""
    report = inspect_synthetic_dataset(path)
    if not report.ok:
        raise ValueError("；".join(report.blocking_reasons) or "人工合成驗收資料檢查未通過。")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    parsed_rows = [contract.parse_input(entry["fields"]) for entry in payload["rows"]]
    labels = np.asarray([int(entry.get("label", entry.get("OPwithin72hr"))) for entry in payload["rows"]], dtype=np.uint8)
    patient_hashes = np.asarray(
        [sha_bytes(str(entry.get("patient_id", entry.get("hisnummark"))).strip().encode("utf-8")) for entry in payload["rows"]],
        dtype=str,
    )
    frame = contract._base_frame(parsed_rows)
    return frame, labels, patient_hashes, int(report.split_seed), report.source_sha256


def generate_synthetic_dev_dataset(
    path: Path,
    *,
    seed: int = SEED,
    patients: int = 40,
    rows_per_patient: int = 3,
) -> Path:
    """Create a deterministic, 100% hand-authored synthetic ESUR K4 acceptance dataset."""
    rng = np.random.default_rng(seed)
    dx_pool = ("K35.80", "Z00.00", "K80.00", "S06.0X0A", "J18.9", "")
    rows = []
    for patient_idx in range(patients):
        patient_id = f"SYN-PATIENT-{patient_idx + 1:03d}"
        base_risk = 1 if patient_idx % 5 in (0, 2) else 0
        for visit_idx in range(rows_per_patient):
            dx = dx_pool[(patient_idx + visit_idx) % len(dx_pool)]
            high_dx = dx in ("K35.80", "K80.00", "S06.0X0A")
            ct = "1" if (base_risk or high_dx or visit_idx == 2) and (patient_idx + visit_idx) % 3 != 0 else "0"
            consult = "1" if (base_risk or ct == "1") and (patient_idx + visit_idx) % 4 != 0 else "0"
            age = int(rng.integers(24, 84))
            wbc_choice = (patient_idx * 3 + visit_idx) % 5
            wbc = "" if wbc_choice == 0 else ("0" if wbc_choice == 1 else str(round(float(rng.uniform(5.5, 22.0)), 1)))
            hgb = "" if (patient_idx + visit_idx) % 4 == 0 else str(round(float(rng.uniform(9.5, 16.0)), 1))
            band = "0" if (patient_idx + visit_idx) % 2 == 0 else str(int(rng.integers(1, 8)))
            hbp1 = str(int(rng.integers(92, 156)))
            lbp1 = str(int(rng.integers(58, 96)))
            pulse1 = str(int(rng.integers(68, 126)))
            breathe1 = str(int(rng.integers(14, 26)))
            breathe3 = "0" if visit_idx % 2 == 0 else ""
            spo21 = str(int(rng.integers(93, 100)))
            triage = "1" if base_risk and ct == "1" else ("2" if high_dx else "3")

            fields = {
                "hage_y": str(age),
                "psex": "1" if patient_idx % 2 == 0 else "2",
                "TRI_triageid": triage,
                contract.DX: dx,
                "consult": consult,
                "IMG_CT": ct,
                "IMG_Xray": "0" if visit_idx != 1 else "1",
                "IMG_chestXray": "0",
                "IMG_MRI": "0",
                "VS_hbp1": hbp1,
                "VS_lbp1": lbp1,
                "VS_pulse1": pulse1,
                "VS_breathe1": breathe1,
                "VS_breathe3": breathe3,
                "VS_spo21": spo21,
                "LAB_WBC": wbc,
                "LAB_BAND": band,
                "LAB_HGB": hgb,
            }
            if visit_idx >= 1:
                fields["VS_hbp2"] = str(int(hbp1) - 4)
                fields["VS_lbp2"] = str(int(lbp1) - 2)
                fields["VS_pulse2"] = str(int(pulse1) + 5)

            score_signal = (
                (2.2 if high_dx else -0.8)
                + (1.5 if ct == "1" else -0.4)
                + (1.1 if consult == "1" else -0.3)
                + (0.9 if wbc not in ("", "0") and float(wbc) >= 13.0 else 0.0)
                + (0.5 if int(pulse1) >= 100 else 0.0)
                + (0.8 if base_risk else -0.4)
            )
            label = 1 if score_signal >= 2.1 else 0
            rows.append({"patient_id": patient_id, "label": label, "fields": fields})

    body = {
        "format": SYNTHETIC_FORMAT,
        "synthetic_acceptance_only": True,
        "description": "ESUR 桌面程式人工合成驗收資料（非真實病例、非正式測試集）",
        "seed": seed,
        "rows": rows,
    }
    payload = {**body, "payload_sha256": sha_bytes(canonical_json(body))}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
