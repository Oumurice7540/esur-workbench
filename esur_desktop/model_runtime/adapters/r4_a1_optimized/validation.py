"""Static bundle validation and safe non-pickle context verification for R4-A1-Optimized."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from .... import contract, inference as k4_inference, k4_features
from ...runtime_registry import RuntimeRegistry
from ...schema import (
    INTERFACE_VERSION,
    ContextCheckResult,
    ContextStatus,
    ModelStatus,
    ValidationReport,
)
from ...validation import (
    read_json_object,
    resolve_manifest_section,
    safe_relative_path,
    sha256_file,
    validate_unified_manifest,
)
from .features import (
    K2_CATEGORICAL,
    K2_CATEGORICAL_INDICES,
    K2_ORDER,
    K4_CATEGORICAL,
    K4_ORDER,
    RAW_ORDER,
    RESCUE_BLOCKS,
    k2_feature_order_sha256,
    resolve_icd_reference_dir,
)
from .routing import R4Thresholds


VALID_R4_BACKENDS = frozenset({"real_r4", "synthetic_r4"})


@dataclass(frozen=True)
class ValidatedR4Bundle:
    """Statically validated R4-A1-Optimized package contract (zero model weights loaded)."""

    bundle_root: Path
    manifest: dict[str, Any]
    backend_mode: str
    thresholds: R4Thresholds
    routing_spec: dict[str, Any]
    feature_schema: dict[str, Any]
    preprocessing_spec: dict[str, Any]
    known_icd_levels: dict[str, frozenset[str]]
    catboost_k4_dir: Path
    tabpfn_checkpoint: Path | None
    causilo_dir: Path | None
    synthetic_surrogates: dict[str, Path]
    reference_dir: Path
    provenance: dict[str, Any]
    metrics: dict[str, Any] | None
    expected_context_sha256: str | None
    expected_context_rows: int | None
    expected_context_positives: int | None
    model_seed: int
    tabpfn_settings: dict[str, Any]
    causilo_settings: dict[str, Any]


def _resolve_optional_section(bundle_root: Path, manifest: dict[str, Any], key: str) -> dict[str, Any] | None:
    if key not in manifest or manifest[key] is None:
        return None
    return resolve_manifest_section(bundle_root, manifest[key])


def validate_r4_bundle_static(bundle_root: Path) -> tuple[ValidationReport, ValidatedR4Bundle | None]:
    """Validate an R4-A1-Optimized unified_v1 bundle statically without loading weights or tensors."""
    base_report, manifest = validate_unified_manifest(bundle_root)
    if not base_report.valid or manifest is None:
        return base_report, None

    iface = base_report.interface_version
    if manifest.get("engine") != "r4_a1_optimized":
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            interface_version=iface,
            errors=("R4-A1-Optimized 套件的 engine 必須為 r4_a1_optimized。",),
        ), None

    errors: list[str] = []
    missing: list[str] = []

    try:
        routing_spec = _resolve_optional_section(bundle_root, manifest, "routing")
        feature_schema = _resolve_optional_section(bundle_root, manifest, "feature_schema")
        preprocessing_spec = _resolve_optional_section(bundle_root, manifest, "preprocessing")
        thresholds_raw = _resolve_optional_section(bundle_root, manifest, "thresholds")
        provenance = _resolve_optional_section(bundle_root, manifest, "provenance") or {}
        metrics = _resolve_optional_section(bundle_root, manifest, "metrics")
    except ValueError as exc:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            interface_version=iface,
            errors=(str(exc),),
        ), None

    if not isinstance(thresholds_raw, dict):
        errors.append("R4 套件缺少有效的 thresholds 設定。")
    if not isinstance(routing_spec, dict):
        errors.append("R4 套件缺少有效的 routing 設定。")
    if not isinstance(feature_schema, dict):
        errors.append("R4 套件缺少有效的 feature_schema 設定。")
    if not isinstance(preprocessing_spec, dict):
        errors.append("R4 套件缺少有效的 preprocessing 設定。")

    if errors:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            interface_version=iface,
            errors=tuple(errors),
            verified_hashes=base_report.verified_hashes,
        ), None

    assert thresholds_raw is not None and routing_spec is not None and feature_schema is not None and preprocessing_spec is not None

    # Validate feature_schema strictly against frozen R4 143/175/182 contracts
    if feature_schema.get("raw_feature_order") != list(RAW_ORDER):
        errors.append("R4 feature_schema.raw_feature_order 與 143 欄原始輸入契約不符。")
    if feature_schema.get("k2_feature_order") != list(K2_ORDER):
        errors.append("R4 feature_schema.k2_feature_order 與 175 欄 K2 面板契約不符。")
    if feature_schema.get("k2_categorical_features") != list(K2_CATEGORICAL):
        errors.append("R4 feature_schema.k2_categorical_features 與 44 欄 K2 類別契約不符。")
    if feature_schema.get("k2_categorical_indices") != list(K2_CATEGORICAL_INDICES):
        errors.append("R4 feature_schema.k2_categorical_indices 與 K2 類別索引不符。")
    if feature_schema.get("k4_feature_order") != list(K4_ORDER):
        errors.append("R4 feature_schema.k4_feature_order 與 182 欄 K4 面板契約不符。")
    if feature_schema.get("k4_categorical_features") != list(K4_CATEGORICAL):
        errors.append("R4 feature_schema.k4_categorical_features 與 51 欄 K4 類別契約不符。")

    # Validate routing specification
    rescue_blocks_raw = routing_spec.get("rescue_blocks")
    if not isinstance(rescue_blocks_raw, list) or frozenset(rescue_blocks_raw) != RESCUE_BLOCKS:
        errors.append("R4 routing.rescue_blocks 必須嚴格為 S00-S09、S20-S29、T07。")
    l2_weights = routing_spec.get("l2_weights")
    if not isinstance(l2_weights, dict):
        errors.append("R4 routing.l2_weights 必須為 JSON 物件。")
        w_cb, w_tp = 0.5, 0.5
    else:
        w_cb = l2_weights.get("catboost_k4", 0.5)
        w_tp = l2_weights.get("tabpfn_fast_k2", 0.5)
        if type(w_cb) not in (int, float) or type(w_tp) not in (int, float):
            errors.append("R4 routing.l2_weights 權重必須為有限數值。")
            w_cb, w_tp = 0.5, 0.5
        elif not math.isclose(float(w_cb), 0.5, abs_tol=1e-12) or not math.isclose(float(w_tp), 0.5, abs_tol=1e-12):
            errors.append("R4-A1-Optimized 的 L2 融合權重必須維持固定 0.5 / 0.5。")

    # Validate thresholds
    t_l2 = thresholds_raw.get("l2")
    t_lm = thresholds_raw.get("lab_minus_causilo")
    t_res = thresholds_raw.get("rescue_causilo")
    thresholds: R4Thresholds | None = None
    try:
        if t_l2 is None or t_lm is None:
            raise ValueError("R4 thresholds 必須包含 l2 與 lab_minus_causilo。")
        thresholds = R4Thresholds(
            l2=float(t_l2),
            lab_minus_causilo=float(t_lm),
            rescue_causilo=None if t_res is None else float(t_res),
            l2_weight_catboost=float(w_cb),
            l2_weight_tabpfn=float(w_tp),
            rescue_blocks=RESCUE_BLOCKS,
        )
        thresholds.validate()
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))

    # Validate known_icd_levels
    raw_levels = preprocessing_spec.get("known_icd_levels")
    known_levels: dict[str, frozenset[str]] = {}
    if (
        not isinstance(raw_levels, dict)
        or set(raw_levels.keys()) != set(contract.LEVELS)
        or any(
            not isinstance(vals, list) or not all(isinstance(v, str) and v for v in vals)
            for vals in raw_levels.values()
        )
    ):
        errors.append("R4 preprocessing.json 缺少有效的擬合期 known_icd_levels 字典。")
    else:
        known_levels = {lv: frozenset(vals) for lv, vals in raw_levels.items()}

    # Validate backend_mode and model artifact references (without loading weights!)
    r4_cfg = manifest.get("r4_config") if isinstance(manifest.get("r4_config"), dict) else {}
    backend_mode = str(r4_cfg.get("backend_mode") or "real_r4").strip()
    if backend_mode not in VALID_R4_BACKENDS:
        errors.append(f"不支援的 R4 後端模式：{backend_mode}。")

    weights_map = manifest.get("weights")
    if not isinstance(weights_map, dict):
        errors.append("R4 model_manifest.json 的 weights 必須為具名權重路徑字典。")
        weights_map = {}

    catboost_k4_dir = bundle_root / "models" / "catboost-k4"
    cb_manifest_rel = weights_map.get("catboost_k4_manifest")
    if isinstance(cb_manifest_rel, str) and cb_manifest_rel.strip():
        try:
            catboost_k4_dir = safe_relative_path(bundle_root, cb_manifest_rel).parent
        except ValueError as exc:
            errors.append(str(exc))
    cb_missing = k4_inference.missing_bundle_files(catboost_k4_dir)
    if cb_missing:
        missing.extend(f"catboost-k4/{name}" for name in cb_missing)
    else:
        try:
            k4_inference.validate_bundle_metadata(catboost_k4_dir)
        except k4_inference.BundleError as exc:
            errors.append(f"R4 內含 CatBoost K4 靜態驗證失敗：{exc}")

    tabpfn_ckpt: Path | None = None
    causilo_dir: Path | None = None
    synthetic_surrogates: dict[str, Path] = {}

    if backend_mode == "real_r4":
        tp_rel = weights_map.get("tabpfn_fast_k2_checkpoint")
        ca_cfg_rel = weights_map.get("causilo_config")
        ca_wt_rel = weights_map.get("causilo_weights")
        for label, rel in (
            ("tabpfn_fast_k2_checkpoint", tp_rel),
            ("causilo_config", ca_cfg_rel),
            ("causilo_weights", ca_wt_rel),
        ):
            if not isinstance(rel, str) or not rel.strip():
                errors.append(f"R4 正式套件缺少必要權重參照：{label}。")
                continue
            try:
                p = safe_relative_path(bundle_root, rel)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if not p.is_file():
                missing.append(rel)
            elif label == "tabpfn_fast_k2_checkpoint":
                tabpfn_ckpt = p
            elif label == "causilo_weights":
                causilo_dir = p.parent
    else:
        for key in ("synthetic_tabpfn_k2", "synthetic_causilo_k2"):
            rel = weights_map.get(key)
            if not isinstance(rel, str) or not rel.strip():
                errors.append(f"R4 人工驗收套件缺少必要組件：{key}。")
                continue
            try:
                p = safe_relative_path(bundle_root, rel)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if not p.is_file():
                missing.append(rel)
            else:
                synthetic_surrogates[key] = p

    # Verify official ICD-10-CM references exist (without modifying anything)
    ref_dir = resolve_icd_reference_dir(bundle_root)
    for ref_name, expected_sha in contract.REFERENCE_HASHES.items():
        ref_path = ref_dir / ref_name
        if not ref_path.is_file():
            missing.append(f"icd10cm/{ref_name}")
        elif k4_features.digest(ref_path) != expected_sha:
            errors.append(f"公開 ICD-10-CM 參照檔 {ref_name} 的 SHA-256 不符。")

    if missing:
        return ValidationReport(
            valid=False,
            status=ModelStatus.MISSING_FILES,
            bundle_format="unified_v1",
            interface_version=iface,
            missing_files=tuple(missing),
            errors=(f"R4 套件缺少必要檔案：{'、'.join(missing)}。", *errors),
            verified_hashes=base_report.verified_hashes,
        ), None

    if errors or thresholds is None:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            interface_version=iface,
            errors=tuple(errors) or ("R4 套件驗證失敗。",),
            verified_hashes=base_report.verified_hashes,
        ), None

    ctx_spec = manifest.get("required_context") if isinstance(manifest.get("required_context"), dict) else {}
    exp_ctx_sha = ctx_spec.get("context_npz_sha256")
    exp_ctx_rows = ctx_spec.get("rows")
    exp_ctx_pos = ctx_spec.get("positive_rows")

    validated = ValidatedR4Bundle(
        bundle_root=bundle_root,
        manifest=manifest,
        backend_mode=backend_mode,
        thresholds=thresholds,
        routing_spec=routing_spec,
        feature_schema=feature_schema,
        preprocessing_spec=preprocessing_spec,
        known_icd_levels=known_levels,
        catboost_k4_dir=catboost_k4_dir,
        tabpfn_checkpoint=tabpfn_ckpt,
        causilo_dir=causilo_dir,
        synthetic_surrogates=synthetic_surrogates,
        reference_dir=ref_dir,
        provenance=provenance,
        metrics=metrics,
        expected_context_sha256=str(exp_ctx_sha) if isinstance(exp_ctx_sha, str) and exp_ctx_sha else None,
        expected_context_rows=int(exp_ctx_rows) if type(exp_ctx_rows) is int else None,
        expected_context_positives=int(exp_ctx_pos) if type(exp_ctx_pos) is int else None,
        model_seed=int(r4_cfg.get("model_seed", 20260914)),
        tabpfn_settings=dict(r4_cfg.get("tabpfn_settings") or {}),
        causilo_settings=dict(r4_cfg.get("causilo_settings") or {}),
    )
    return ValidationReport(
        valid=True,
        status=ModelStatus.READY,
        bundle_format="unified_v1",
        interface_version=iface,
        verified_hashes=base_report.verified_hashes,
    ), validated


def resolve_r4_context_dir(
    model_id: str,
    bundle_root: Path,
    *,
    context_arg: dict[str, Any] | None = None,
) -> Path | None:
    """Resolve context directory strictly from explicit call context, workspace binding, or bundle-local safe context."""
    if isinstance(context_arg, dict):
        raw = context_arg.get("context_dir") or context_arg.get("contextDir")
        if isinstance(raw, (str, Path)) and str(raw).strip():
            return Path(str(raw).strip())
    bound = RuntimeRegistry.get_model_context_dir(model_id)
    if bound is not None:
        return bound
    local_ctx = bundle_root / "context"
    if (local_ctx / "context_manifest.json").is_file():
        return local_ctx
    return None


def validate_r4_context(
    model_id: str,
    validated: ValidatedR4Bundle,
    *,
    context_required: bool,
    context_arg: dict[str, Any] | None = None,
) -> tuple[ContextCheckResult, Path | None]:
    """Verify safe non-pickle R4 K2 inference context without reading/printing patient data."""
    if not context_required:
        return (
            ContextCheckResult(
                status=ContextStatus.NOT_REQUIRED,
                ready=True,
                detail="此模式不需要額外推論上下文。",
            ),
            None,
        )

    ctx_dir = resolve_r4_context_dir(model_id, validated.bundle_root, context_arg=context_arg)
    if ctx_dir is None or not ctx_dir.is_dir():
        return (
            ContextCheckResult(
                status=ContextStatus.MISSING,
                ready=False,
                detail=(
                    "缺少必要推論上下文（TabPFN-3.5-Fast K2 與 Causilo 1.5.1 K2 需要已授權之本機 K2 上下文資料夾，"
                    "含 context_manifest.json 與 context_k2.npz）。請於模型管理介面綁定受控本機上下文資料夾。"
                ),
                required_keys=("context_manifest.json", "context_k2.npz"),
            ),
            None,
        )

    manifest_path = ctx_dir / "context_manifest.json"
    npz_path = ctx_dir / "context_k2.npz"
    if not manifest_path.is_file() or not npz_path.is_file():
        return (
            ContextCheckResult(
                status=ContextStatus.MISSING,
                ready=False,
                detail="指定之上下文資料夾缺少 context_manifest.json 或 context_k2.npz。",
                required_keys=("context_manifest.json", "context_k2.npz"),
            ),
            None,
        )

    if manifest_path.is_symlink() or npz_path.is_symlink():
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail="安全限制：推論上下文不可使用符號連結。",
            ),
            None,
        )

    try:
        ctx_manifest = read_json_object(manifest_path)
    except ValueError as exc:
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail=f"推論上下文清單格式無效：{exc}",
            ),
            None,
        )

    if ctx_manifest.get("format") != "r4_k2_context_npz_v1":
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail="推論上下文格式不相容（須為 r4_k2_context_npz_v1 安全非 pickle 格式）。",
            ),
            None,
        )
    if ctx_manifest.get("feature_order_sha256") != k2_feature_order_sha256():
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail="推論上下文 K2 特徵順序指紋與 R4 契約不符。",
            ),
            None,
        )
    hashes = ctx_manifest.get("sha256")
    expected_npz_sha = hashes.get("context_k2.npz") if isinstance(hashes, dict) else None
    if not isinstance(expected_npz_sha, str) or len(expected_npz_sha) != 64:
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail="推論上下文缺少有效的 context_k2.npz SHA-256 雜湊。",
            ),
            None,
        )
    actual_npz_sha = sha256_file(npz_path)
    if actual_npz_sha.lower() != expected_npz_sha.lower():
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail="推論上下文 context_k2.npz 完整性驗證失敗（SHA-256 不符）。",
            ),
            None,
        )
    if validated.expected_context_sha256 and actual_npz_sha.lower() != validated.expected_context_sha256.lower():
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail="綁定之推論上下文 SHA-256 與模型套件預期指紋不一致。",
            ),
            None,
        )
    if validated.expected_context_rows is not None and ctx_manifest.get("rows") != validated.expected_context_rows:
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail=f"推論上下文筆數不符（預期 {validated.expected_context_rows}，實際 {ctx_manifest.get('rows')}）。",
            ),
            None,
        )
    if validated.expected_context_positives is not None and ctx_manifest.get("positive_rows") != validated.expected_context_positives:
        return (
            ContextCheckResult(
                status=ContextStatus.INVALID,
                ready=False,
                detail="推論上下文陽性筆數與模型預期不一致。",
            ),
            None,
        )

    label_kind = "人工驗收上下文" if ctx_manifest.get("is_synthetic") else "受控本機推論上下文"
    return (
        ContextCheckResult(
            status=ContextStatus.READY,
            ready=True,
            detail=f"{label_kind}已驗證就緒（{ctx_manifest.get('rows')} 筆，K2 175 欄，SHA-256 吻合）。",
        ),
        ctx_dir,
    )
