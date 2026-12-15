"""Bundle detection, safety checks, hash verification, strict environment checks, and input validation."""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import subprocess
import sys
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
import pandas as pd

from surgery_risk.real_data_spec import is_missing, parse_numeric

from .runtime_registry import RuntimeRegistry, TrustedRuntime
from .schema import (
    INTERFACE_VERSION,
    SUPPORTED_INTERFACE_VERSIONS,
    VALID_MODEL_TYPES,
    BundleFormat,
    ContextCheckResult,
    ContextStatus,
    EnvironmentReport,
    EnvironmentStatus,
    FieldSchema,
    GpuCheckInfo,
    InputSchema,
    InputValidationIssue,
    InputValidationResult,
    ManifestValidationError,
    ModelCapabilities,
    ModelStatus,
    PackageCheckItem,
    RuntimeRequirement,
    ValidationReport,
)


UNIFIED_MANIFEST_NAME = "model_manifest.json"
LEGACY_TABULAR_MANIFEST_NAME = "bundle.json"
LEGACY_K4_MANIFEST_NAME = "manifest.json"

EXTERNAL_PROBE_TIMEOUT_SECONDS = 10.0

# Disallow untrusted executable scripts or arbitrary pickled objects inside imported model bundles.
FORBIDDEN_BUNDLE_EXTENSIONS: frozenset[str] = frozenset({
    ".py", ".pyc", ".pyo", ".pyd", ".pyw",
    ".sh", ".bash", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".mjs",
    ".exe", ".dll", ".so", ".dylib",
    ".pkl", ".pickle", ".joblib", ".dill", ".cloudpickle",
})

# Only real Python interpreter executable filenames are allowed for external runtime probing.
_VALID_PYTHON_EXE_PATTERN = re.compile(r"^python(\d+(\.\d+)*)?(\.exe)?$", re.IGNORECASE)
_FORBIDDEN_REQ_SUBSTRINGS = ("@", "://", "git+", "hg+", "svn+", "bzr+", "file:", "../", "..\\")
_KNOWN_GPU_FRAMEWORKS = frozenset({"catboost", "torch", "xgboost", "lightgbm"})
_SHA256_HEX_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")

# Controlled inline probe executed inside an authorized external Python via `python -I -c ...`.
_EXTERNAL_PROBE_SCRIPT = r"""
import importlib.metadata as md
import json
import platform
import sys

payload = json.loads(sys.argv[1])
req_names = payload.get("packages", [])
gpu_frameworks = payload.get("gpu_frameworks", [])

pkg_versions = {}
for name in req_names:
    try:
        pkg_versions[name] = md.version(name)
    except md.PackageNotFoundError:
        pkg_versions[name] = None
    except Exception as exc:
        pkg_versions[name] = f"__error__:{type(exc).__name__}"

fw_gpu = {}
for fw in gpu_frameworks:
    ok = False
    try:
        if fw == "catboost":
            from catboost import utils as cb_utils
            ok = int(cb_utils.get_gpu_device_count()) > 0
        elif fw == "torch":
            import torch
            ok = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
        elif fw == "xgboost":
            import xgboost as xgb
            build_info = xgb.build_info() if hasattr(xgb, "build_info") else {}
            ok = bool(build_info.get("USE_CUDA", False))
        elif fw == "lightgbm":
            import lightgbm  # noqa: F401
            ok = False
    except Exception:
        ok = False
    fw_gpu[fw] = ok

print(json.dumps({
    "esur_probe": "ok",
    "python_version": platform.python_version(),
    "executable": sys.executable,
    "packages": pkg_versions,
    "framework_gpu": fw_gpu,
}, ensure_ascii=False))
""".strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ManifestValidationError(f"模型設定格式錯誤：JSON 不可包含非標準數值常數（{token}）。")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ManifestValidationError(f"模型設定格式錯誤：JSON 物件包含重複鍵值（{key}）。")
        result[key] = value
    return result


def _is_reparse_or_symlink(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(attrs & reparse_flag)


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(
            path.read_text(encoding="utf-8-sig"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except ManifestValidationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"無法讀取 JSON 檔案 {path.name}：{exc}") from exc
    if type(data) is not dict:
        raise ManifestValidationError(f"模型設定格式錯誤：{path.name} 必須是 JSON 物件。")
    return data


def _validate_bundle_hash_key(raw_key: Any) -> str:
    """Validate and canonicalize a relative POSIX path key inside manifest `sha256`."""
    if type(raw_key) is not str or not raw_key or raw_key.strip() != raw_key:
        raise ValueError(f"sha256 雜湊清單包含無效的檔案路徑：{raw_key!r}")
    if "\\" in raw_key:
        raise ValueError(f"sha256 雜湊清單路徑必須使用正斜線（/）：{raw_key}")
    if raw_key.startswith("/") or (len(raw_key) >= 2 and raw_key[1] == ":"):
        raise ValueError(f"sha256 雜湊清單禁止絕對路徑：{raw_key}")
    if "//" in raw_key:
        raise ValueError(f"sha256 雜湊清單路徑不可包含空目錄段落：{raw_key}")
    raw_segments = raw_key.split("/")
    if any(seg in ("", ".", "..") for seg in raw_segments):
        raise ValueError(f"sha256 雜湊清單禁止使用 .、.. 或越界相對路徑：{raw_key}")
    return PurePosixPath(*raw_segments).as_posix()


def _verify_exact_bundle_casing_and_no_links(root: Path, rel_posix: str) -> Path | None:
    """Verify exact path casing on disk and reject any symlink/junction along the path.

    Returns resolved Path if the file exists with exact casing, or None if missing.
    Raises ValueError if any path segment is a symlink/reparse point or escapes root.
    """
    resolved_root = root.resolve()
    current = root
    for part in PurePosixPath(rel_posix).parts:
        if _is_reparse_or_symlink(current):
            raise ValueError(f"模型套件路徑包含未授權符號連結或 Junction：{rel_posix}")
        if not current.is_dir():
            return None
        try:
            actual_names = {entry.name for entry in current.iterdir()}
        except OSError:
            return None
        if part not in actual_names:
            return None
        current = current / part
        if _is_reparse_or_symlink(current):
            raise ValueError(f"模型套件路徑包含未授權符號連結或 Junction：{rel_posix}")
    if not current.is_file():
        return None
    resolved_target = current.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"模型套件路徑不允許跳出套件資料夾：{rel_posix}") from exc
    return resolved_target


def safe_relative_path(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("模型套件內的檔案路徑無效。")
    candidate = Path(rel)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"模型套件路徑不允許跳出套件資料夾：{rel}")
    resolved_root = root.resolve()
    resolved_target = (root / candidate).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"模型套件路徑不允許跳出套件資料夾：{rel}") from exc
    return resolved_target


def scan_bundle_safety(directory: Path) -> list[str]:
    """Reject symlinks and untrusted scripts/pickle files inside a bundle directory."""
    errors: list[str] = []
    if not directory.is_dir():
        return ["模型套件資料夾不存在。"]
    for item in directory.rglob("*"):
        if item.is_symlink():
            errors.append(f"套件包含不支援的符號連結：{item.relative_to(directory)}")
            continue
        if item.is_file() and item.suffix.lower() in FORBIDDEN_BUNDLE_EXTENSIONS:
            errors.append(f"安全限制：模型套件不可包含可執行程式或未受信任序列化檔案（{item.name}）。")
    return errors


def detect_bundle_format(directory: Path) -> tuple[BundleFormat, Path]:
    """Detect bundle format and return (format, effective_bundle_root)."""
    if not directory.is_dir():
        return "unknown", directory
    if (directory / UNIFIED_MANIFEST_NAME).is_file():
        return "unified_v1", directory
    if (directory / "bundle" / UNIFIED_MANIFEST_NAME).is_file():
        return "unified_v1", directory / "bundle"
    if (directory / LEGACY_TABULAR_MANIFEST_NAME).is_file():
        return "legacy_tabular", directory
    if (directory / "bundle" / LEGACY_TABULAR_MANIFEST_NAME).is_file():
        return "legacy_tabular", directory / "bundle"
    if (directory / LEGACY_K4_MANIFEST_NAME).is_file():
        return "legacy_k4", directory
    return "unknown", directory


def validate_unified_manifest(directory: Path) -> tuple[ValidationReport, dict[str, Any] | None]:
    """Validate a v1 unified model_manifest.json bundle (format, version, safety, files, SHA-256)."""
    manifest_path = directory / UNIFIED_MANIFEST_NAME
    if not manifest_path.is_file():
        return ValidationReport(
            valid=False,
            status=ModelStatus.MISSING_FILES,
            bundle_format="unified_v1",
            missing_files=(UNIFIED_MANIFEST_NAME,),
            errors=(f"缺少必要檔案：{UNIFIED_MANIFEST_NAME}。",),
        ), None

    safety_errors = scan_bundle_safety(directory)
    if safety_errors:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            errors=tuple(safety_errors),
        ), None

    try:
        manifest = read_json_object(manifest_path)
    except ValueError as exc:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            errors=(str(exc),),
        ), None

    iface_ver = str(manifest.get("interface_version", "")).strip()
    if iface_ver not in SUPPORTED_INTERFACE_VERSIONS:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VERSION_INCOMPATIBLE,
            bundle_format="unified_v1",
            interface_version=iface_ver or "未知",
            errors=(f"模型套件介面版本不相容（套件為 {iface_ver or '未標示'}，本版本支援 {INTERFACE_VERSION}）。",),
        ), manifest

    required_keys = ("model_id", "name", "version", "engine")
    missing_keys = [
        key for key in required_keys
        if type(manifest.get(key)) is not str or not str(manifest.get(key)).strip()
    ]
    if missing_keys:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            interface_version=iface_ver,
            errors=(f"模型設定格式錯誤：model_manifest.json 缺少或格式無效的必要字串欄位：{'、'.join(missing_keys)}。",),
        ), manifest

    # Strict top-level structural & type checks (no silent fallback or coercion)
    if "model_type" in manifest:
        mt = manifest["model_type"]
        if type(mt) is not str or mt.strip() not in VALID_MODEL_TYPES:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format="unified_v1",
                interface_version=iface_ver,
                errors=("模型設定格式錯誤：model_type 必須為 single、ensemble、routed 或 composite。",),
            ), manifest
    if "target" in manifest and type(manifest["target"]) is not dict:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            interface_version=iface_ver,
            errors=("模型設定格式錯誤：target 必須為 JSON 物件。",),
        ), manifest

    # Strict capabilities validation
    if "capabilities" in manifest:
        if type(manifest["capabilities"]) is not dict:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format="unified_v1",
                interface_version=iface_ver,
                errors=("模型設定格式錯誤：capabilities 必須為 JSON 物件。",),
            ), manifest
        try:
            ModelCapabilities.from_dict(manifest["capabilities"])
        except ManifestValidationError as exc:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format="unified_v1",
                interface_version=iface_ver,
                errors=(str(exc),),
            ), manifest

    # Strict runtime validation + security check against external_python
    if "runtime" in manifest:
        if type(manifest["runtime"]) is not dict:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format="unified_v1",
                interface_version=iface_ver,
                errors=("模型設定格式錯誤：runtime 必須為 JSON 物件。",),
            ), manifest
        try:
            parsed_runtime = RuntimeRequirement.from_dict(manifest["runtime"])
        except ManifestValidationError as exc:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format="unified_v1",
                interface_version=iface_ver,
                errors=(str(exc),),
            ), manifest
        if parsed_runtime.external_python is not None:
            return ValidationReport(
                valid=False,
                status=ModelStatus.VALIDATION_FAILED,
                bundle_format="unified_v1",
                interface_version=iface_ver,
                errors=("安全限制：模型套件不可自行指定 external_python 執行檔路徑，請改用工作區受控設定的 runtime_id。",),
            ), manifest
        for pkg_spec in parsed_runtime.python_packages:
            req, pkg_err = _parse_requirement_safe(pkg_spec)
            if req is None:
                return ValidationReport(
                    valid=False,
                    status=ModelStatus.VALIDATION_FAILED,
                    bundle_format="unified_v1",
                    interface_version=iface_ver,
                    errors=(f"模型設定格式錯誤：{pkg_err}",),
                ), manifest

    missing_files: list[str] = []
    errors: list[str] = []

    def check_ref(ref: Any, *, required: bool = False) -> None:
        if isinstance(ref, str) and ref.strip():
            try:
                target = safe_relative_path(directory, ref)
            except ValueError as exc:
                errors.append(str(exc))
                return
            if not target.is_file():
                missing_files.append(ref)
        elif required and not isinstance(ref, dict):
            errors.append("套件缺少輸入欄位規格設定。")

    check_ref(manifest.get("input_schema"), required=True)
    for optional_key in ("preprocessing", "thresholds", "metrics"):
        check_ref(manifest.get(optional_key), required=False)

    weights = manifest.get("weights") or manifest.get("artifacts") or []
    if isinstance(weights, str):
        check_ref(weights)
    elif isinstance(weights, list):
        for item in weights:
            if isinstance(item, str):
                check_ref(item)
    elif isinstance(weights, dict):
        for item in weights.values():
            if isinstance(item, str):
                check_ref(item)

    verified_hashes = 0
    if "sha256" in manifest:
        hashes = manifest["sha256"]
        if type(hashes) is not dict:
            errors.append("模型設定格式錯誤：sha256 必須為 JSON 物件（檔案相對路徑與 64 位十六進位雜湊對應表）。")
        else:
            seen_lower_paths: dict[str, str] = {}
            seen_resolved_paths: dict[Path, str] = {}
            for rel_path, expected_hash in hashes.items():
                try:
                    canonical_rel = _validate_bundle_hash_key(rel_path)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue

                lower_key = canonical_rel.lower()
                if lower_key in seen_lower_paths:
                    errors.append(
                        f"sha256 雜湊清單包含重複或大小寫衝突的檔案路徑：{rel_path} 與 {seen_lower_paths[lower_key]}。"
                    )
                    continue
                seen_lower_paths[lower_key] = rel_path

                if type(expected_hash) is not str or not _SHA256_HEX_PATTERN.fullmatch(expected_hash):
                    errors.append(
                        f"模型設定格式錯誤：sha256[{rel_path}] 必須為 64 位十六進位 SHA-256 字串。"
                    )
                    continue

                try:
                    safe_relative_path(directory, canonical_rel)
                    target = _verify_exact_bundle_casing_and_no_links(directory, canonical_rel)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue

                if target is None:
                    if canonical_rel not in missing_files:
                        missing_files.append(canonical_rel)
                    continue

                if target in seen_resolved_paths:
                    errors.append(
                        f"sha256 雜湊清單包含指向同一檔案的衝突路徑：{rel_path} 與 {seen_resolved_paths[target]}。"
                    )
                    continue
                seen_resolved_paths[target] = rel_path

                actual = sha256_file(target)
                if actual.lower() != expected_hash.lower():
                    errors.append(f"檔案完整性驗證失敗：{canonical_rel} 的 SHA-256 與清單不符。")
                else:
                    verified_hashes += 1

    if missing_files:
        return ValidationReport(
            valid=False,
            status=ModelStatus.MISSING_FILES,
            bundle_format="unified_v1",
            interface_version=iface_ver,
            missing_files=tuple(missing_files),
            errors=(f"缺少必要模型檔案：{'、'.join(missing_files)}。", *errors),
            verified_hashes=verified_hashes,
        ), manifest

    if errors:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            interface_version=iface_ver,
            errors=tuple(errors),
            verified_hashes=verified_hashes,
        ), manifest

    # Validate referenced input_schema & thresholds structure strictly
    try:
        schema_section = resolve_manifest_section(directory, manifest.get("input_schema"))
        if schema_section is None:
            raise ManifestValidationError("模型設定格式錯誤：缺少有效的 input_schema 設定。")
        InputSchema.from_dict(schema_section)
        thr_section = resolve_manifest_section(directory, manifest.get("thresholds"))
        if thr_section is not None:
            for tk, tv in thr_section.items():
                if tv is None:
                    continue
                if type(tv) not in (int, float) or not math.isfinite(tv):
                    raise ManifestValidationError(f"模型設定格式錯誤：thresholds.{tk} 必須為有限數值或 null。")
    except (ManifestValidationError, ValueError) as exc:
        return ValidationReport(
            valid=False,
            status=ModelStatus.VALIDATION_FAILED,
            bundle_format="unified_v1",
            interface_version=iface_ver,
            errors=(str(exc),),
            verified_hashes=verified_hashes,
        ), manifest

    return ValidationReport(
        valid=True,
        status=ModelStatus.READY,
        bundle_format="unified_v1",
        interface_version=iface_ver,
        verified_hashes=verified_hashes,
    ), manifest


def resolve_manifest_section(directory: Path, value: Any) -> dict[str, Any] | None:
    """Load an inline dict or referenced relative JSON file from a unified manifest."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        target = safe_relative_path(directory, value)
        if not target.is_file():
            raise ValueError(f"找不到模型套件設定檔：{value}")
        return read_json_object(target)
    return None


# ---------------------------------------------------------------------------
# Strict Python Package, Independent Runtime, GPU, and Context Verification
# ---------------------------------------------------------------------------


def _parse_requirement_safe(raw_spec: str) -> tuple[Requirement | None, str]:
    spec = str(raw_spec or "").strip()
    if not spec:
        return None, "套件需求字串不可為空。"
    lowered = spec.lower()
    if any(token in lowered for token in _FORBIDDEN_REQ_SUBSTRINGS) or "/" in spec or "\\" in spec:
        return None, f"安全限制：套件需求不可包含網址、VCS 或本機路徑（{spec}）。"
    try:
        req = Requirement(spec)
    except InvalidRequirement:
        return None, f"套件需求格式無效：{spec}。"
    if req.url:
        return None, f"安全限制：套件需求不可包含直接網址參照（{spec}）。"
    return req, ""


def _describe_version_mismatch(req: Requirement, installed: Version) -> str:
    """Distinguish version too low, version too high, or exact mismatch."""
    for spec in req.specifier:
        try:
            bound = Version(spec.version)
        except InvalidVersion:
            continue
        if spec.operator in (">=", ">", "~=") and installed < bound:
            return f"套件 {req.name} 版本過低：目前為 {installed}，需求為 {req}。"
        if spec.operator == ">" and installed == bound:
            return f"套件 {req.name} 版本過低：目前為 {installed}，需求為 {req}。"
        if spec.operator in ("<=", "<") and installed > bound:
            return f"套件 {req.name} 版本過高：目前為 {installed}，需求為 {req}。"
        if spec.operator == "<" and installed == bound:
            return f"套件 {req.name} 版本過高：目前為 {installed}，需求為 {req}。"
    return f"套件 {req.name} 版本不相容：目前為 {installed}，需求為 {req}。"


def _get_local_distribution_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _evaluate_package_specs(
    raw_specs: tuple[str, ...],
    version_lookup: dict[str, str | None],
) -> list[PackageCheckItem]:
    items: list[PackageCheckItem] = []
    for raw in raw_specs:
        req, parse_err = _parse_requirement_safe(raw)
        if req is None:
            items.append(PackageCheckItem(
                spec=raw,
                name=raw,
                installed_version=None,
                status=EnvironmentStatus.INVALID_REQUIREMENT,
                detail=parse_err,
            ))
            continue

        raw_ver = version_lookup.get(req.name)
        if raw_ver is None:
            items.append(PackageCheckItem(
                spec=str(req),
                name=req.name,
                installed_version=None,
                status=EnvironmentStatus.MISSING_PACKAGE,
                detail=f"缺少必要套件：{req}。",
            ))
            continue

        if isinstance(raw_ver, str) and raw_ver.startswith("__error__:"):
            items.append(PackageCheckItem(
                spec=str(req),
                name=req.name,
                installed_version=None,
                status=EnvironmentStatus.CHECK_FAILED,
                detail=f"無法取得套件 {req.name} 的已安裝版本（{raw_ver}）。",
            ))
            continue

        try:
            installed_ver = Version(str(raw_ver))
        except InvalidVersion:
            items.append(PackageCheckItem(
                spec=str(req),
                name=req.name,
                installed_version=str(raw_ver),
                status=EnvironmentStatus.CHECK_FAILED,
                detail=f"無法解析套件 {req.name} 的版本字串：{raw_ver}。",
            ))
            continue

        if req.specifier and not req.specifier.contains(installed_ver, prereleases=True):
            items.append(PackageCheckItem(
                spec=str(req),
                name=req.name,
                installed_version=str(installed_ver),
                status=EnvironmentStatus.VERSION_MISMATCH,
                detail=_describe_version_mismatch(req, installed_ver),
            ))
            continue

        items.append(PackageCheckItem(
            spec=str(req),
            name=req.name,
            installed_version=str(installed_ver),
            status=EnvironmentStatus.READY,
            detail=f"{req.name} {installed_ver} 符合需求。",
        ))
    return items


def _infer_gpu_frameworks(requirement: RuntimeRequirement) -> tuple[str, ...]:
    if requirement.gpu_frameworks:
        return requirement.gpu_frameworks
    inferred: list[str] = []
    for raw in requirement.python_packages:
        req, _ = _parse_requirement_safe(raw)
        if req is not None:
            key = req.name.lower().replace("-", "_")
            if key in _KNOWN_GPU_FRAMEWORKS and key not in inferred:
                inferred.append(key)
    return tuple(inferred)


def _probe_hardware_gpu(*, timeout: float = 5.0) -> dict[str, Any]:
    """Query physical NVIDIA GPU name and memory via nvidia-smi without shell=True.

    Returns dict with keys: present, name, total_memory_gb, free_memory_gb, verifiable, reason.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {
            "present": False,
            "name": "",
            "total_memory_gb": None,
            "free_memory_gb": None,
            "verifiable": False,
            "reason": "未偵測到 nvidia-smi，無法確認本機 NVIDIA GPU 與記憶體資訊。",
        }
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "present": False,
            "name": "",
            "total_memory_gb": None,
            "free_memory_gb": None,
            "verifiable": False,
            "reason": "nvidia-smi 查詢逾時，無法確認 GPU 狀態。",
        }
    except OSError as exc:
        return {
            "present": False,
            "name": "",
            "total_memory_gb": None,
            "free_memory_gb": None,
            "verifiable": False,
            "reason": f"無法執行 nvidia-smi（{exc}）。",
        }
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "present": False,
            "name": "",
            "total_memory_gb": None,
            "free_memory_gb": None,
            "verifiable": True,
            "reason": "本機目前無可用的 NVIDIA GPU 裝置。",
        }
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [segment.strip() for segment in first_line.split(",")]
    if len(parts) < 3:
        return {
            "present": True,
            "name": parts[0] if parts else "",
            "total_memory_gb": None,
            "free_memory_gb": None,
            "verifiable": False,
            "reason": "GPU 資訊輸出格式無法解析，無法可靠確認 GPU 記憶體。",
        }
    try:
        total_gb = float(parts[1]) / 1024.0
        free_gb = float(parts[2]) / 1024.0
    except ValueError:
        return {
            "present": True,
            "name": parts[0],
            "total_memory_gb": None,
            "free_memory_gb": None,
            "verifiable": False,
            "reason": "無法解析 GPU 記憶體數值。",
        }
    return {
        "present": True,
        "name": parts[0],
        "total_memory_gb": total_gb,
        "free_memory_gb": free_gb,
        "verifiable": True,
        "reason": f"{parts[0]}（總記憶體 {total_gb:.1f} GB，可用 {free_gb:.1f} GB）",
    }


def _probe_local_framework_gpu(frameworks: tuple[str, ...]) -> dict[str, bool]:
    """Check GPU availability per ML framework in the current (default) Python runtime."""
    support: dict[str, bool] = {}
    for fw in frameworks:
        ok = False
        try:
            if fw == "catboost":
                from catboost import utils as cb_utils

                ok = int(cb_utils.get_gpu_device_count()) > 0
            elif fw == "torch":
                import torch  # type: ignore[import-not-found]

                ok = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
            elif fw == "xgboost":
                import xgboost as xgb

                build_info = xgb.build_info() if hasattr(xgb, "build_info") else {}
                ok = bool(build_info.get("USE_CUDA", False))
            elif fw == "lightgbm":
                # Standard pip wheels on Windows do not include OpenCL/CUDA GPU builds by default.
                ok = False
        except Exception:
            ok = False
        support[fw] = ok
    return support


def is_valid_python_executable_path(path: Path) -> tuple[bool, str]:
    """Validate that a configured path points to a real Python interpreter binary (never a script)."""
    if not path.exists():
        return False, f"找不到指定的 Python 執行檔：{path}"
    if path.is_symlink() or not path.is_file():
        return False, f"指定的 Python 路徑不是有效執行檔：{path}"
    if not _VALID_PYTHON_EXE_PATTERN.fullmatch(path.name):
        return False, f"指定的檔案不是有效的 Python 直譯器（不允許腳本或非 Python 執行檔）：{path.name}"
    return True, ""


def _probe_external_python(
    python_path: Path,
    package_names: tuple[str, ...],
    gpu_frameworks: tuple[str, ...],
    *,
    timeout: float = EXTERNAL_PROBE_TIMEOUT_SECONDS,
) -> tuple[EnvironmentStatus, dict[str, Any] | None, str]:
    """Run controlled isolated probe inside a trusted external Python interpreter."""
    ok_path, path_err = is_valid_python_executable_path(python_path)
    if not ok_path:
        status = EnvironmentStatus.MISSING_RUNTIME if not python_path.exists() else EnvironmentStatus.INVALID_RUNTIME
        return status, None, path_err

    payload = json.dumps(
        {"packages": list(package_names), "gpu_frameworks": list(gpu_frameworks)},
        ensure_ascii=False,
    )
    try:
        proc = subprocess.run(
            [str(python_path), "-I", "-c", _EXTERNAL_PROBE_SCRIPT, payload],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return (
            EnvironmentStatus.CHECK_FAILED,
            None,
            f"外部 Python 環境驗證逾時（超過 {timeout:g} 秒）：{python_path}",
        )
    except OSError as exc:
        return (
            EnvironmentStatus.INVALID_RUNTIME,
            None,
            f"無法啟動外部 Python 直譯器（{exc}）：{python_path}",
        )

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:]
        suffix = f"（{detail[0][:120]}）" if detail else ""
        return (
            EnvironmentStatus.INVALID_RUNTIME,
            None,
            f"指定的執行檔未通過 Python 直譯器驗證{suffix}。",
        )

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return EnvironmentStatus.INVALID_RUNTIME, None, "指定的執行檔未回傳有效的 Python 環境偵測結果。"
    try:
        parsed = json.loads(lines[-1])
    except json.JSONDecodeError:
        return EnvironmentStatus.INVALID_RUNTIME, None, "指定的執行檔輸出格式無效，不是受支援的 Python 直譯器。"
    if not isinstance(parsed, dict) or parsed.get("esur_probe") != "ok" or not parsed.get("python_version"):
        return EnvironmentStatus.INVALID_RUNTIME, None, "指定的執行檔未通過 ESUR Python 環境驗證。"
    return EnvironmentStatus.READY, parsed, ""


def _evaluate_gpu(
    requirement: RuntimeRequirement,
    hw: dict[str, Any],
    fw_support: dict[str, bool],
    *,
    adapter_supports_cpu_fallback: bool = True,
    adapter_supports_gpu_switching: bool = True,
) -> tuple[GpuCheckInfo, list[str], list[str], EnvironmentStatus]:
    issues: list[str] = []
    warnings: list[str] = []
    present = bool(hw.get("present"))
    total_gb = hw.get("total_memory_gb")
    free_gb = hw.get("free_memory_gb")
    gpu_name = str(hw.get("name") or "")
    verifiable = bool(hw.get("verifiable"))
    reason = str(hw.get("reason") or "")

    frameworks_ready = (
        all(fw_support.values()) if fw_support else present
    )
    gpu_usable = present and frameworks_ready
    status = EnvironmentStatus.READY
    can_fallback = bool(requirement.allow_cpu_fallback and adapter_supports_cpu_fallback)
    cpu_fallback_used = False
    cpu_fallback_reason = ""

    def _handle_gpu_failure(fail_status: EnvironmentStatus, msg: str) -> None:
        nonlocal status, cpu_fallback_used, cpu_fallback_reason
        if can_fallback:
            cpu_fallback_used = True
            cpu_fallback_reason = msg + "（模型已宣告允許且此適配器支援降級至 CPU 執行）"
            warnings.append(cpu_fallback_reason)
            status = EnvironmentStatus.READY
        elif requirement.allow_cpu_fallback and not adapter_supports_cpu_fallback:
            status = fail_status
            issues.append(msg + "（模型雖宣告 allow_cpu_fallback=true，但此適配器不支援 CPU 推論，無法降級執行。）")
        else:
            status = fail_status
            issues.append(msg)

    if requirement.gpu_required:
        if not present:
            if not verifiable:
                _handle_gpu_failure(
                    EnvironmentStatus.GPU_UNVERIFIABLE,
                    f"無法確認 GPU 狀態：{reason or '無法取得裝置資訊。'}",
                )
            else:
                _handle_gpu_failure(
                    EnvironmentStatus.GPU_UNAVAILABLE,
                    "此模型需要 GPU，但目前環境未偵測到可用 GPU。",
                )
        elif fw_support and not frameworks_ready:
            unsupported = [fw for fw, ok in fw_support.items() if not ok]
            _handle_gpu_failure(
                EnvironmentStatus.GPU_UNAVAILABLE,
                f"系統雖偵測到 GPU（{gpu_name or 'CUDA'}），但目標執行環境中的框架未啟用 GPU 支援：{'、'.join(unsupported)}。",
            )
        elif requirement.min_gpu_memory_gb is not None:
            if total_gb is None:
                _handle_gpu_failure(
                    EnvironmentStatus.GPU_UNVERIFIABLE,
                    f"模型需要至少 {requirement.min_gpu_memory_gb:g} GB GPU 記憶體，但無法可靠取得 GPU 記憶體資訊。",
                )
            elif total_gb < requirement.min_gpu_memory_gb:
                _handle_gpu_failure(
                    EnvironmentStatus.INSUFFICIENT_GPU_MEMORY,
                    (
                        f"GPU 記憶體不足：模型需要至少 {requirement.min_gpu_memory_gb:g} GB，"
                        f"目前 GPU（{gpu_name or 'GPU'}）僅 {total_gb:.1f} GB。"
                    ),
                )
        if not issues and not adapter_supports_gpu_switching:
            if not cpu_fallback_used:
                _handle_gpu_failure(
                    EnvironmentStatus.UNSUPPORTED_DEVICE,
                    "此模型要求 GPU 推論，但目前適配器尚未支援主動 CPU／GPU 推論裝置切換。",
                )
            else:
                warnings.append("能力提醒：此適配器目前以 CPU 執行推論，尚未支援主動 CPU／GPU 推論裝置切換。")

    if not requirement.gpu_required:
        effective_device = "cpu"
    elif issues:
        effective_device = "unsupported"
    elif cpu_fallback_used:
        effective_device = "cpu"
    else:
        effective_device = "gpu"

    info = GpuCheckInfo(
        present=present,
        available=gpu_usable,
        name=gpu_name,
        total_memory_gb=total_gb,
        free_memory_gb=free_gb,
        required=requirement.gpu_required,
        min_memory_gb=requirement.min_gpu_memory_gb,
        allow_cpu_fallback=requirement.allow_cpu_fallback,
        framework_support=fw_support,
        status=status,
        reason=reason if not issues else issues[0],
        adapter_gpu_supported=adapter_supports_gpu_switching,
        effective_device=effective_device,
        cpu_fallback_used=cpu_fallback_used,
        cpu_fallback_reason=cpu_fallback_reason,
    )
    return info, issues, warnings, status


def merge_adapter_packages(
    base_packages: tuple[str, ...],
    adapter_packages: tuple[str, ...],
) -> tuple[str, ...]:
    """Append adapter-required packages while strictly preserving every declared constraint.

    If the adapter specifies a version constraint for a package already present in
    `base_packages`, both constraints are retained so conflicting version bounds are
    detected instead of silently dropped.
    """
    merged = list(base_packages)
    declared_canonical: set[str] = set()
    declared_exact: set[str] = set()
    for spec in base_packages:
        req, _ = _parse_requirement_safe(spec)
        if req is not None:
            cname = canonicalize_name(req.name)
            declared_canonical.add(cname)
            declared_exact.add(f"{cname}{req.specifier}")
    for extra in adapter_packages:
        req, _ = _parse_requirement_safe(extra)
        if req is None:
            continue
        cname = canonicalize_name(req.name)
        exact_key = f"{cname}{req.specifier}"
        if cname not in declared_canonical:
            merged.append(extra)
            declared_canonical.add(cname)
            declared_exact.add(exact_key)
        elif req.specifier and exact_key not in declared_exact:
            merged.append(extra)
            declared_exact.add(exact_key)
    return tuple(merged)


def check_runtime_environment(
    requirement: RuntimeRequirement,
    *,
    context_check: ContextCheckResult | None = None,
    timeout: float = EXTERNAL_PROBE_TIMEOUT_SECONDS,
    adapter_supports_cpu_fallback: bool = True,
    adapter_supports_gpu_switching: bool = True,
) -> EnvironmentReport:
    """Strictly verify runtime interpreter, package versions, GPU hardware/VRAM/frameworks, and context.

    Separates `environment_compatible` (whether the probed environment satisfies requirements)
    from `execution_supported` (whether Workbench code actually implements an executor for
    `runtime_id`). Configuration booleans such as `worker_supported` can NEVER grant execution.
    """
    issues: list[str] = []
    warnings: list[str] = []
    primary_status: EnvironmentStatus = EnvironmentStatus.READY

    def record_failure(status: EnvironmentStatus, message: str) -> None:
        nonlocal primary_status
        if primary_status == EnvironmentStatus.READY:
            primary_status = status
        if message and message not in issues:
            issues.append(message)

    runtime_id = requirement.runtime_id or "default"
    execution_supported = RuntimeRegistry.is_execution_supported(runtime_id)

    # 1. Security guard: reject any model manifest attempting to specify an arbitrary executable directly.
    if requirement.external_python:
        record_failure(
            EnvironmentStatus.INVALID_RUNTIME,
            "安全限制：模型套件不可直接指定外部執行檔路徑，請改用工作區受控設定的 runtime_id。",
        )
        return EnvironmentReport(
            ready=False,
            status=primary_status,
            runtime_id=runtime_id,
            environment_compatible=False,
            execution_supported=False,
            gpu_required=requirement.gpu_required,
            issues=tuple(issues),
        )

    # 2. Resolve runtime_id strictly from Workbench's trusted RuntimeRegistry.
    trusted_runtime: TrustedRuntime | None = RuntimeRegistry.get(runtime_id)
    if trusted_runtime is None:
        record_failure(
            EnvironmentStatus.MISSING_RUNTIME,
            f"找不到已授權的執行環境「{runtime_id}」，請於工作區受控設定（trusted-runtimes.json）註冊該環境。",
        )
        return EnvironmentReport(
            ready=False,
            status=primary_status,
            runtime_id=runtime_id,
            environment_compatible=False,
            execution_supported=execution_supported,
            gpu_required=requirement.gpu_required,
            issues=tuple(issues),
        )

    # 3. Parse package names upfront so external probe checks the exact target runtime's distributions.
    parsed_names: list[str] = []
    for raw_spec in requirement.python_packages:
        req, _ = _parse_requirement_safe(raw_spec)
        if req is not None and req.name not in parsed_names:
            parsed_names.append(req.name)
    gpu_frameworks = _infer_gpu_frameworks(requirement)

    # 4. Probe target Python environment (default vs isolated trusted external Python).
    python_version = ""
    python_exe = str(trusted_runtime.python_executable)
    version_lookup: dict[str, str | None] = {}
    fw_gpu_support: dict[str, bool] = {}

    if runtime_id == "default":
        python_version = platform.python_version()
        for name in parsed_names:
            version_lookup[name] = _get_local_distribution_version(name)
        if requirement.gpu_required:
            fw_gpu_support = _probe_local_framework_gpu(gpu_frameworks)
    else:
        probe_status, probe_data, probe_err = _probe_external_python(
            trusted_runtime.python_executable,
            tuple(parsed_names),
            gpu_frameworks if requirement.gpu_required else (),
            timeout=timeout,
        )
        if probe_status != EnvironmentStatus.READY or probe_data is None:
            record_failure(probe_status, probe_err)
            return EnvironmentReport(
                ready=False,
                status=primary_status,
                runtime_id=runtime_id,
                environment_compatible=False,
                execution_supported=execution_supported,
                python_executable=python_exe,
                gpu_required=requirement.gpu_required,
                issues=tuple(issues),
            )
        python_version = str(probe_data.get("python_version") or "")
        version_lookup = dict(probe_data.get("packages") or {})
        fw_gpu_support = {k: bool(v) for k, v in (probe_data.get("framework_gpu") or {}).items()}

    # 5. Evaluate Python package version constraints strictly via packaging.
    pkg_items = _evaluate_package_specs(requirement.python_packages, version_lookup)
    missing_pkgs: list[str] = []
    for item in pkg_items:
        if item.status != EnvironmentStatus.READY:
            if item.status == EnvironmentStatus.MISSING_PACKAGE:
                missing_pkgs.append(item.spec)
            record_failure(item.status, item.detail)

    # 6. Evaluate GPU hardware, VRAM, and target-runtime framework support.
    if requirement.gpu_required:
        hw_gpu = _probe_hardware_gpu()
        gpu_info, gpu_issues, gpu_warnings, gpu_status = _evaluate_gpu(
            requirement,
            hw_gpu,
            fw_gpu_support,
            adapter_supports_cpu_fallback=adapter_supports_cpu_fallback,
            adapter_supports_gpu_switching=adapter_supports_gpu_switching,
        )
        warnings.extend(gpu_warnings)
        for msg in gpu_issues:
            record_failure(gpu_status, msg)
    else:
        gpu_info = GpuCheckInfo(
            present=False,
            available=False,
            required=False,
            allow_cpu_fallback=True,
            status=EnvironmentStatus.READY,
            reason="此模型不要求 GPU。",
            adapter_gpu_supported=adapter_supports_gpu_switching,
            effective_device="cpu",
            cpu_fallback_used=False,
            cpu_fallback_reason="",
        )

    # 7. Evaluate inference context requirement (never warn-and-proceed when missing/invalid).
    resolved_context = context_check
    if requirement.context_required:
        if resolved_context is None:
            resolved_context = ContextCheckResult(
                status=ContextStatus.UNVERIFIED,
                ready=False,
                detail="此模型需要額外推論上下文，但尚未完成上下文驗證。",
            )
        if not resolved_context.ready:
            ctx_map = {
                ContextStatus.MISSING: EnvironmentStatus.CONTEXT_MISSING,
                ContextStatus.INVALID: EnvironmentStatus.CONTEXT_INVALID,
                ContextStatus.UNVERIFIED: EnvironmentStatus.CONTEXT_UNVERIFIED,
            }
            record_failure(
                ctx_map.get(resolved_context.status, EnvironmentStatus.CONTEXT_MISSING),
                resolved_context.detail or resolved_context.status.label,
            )
    elif resolved_context is None:
        resolved_context = ContextCheckResult(
            status=ContextStatus.NOT_REQUIRED,
            ready=True,
            detail="不需要額外推論上下文。",
        )

    environment_compatible = len(issues) == 0

    # 8. Separate check: Workbench code-level execution capability for `runtime_id`.
    # Even when external environment probing succeeds (environment_compatible=True),
    # non-default runtimes remain UNSUPPORTED_RUNTIME until an external worker is implemented in code.
    if not execution_supported:
        if environment_compatible:
            record_failure(
                EnvironmentStatus.UNSUPPORTED_RUNTIME,
                "執行環境檢查完成，目前版本尚未支援此獨立環境的模型推論。",
            )
        else:
            warnings.append("目前版本尚未支援此獨立環境的模型推論。")

    return EnvironmentReport(
        ready=(environment_compatible and execution_supported),
        status=primary_status,
        runtime_id=runtime_id,
        environment_compatible=environment_compatible,
        execution_supported=execution_supported,
        python_version=python_version,
        python_executable=python_exe,
        gpu_required=requirement.gpu_required,
        gpu_available=gpu_info.available,
        gpu_reason=gpu_info.reason,
        effective_device=gpu_info.effective_device,
        gpu=gpu_info,
        packages=tuple(pkg_items),
        missing_packages=tuple(missing_pkgs),
        context=resolved_context,
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Input Column Mapping & Schema Validation
# ---------------------------------------------------------------------------


def map_input_columns(
    schema: InputSchema,
    available_columns: list[str] | tuple[str, ...],
) -> tuple[dict[str, str], list[str], list[str]]:
    """Map schema fields to actual input column names (exact match first, then aliases).

    Returns (mapped_columns, missing_required_columns, missing_optional_columns).
    """
    available = list(available_columns)
    available_set = set(available)
    lowered_lookup: dict[str, str] = {}
    for col in available:
        key = col.casefold()
        if key not in lowered_lookup:
            lowered_lookup[key] = col

    mapped: dict[str, str] = {}
    missing_required: list[str] = []
    missing_optional: list[str] = []

    for field in schema.fields:
        matched: str | None = None
        if field.name in available_set:
            matched = field.name
        else:
            for alias in field.aliases:
                if alias in available_set:
                    matched = alias
                    break
            if matched is None:
                for candidate in (field.name, *field.aliases):
                    hit = lowered_lookup.get(candidate.casefold())
                    if hit is not None:
                        matched = hit
                        break
        if matched is not None:
            mapped[field.name] = matched
        elif field.required:
            missing_required.append(field.name)
        else:
            missing_optional.append(field.name)

    return mapped, missing_required, missing_optional


def _validate_single_value(
    field: FieldSchema,
    raw_value: Any,
    *,
    row_number: int | None,
    strict_options: bool,
) -> tuple[bool, InputValidationIssue | None]:
    """Validate one cell value. Returns (is_missing_cell, issue_or_none)."""
    text_val = "" if raw_value is None else str(raw_value).strip()
    if is_missing(text_val):
        if not field.allow_missing:
            return True, InputValidationIssue(
                field=field.name,
                code="missing_not_allowed",
                message=f"欄位「{field.display_name}」（{field.name}）不可為空值。",
                row=row_number,
                value="",
            )
        return True, None

    if text_val.startswith("="):
        return False, InputValidationIssue(
            field=field.name,
            code="formula_not_allowed",
            message=f"欄位「{field.display_name}」不可包含試算表公式。",
            row=row_number,
            value=text_val[:40],
        )

    if field.type == "numeric":
        parsed = parse_numeric(text_val)
        if not parsed.accepted or parsed.value is None or not math.isfinite(parsed.value):
            return False, InputValidationIssue(
                field=field.name,
                code="invalid_numeric",
                message=f"欄位「{field.display_name}」（{field.name}）必須為有效數值（收到：{text_val[:30]}）。",
                row=row_number,
                value=text_val[:40],
            )
        if field.min_value is not None and parsed.value < field.min_value:
            return False, InputValidationIssue(
                field=field.name,
                code="below_min",
                message=f"欄位「{field.display_name}」不可小於 {field.min_value:g}（收到：{parsed.value:g}）。",
                row=row_number,
                value=text_val[:40],
            )
        if field.max_value is not None and parsed.value > field.max_value:
            return False, InputValidationIssue(
                field=field.name,
                code="above_max",
                message=f"欄位「{field.display_name}」不可大於 {field.max_value:g}（收到：{parsed.value:g}）。",
                row=row_number,
                value=text_val[:40],
            )
    elif field.type == "binary":
        parsed = parse_numeric(text_val)
        if not parsed.accepted or parsed.value not in (0, 1):
            return False, InputValidationIssue(
                field=field.name,
                code="invalid_binary",
                message=f"欄位「{field.display_name}」請輸入 0、1 或留白。",
                row=row_number,
                value=text_val[:40],
            )
    elif field.type == "categorical" and field.options and strict_options:
        if text_val not in field.options:
            opts = "、".join(field.options[:8])
            return False, InputValidationIssue(
                field=field.name,
                code="invalid_option",
                message=f"欄位「{field.display_name}」不在允許選項中（允許：{opts}；收到：{text_val[:30]}）。",
                row=row_number,
                value=text_val[:40],
            )

    return False, None


def validate_against_schema(
    schema: InputSchema,
    data: dict[str, Any] | pd.DataFrame,
    *,
    strict_options: bool = False,
    max_errors: int = 50,
    allow_missing_keys_in_dict: bool = True,
) -> InputValidationResult:
    """Validate either a single dict record or a batch DataFrame against an InputSchema.

    Explicitly separates missing columns (schema mismatch) from missing cell values.
    """
    if isinstance(data, dict):
        if allow_missing_keys_in_dict:
            mapped = {f.name: f.name for f in schema.fields}
            missing_req: list[str] = []
            missing_opt: list[str] = []
        else:
            mapped, missing_req, missing_opt = map_input_columns(schema, list(data.keys()))
        errors: list[InputValidationIssue] = []
        missing_cells = 0
        missing_by_col: dict[str, int] = {}
        for col in missing_req:
            errors.append(InputValidationIssue(
                field=col,
                code="missing_column",
                message=f"缺少必要欄位：{col}。",
            ))
        for field in schema.fields:
            if field.name not in mapped:
                continue
            src_key = mapped[field.name]
            val = data.get(src_key, "")
            is_miss, issue = _validate_single_value(field, val, row_number=None, strict_options=strict_options)
            if is_miss:
                missing_cells += 1
                missing_by_col[field.name] = missing_by_col.get(field.name, 0) + 1
            if issue is not None:
                errors.append(issue)
        return InputValidationResult(
            ok=len(errors) == 0,
            total_rows=1,
            missing_columns=tuple(missing_req),
            optional_missing_columns=tuple(missing_opt),
            mapped_columns=mapped,
            missing_value_cells=missing_cells,
            missing_value_columns=missing_by_col,
            errors=tuple(errors[:max_errors]),
        )

    if not isinstance(data, pd.DataFrame):
        raise ValueError("輸入資料必須是單筆欄位字典或資料表。")
    if data.columns.has_duplicates:
        return InputValidationResult(
            ok=False,
            total_rows=len(data),
            errors=(InputValidationIssue(field="", code="duplicate_columns", message="輸入資料含重複欄名。"),),
        )
    mapped, missing_req, missing_opt = map_input_columns(schema, list(data.columns))
    errors = [
        InputValidationIssue(field=col, code="missing_column", message=f"檔案缺少必要欄位：{col}。")
        for col in missing_req
    ]
    warnings: list[str] = []
    if missing_opt:
        warnings.append(f"檔案未提供 {len(missing_opt)} 個選填欄位，將以缺值處理。")
    if len(data) == 0:
        errors.append(InputValidationIssue(field="", code="empty_table", message="預測資料沒有資料列。"))
        return InputValidationResult(
            ok=False,
            total_rows=0,
            missing_columns=tuple(missing_req),
            optional_missing_columns=tuple(missing_opt),
            mapped_columns=mapped,
            errors=tuple(errors[:max_errors]),
            warnings=tuple(warnings),
        )

    missing_cells = 0
    missing_by_col: dict[str, int] = {}
    for field in schema.fields:
        src_col = mapped.get(field.name)
        if src_col is None:
            continue
        series = data[src_col]
        col_missing = 0
        for row_idx, val in enumerate(series.tolist(), start=1):
            is_miss, issue = _validate_single_value(field, val, row_number=row_idx, strict_options=strict_options)
            if is_miss:
                col_missing += 1
            if issue is not None and len(errors) < max_errors:
                errors.append(issue)
        if col_missing:
            missing_cells += col_missing
            missing_by_col[field.name] = col_missing

    return InputValidationResult(
        ok=len(errors) == 0,
        total_rows=len(data),
        missing_columns=tuple(missing_req),
        optional_missing_columns=tuple(missing_opt),
        mapped_columns=mapped,
        missing_value_cells=missing_cells,
        missing_value_columns=missing_by_col,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def align_dataframe_to_schema(schema: InputSchema, frame: pd.DataFrame) -> pd.DataFrame:
    """Align a raw DataFrame to the schema's canonical field names using exact/alias mapping."""
    mapped, missing_req, _ = map_input_columns(schema, list(frame.columns))
    if missing_req:
        raise ValueError("預測資料缺少模型欄位：" + "、".join(missing_req))
    aligned_cols: dict[str, Any] = {}
    for field in schema.fields:
        src = mapped.get(field.name)
        if src is not None:
            aligned_cols[field.name] = frame[src].values
        else:
            aligned_cols[field.name] = [""] * len(frame)
    return pd.DataFrame(aligned_cols, columns=list(schema.field_names))
