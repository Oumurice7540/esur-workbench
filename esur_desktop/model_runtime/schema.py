"""Typed schemas, strict manifest validators, lifecycle states, environment statuses, and metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from typing import Any, Literal


INTERFACE_VERSION = "1.0"
SUPPORTED_INTERFACE_VERSIONS: frozenset[str] = frozenset({"1.0"})


class ManifestValidationError(ValueError):
    """Raised when a model manifest or schema section contains invalid data types or conflicting aliases."""


def _strict_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) or math.isnan(right):
            return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_strict_equal(left[k], right[k]) for k in left)
    return left == right


def _resolve_alias(mapping: dict[str, Any], snake: str, camel: str) -> tuple[bool, Any]:
    has_snake = snake in mapping
    has_camel = camel in mapping
    if has_snake and has_camel:
        if not _strict_equal(mapping[snake], mapping[camel]):
            raise ManifestValidationError(f"模型設定格式錯誤：{snake} 與 {camel} 設定互相衝突。")
        return True, mapping[snake]
    if has_snake:
        return True, mapping[snake]
    if has_camel:
        return True, mapping[camel]
    return False, None


def _expect_bool(value: Any, path: str) -> bool:
    if type(value) is not bool:
        raise ManifestValidationError(f"模型設定格式錯誤：{path} 必須為布林值。")
    return value


def _expect_str(value: Any, path: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise ManifestValidationError(f"模型設定格式錯誤：{path} 必須為字串。")
    if not allow_empty and not value.strip():
        raise ManifestValidationError(f"模型設定格式錯誤：{path} 必須為非空白字串。")
    return value if allow_empty else value.strip()


def _expect_str_list(value: Any, path: str) -> tuple[str, ...]:
    if type(value) is not list:
        raise ManifestValidationError(f"模型設定格式錯誤：{path} 必須為字串陣列。")
    items: list[str] = []
    for idx, elem in enumerate(value):
        if type(elem) is not str:
            raise ManifestValidationError(f"模型設定格式錯誤：{path}[{idx}] 必須為字串。")
        stripped = elem.strip()
        if not stripped:
            raise ManifestValidationError(f"模型設定格式錯誤：{path} 不可包含空白字串。")
        items.append(stripped)
    return tuple(items)


def _expect_finite_number(
    value: Any,
    path: str,
    *,
    allow_none: bool = True,
    non_negative: bool = False,
) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ManifestValidationError(f"模型設定格式錯誤：{path} 不可為 null。")
    if type(value) not in (int, float):
        raise ManifestValidationError(f"模型設定格式錯誤：{path} 必須為有限數值。")
    if not math.isfinite(value):
        raise ManifestValidationError(f"模型設定格式錯誤：{path} 不可為 NaN 或 Infinity。")
    if non_negative and value < 0:
        raise ManifestValidationError(f"模型設定格式錯誤：{path} 不得小於 0。")
    return float(value)


class ModelStatus(str, Enum):
    """Explicit model runtime lifecycle and bundle health states."""

    NOT_LOADED = "not_loaded"
    ENV_NOT_READY = "env_not_ready"
    LOADING = "loading"
    READY = "ready"
    PREDICTING = "predicting"
    LOAD_FAILED = "load_failed"
    UNLOADED = "unloaded"
    MISSING_FILES = "missing_files"
    VERSION_INCOMPATIBLE = "version_incompatible"
    VALIDATION_FAILED = "validation_failed"

    @property
    def label(self) -> str:
        return _STATUS_LABELS[self]

    @property
    def usable(self) -> bool:
        return self in (
            ModelStatus.NOT_LOADED,
            ModelStatus.READY,
            ModelStatus.PREDICTING,
            ModelStatus.UNLOADED,
        )


_STATUS_LABELS: dict[ModelStatus, str] = {
    ModelStatus.NOT_LOADED: "尚未載入",
    ModelStatus.ENV_NOT_READY: "環境未就緒",
    ModelStatus.LOADING: "載入中",
    ModelStatus.READY: "可使用",
    ModelStatus.PREDICTING: "預測中",
    ModelStatus.LOAD_FAILED: "載入失敗",
    ModelStatus.UNLOADED: "已卸載",
    ModelStatus.MISSING_FILES: "缺少必要檔案",
    ModelStatus.VERSION_INCOMPATIBLE: "版本不相容",
    ModelStatus.VALIDATION_FAILED: "模型驗證失敗",
}


class EnvironmentStatus(str, Enum):
    """Granular, extensible execution-environment verification statuses."""

    READY = "ready"
    MISSING_RUNTIME = "missing_runtime"
    INVALID_RUNTIME = "invalid_runtime"
    UNSUPPORTED_RUNTIME = "unsupported_runtime"
    MISSING_PACKAGE = "missing_package"
    VERSION_MISMATCH = "version_mismatch"
    INVALID_REQUIREMENT = "invalid_requirement"
    GPU_UNAVAILABLE = "gpu_unavailable"
    INSUFFICIENT_GPU_MEMORY = "insufficient_gpu_memory"
    GPU_UNVERIFIABLE = "gpu_unverifiable"
    UNSUPPORTED_DEVICE = "unsupported_device"
    CONTEXT_MISSING = "context_missing"
    CONTEXT_INVALID = "context_invalid"
    CONTEXT_UNVERIFIED = "context_unverified"
    CHECK_FAILED = "check_failed"

    @property
    def label(self) -> str:
        return _ENV_STATUS_LABELS[self]


_ENV_STATUS_LABELS: dict[EnvironmentStatus, str] = {
    EnvironmentStatus.READY: "執行環境就緒",
    EnvironmentStatus.MISSING_RUNTIME: "找不到指定 Python 環境",
    EnvironmentStatus.INVALID_RUNTIME: "Python 執行環境無效",
    EnvironmentStatus.UNSUPPORTED_RUNTIME: "目前版本尚未支援此執行環境",
    EnvironmentStatus.MISSING_PACKAGE: "缺少必要套件",
    EnvironmentStatus.VERSION_MISMATCH: "套件版本不相容",
    EnvironmentStatus.INVALID_REQUIREMENT: "套件需求格式錯誤",
    EnvironmentStatus.GPU_UNAVAILABLE: "GPU 無法使用",
    EnvironmentStatus.INSUFFICIENT_GPU_MEMORY: "GPU 記憶體不足",
    EnvironmentStatus.GPU_UNVERIFIABLE: "無法確認 GPU 狀態",
    EnvironmentStatus.UNSUPPORTED_DEVICE: "執行裝置不支援",
    EnvironmentStatus.CONTEXT_MISSING: "缺少必要推論資料",
    EnvironmentStatus.CONTEXT_INVALID: "推論上下文不相容",
    EnvironmentStatus.CONTEXT_UNVERIFIED: "推論上下文尚未完成驗證",
    EnvironmentStatus.CHECK_FAILED: "環境檢查失敗",
}


class ContextStatus(str, Enum):
    """Verification state for models that require extra inference context."""

    NOT_REQUIRED = "not_required"
    READY = "ready"
    MISSING = "missing"
    INVALID = "invalid"
    UNVERIFIED = "unverified"

    @property
    def label(self) -> str:
        return _CONTEXT_STATUS_LABELS[self]


_CONTEXT_STATUS_LABELS: dict[ContextStatus, str] = {
    ContextStatus.NOT_REQUIRED: "不需要推論上下文",
    ContextStatus.READY: "推論上下文已就緒",
    ContextStatus.MISSING: "缺少必要推論資料",
    ContextStatus.INVALID: "推論上下文不相容",
    ContextStatus.UNVERIFIED: "推論上下文尚未完成驗證",
}


class ModelSource(str, Enum):
    """Origin of an installed model."""

    MANUAL_TRAINING = "manual_training"
    AUTONOMOUS_TRAINING = "autonomous_training"
    IMPORTED = "imported"
    BUILTIN = "builtin"

    @property
    def label(self) -> str:
        return _SOURCE_LABELS[self]


_SOURCE_LABELS: dict[ModelSource, str] = {
    ModelSource.MANUAL_TRAINING: "手動訓練",
    ModelSource.AUTONOMOUS_TRAINING: "AI 自主訓練",
    ModelSource.IMPORTED: "外部匯入",
    ModelSource.BUILTIN: "系統內建",
}


BundleFormat = Literal["unified_v1", "legacy_tabular", "legacy_k4", "builtin_demo", "unknown"]
FieldType = Literal["numeric", "categorical", "binary", "mixed", "text"]
ModelType = Literal["single", "ensemble", "routed", "composite"]
VALID_FIELD_TYPES: frozenset[str] = frozenset({"numeric", "categorical", "binary", "mixed", "text"})
VALID_EXPLANATION_KINDS: frozenset[str] = frozenset({"none", "decision", "shap"})
VALID_MODEL_TYPES: frozenset[str] = frozenset({"single", "ensemble", "routed", "composite"})


@dataclass(frozen=True)
class ModelCapabilities:
    """Declares what operations and outputs a model adapter genuinely supports."""

    single_prediction: bool = True
    batch_prediction: bool = True
    probability: bool = True
    explanation: bool = False
    explanation_kind: Literal["none", "decision", "shap"] = "none"
    routing: bool = False
    ensemble: bool = False
    multiple_thresholds: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "singlePrediction": self.single_prediction,
            "batchPrediction": self.batch_prediction,
            "probability": self.probability,
            "explanation": self.explanation,
            "explanationKind": self.explanation_kind,
            "routing": self.routing,
            "ensemble": self.ensemble,
            "multipleThresholds": self.multiple_thresholds,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ModelCapabilities":
        if raw is None:
            return cls()
        if type(raw) is not dict:
            raise ManifestValidationError("模型設定格式錯誤：capabilities 必須為 JSON 物件。")

        has_single, val_single = _resolve_alias(raw, "single_prediction", "singlePrediction")
        has_batch, val_batch = _resolve_alias(raw, "batch_prediction", "batchPrediction")
        has_multi, val_multi = _resolve_alias(raw, "multiple_thresholds", "multipleThresholds")
        has_kind, val_kind = _resolve_alias(raw, "explanation_kind", "explanationKind")

        single_prediction = _expect_bool(val_single, "capabilities.single_prediction") if has_single else True
        batch_prediction = _expect_bool(val_batch, "capabilities.batch_prediction") if has_batch else True
        probability = _expect_bool(raw["probability"], "capabilities.probability") if "probability" in raw else True
        explanation = _expect_bool(raw["explanation"], "capabilities.explanation") if "explanation" in raw else False
        routing = _expect_bool(raw["routing"], "capabilities.routing") if "routing" in raw else False
        ensemble = _expect_bool(raw["ensemble"], "capabilities.ensemble") if "ensemble" in raw else False
        multiple_thresholds = _expect_bool(val_multi, "capabilities.multiple_thresholds") if has_multi else False

        if has_kind:
            kind_str = _expect_str(val_kind, "capabilities.explanation_kind")
            if kind_str not in VALID_EXPLANATION_KINDS:
                raise ManifestValidationError(
                    f"模型設定格式錯誤：capabilities.explanation_kind 僅支援 none、decision 或 shap（收到：{kind_str}）。"
                )
            explanation_kind: Literal["none", "decision", "shap"] = kind_str  # type: ignore[assignment]
        else:
            explanation_kind = "decision" if explanation else "none"

        return cls(
            single_prediction=single_prediction,
            batch_prediction=batch_prediction,
            probability=probability,
            explanation=explanation,
            explanation_kind=explanation_kind,
            routing=routing,
            ensemble=ensemble,
            multiple_thresholds=multiple_thresholds,
        )


@dataclass(frozen=True)
class RuntimeRequirement:
    """Execution environment, hardware, and external context requirements for a model.

    Strict type validation: no silent fallback or unsafe coercion is performed when parsing
    manifests. Security note: supplying `external_python` in a model manifest is rejected.
    """

    runtime_id: str = "default"
    gpu_required: bool = False
    min_gpu_memory_gb: float | None = None
    gpu_frameworks: tuple[str, ...] = ()
    allow_cpu_fallback: bool = False
    python_packages: tuple[str, ...] = ()
    context_required: bool = False
    external_python: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtimeId": self.runtime_id,
            "gpuRequired": self.gpu_required,
            "minGpuMemoryGb": self.min_gpu_memory_gb,
            "gpuFrameworks": list(self.gpu_frameworks),
            "allowCpuFallback": self.allow_cpu_fallback,
            "pythonPackages": list(self.python_packages),
            "contextRequired": self.context_required,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "RuntimeRequirement":
        if raw is None:
            return cls()
        if type(raw) is not dict:
            raise ManifestValidationError("模型設定格式錯誤：runtime 必須為 JSON 物件。")

        has_rid, val_rid = _resolve_alias(raw, "runtime_id", "runtimeId")
        has_gpu, val_gpu = _resolve_alias(raw, "gpu_required", "gpuRequired")
        has_vram, val_vram = _resolve_alias(raw, "min_gpu_memory_gb", "minGpuMemoryGb")
        has_fws, val_fws = _resolve_alias(raw, "gpu_frameworks", "gpuFrameworks")
        has_fb, val_fb = _resolve_alias(raw, "allow_cpu_fallback", "allowCpuFallback")
        has_pkgs, val_pkgs = _resolve_alias(raw, "python_packages", "pythonPackages")
        has_ctx, val_ctx = _resolve_alias(raw, "context_required", "contextRequired")
        has_ext, val_ext = _resolve_alias(raw, "external_python", "externalPython")

        runtime_id = _expect_str(val_rid, "runtime.runtime_id") if has_rid else "default"
        gpu_required = _expect_bool(val_gpu, "runtime.gpu_required") if has_gpu else False
        min_gpu_memory_gb = (
            _expect_finite_number(val_vram, "runtime.min_gpu_memory_gb", allow_none=True, non_negative=True)
            if has_vram
            else None
        )
        gpu_frameworks = (
            tuple(item.lower() for item in _expect_str_list(val_fws, "runtime.gpu_frameworks"))
            if has_fws
            else ()
        )
        allow_cpu_fallback = _expect_bool(val_fb, "runtime.allow_cpu_fallback") if has_fb else False
        python_packages = (
            _expect_str_list(val_pkgs, "runtime.python_packages")
            if has_pkgs
            else ()
        )
        context_required = _expect_bool(val_ctx, "runtime.context_required") if has_ctx else False
        if has_ext and val_ext is not None:
            external_python: str | None = _expect_str(val_ext, "runtime.external_python")
        else:
            external_python = None
        notes = _expect_str(raw["notes"], "runtime.notes", allow_empty=True) if "notes" in raw else ""

        return cls(
            runtime_id=runtime_id,
            gpu_required=gpu_required,
            min_gpu_memory_gb=min_gpu_memory_gb,
            gpu_frameworks=gpu_frameworks,
            allow_cpu_fallback=allow_cpu_fallback,
            python_packages=python_packages,
            context_required=context_required,
            external_python=external_python,
            notes=notes,
        )


@dataclass(frozen=True)
class FieldSchema:
    """Standardized description of a single model input field."""

    name: str
    display_name: str = ""
    type: FieldType = "numeric"
    unit: str = ""
    required: bool = True
    allow_missing: bool = True
    options: tuple[str, ...] = ()
    min_value: float | None = None
    max_value: float | None = None
    description: str = ""
    aliases: tuple[str, ...] = ()
    role: str = "feature"
    group: str = ""

    def __post_init__(self) -> None:
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "displayName": self.display_name,
            "type": self.type,
            "unit": self.unit,
            "required": self.required,
            "allowMissing": self.allow_missing,
            "role": self.role,
        }
        if self.options:
            payload["options"] = list(self.options)
        if self.min_value is not None:
            payload["minValue"] = self.min_value
        if self.max_value is not None:
            payload["maxValue"] = self.max_value
        if self.description:
            payload["description"] = self.description
        if self.aliases:
            payload["aliases"] = list(self.aliases)
        if self.group:
            payload["group"] = self.group
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FieldSchema":
        if type(raw) is not dict:
            raise ManifestValidationError("模型設定格式錯誤：input_schema.fields 的每個項目必須為 JSON 物件。")
        if "name" not in raw:
            raise ManifestValidationError("模型設定格式錯誤：input_schema.fields 缺少欄位 name。")
        name = _expect_str(raw["name"], "input_schema.field.name")
        raw_type = _expect_str(raw["type"], f"input_schema.{name}.type").lower() if "type" in raw else "numeric"
        if raw_type not in VALID_FIELD_TYPES:
            raise ManifestValidationError(
                f"模型設定格式錯誤：欄位 {name} 的 type 無效（收到：{raw_type}）。"
            )
        has_dn, val_dn = _resolve_alias(raw, "display_name", "displayName")
        display_name = _expect_str(val_dn, f"input_schema.{name}.display_name", allow_empty=True) if has_dn else name
        has_am, val_am = _resolve_alias(raw, "allow_missing", "allowMissing")
        required = _expect_bool(raw["required"], f"input_schema.{name}.required") if "required" in raw else True
        allow_missing = _expect_bool(val_am, f"input_schema.{name}.allow_missing") if has_am else True
        options = _expect_str_list(raw["options"], f"input_schema.{name}.options") if "options" in raw and raw["options"] is not None else ()
        aliases = _expect_str_list(raw["aliases"], f"input_schema.{name}.aliases") if "aliases" in raw and raw["aliases"] is not None else ()
        has_min, val_min = _resolve_alias(raw, "min_value", "minValue")
        has_max, val_max = _resolve_alias(raw, "max_value", "maxValue")
        min_v = _expect_finite_number(val_min, f"input_schema.{name}.min_value", allow_none=True) if has_min else None
        max_v = _expect_finite_number(val_max, f"input_schema.{name}.max_value", allow_none=True) if has_max else None
        unit = _expect_str(raw["unit"], f"input_schema.{name}.unit", allow_empty=True) if "unit" in raw else ""
        description = _expect_str(raw["description"], f"input_schema.{name}.description", allow_empty=True) if "description" in raw else ""
        role = _expect_str(raw["role"], f"input_schema.{name}.role") if "role" in raw else "feature"
        group = _expect_str(raw["group"], f"input_schema.{name}.group", allow_empty=True) if "group" in raw else ""
        return cls(
            name=name,
            display_name=display_name or name,
            type=raw_type,  # type: ignore[arg-type]
            unit=unit,
            required=required,
            allow_missing=allow_missing,
            options=options,
            min_value=min_v,
            max_value=max_v,
            description=description,
            aliases=aliases,
            role=role,
            group=group,
        )


@dataclass(frozen=True)
class InputSchema:
    """Standardized input specification for a model."""

    fields: tuple[FieldSchema, ...]
    schema_version: str = "1.0"
    uses_legacy_k4_form: bool = False

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    def by_name(self) -> dict[str, FieldSchema]:
        return {f.name: f for f in self.fields}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "usesLegacyK4Form": self.uses_legacy_k4_form,
            "fields": [item.to_dict() for item in self.fields],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "InputSchema":
        if type(raw) is not dict:
            raise ManifestValidationError("模型設定格式錯誤：input_schema 必須為 JSON 物件。")
        raw_fields = raw.get("fields")
        if type(raw_fields) is not list or not raw_fields:
            raise ManifestValidationError("模型設定格式錯誤：input_schema.fields 必須為非空陣列。")
        has_sv, val_sv = _resolve_alias(raw, "schema_version", "schemaVersion")
        has_k4, val_k4 = _resolve_alias(raw, "uses_legacy_k4_form", "usesLegacyK4Form")
        schema_version = _expect_str(val_sv, "input_schema.schema_version") if has_sv else "1.0"
        uses_legacy = _expect_bool(val_k4, "input_schema.uses_legacy_k4_form") if has_k4 else False
        return cls(
            fields=tuple(FieldSchema.from_dict(item) for item in raw_fields),
            schema_version=schema_version,
            uses_legacy_k4_form=uses_legacy,
        )


@dataclass(frozen=True)
class PackageCheckItem:
    """Detailed verification result for a single Python package requirement."""

    spec: str
    name: str
    installed_version: str | None
    status: EnvironmentStatus
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "name": self.name,
            "installedVersion": self.installed_version,
            "status": self.status.value,
            "statusLabel": self.status.label,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class GpuCheckInfo:
    """Structured GPU hardware, memory, and framework capability check."""

    present: bool = False
    available: bool = False
    name: str = ""
    total_memory_gb: float | None = None
    free_memory_gb: float | None = None
    required: bool = False
    min_memory_gb: float | None = None
    allow_cpu_fallback: bool = False
    framework_support: dict[str, bool] = field(default_factory=dict)
    status: EnvironmentStatus = EnvironmentStatus.READY
    reason: str = ""
    adapter_gpu_supported: bool = False
    effective_device: str = "cpu"
    cpu_fallback_used: bool = False
    cpu_fallback_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "available": self.available,
            "name": self.name,
            "totalMemoryGb": round(self.total_memory_gb, 2) if self.total_memory_gb is not None else None,
            "freeMemoryGb": round(self.free_memory_gb, 2) if self.free_memory_gb is not None else None,
            "required": self.required,
            "minMemoryGb": self.min_memory_gb,
            "allowCpuFallback": self.allow_cpu_fallback,
            "frameworkSupport": dict(self.framework_support),
            "status": self.status.value,
            "statusLabel": self.status.label,
            "reason": self.reason,
            "adapterGpuSupported": self.adapter_gpu_supported,
            "effectiveDevice": self.effective_device,
            "cpuFallbackUsed": self.cpu_fallback_used,
            "cpuFallbackReason": self.cpu_fallback_reason,
        }


@dataclass(frozen=True)
class ContextCheckResult:
    """Verification result for extra inference context required by a model adapter."""

    status: ContextStatus
    ready: bool
    detail: str = ""
    required_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "statusLabel": self.status.label,
            "ready": self.ready,
            "detail": self.detail,
            "requiredKeys": list(self.required_keys),
        }


@dataclass(frozen=True)
class EnvironmentReport:
    """Result of checking whether the target execution environment satisfies a model's requirements.

    Explicitly separates `environment_compatible` (interpreter/packages/GPU/context probe)
    from `execution_supported` (whether Workbench implements an executor for this runtime_id).
    """

    ready: bool
    status: EnvironmentStatus = EnvironmentStatus.READY
    runtime_id: str = "default"
    environment_compatible: bool = True
    execution_supported: bool = True
    python_version: str = ""
    python_executable: str = ""
    gpu_required: bool = False
    gpu_available: bool = False
    gpu_reason: str = ""
    effective_device: str = "cpu"
    gpu: GpuCheckInfo | None = None
    packages: tuple[PackageCheckItem, ...] = ()
    missing_packages: tuple[str, ...] = ()
    context: ContextCheckResult | None = None
    issues: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ready": self.ready,
            "status": self.status.value,
            "statusLabel": self.status.label,
            "runtimeId": self.runtime_id,
            "environmentCompatible": self.environment_compatible,
            "executionSupported": self.execution_supported,
            "pythonVersion": self.python_version,
            "gpuRequired": self.gpu_required,
            "gpuAvailable": self.gpu_available,
            "gpuReason": self.gpu_reason,
            "effectiveDevice": self.effective_device,
            "missingPackages": list(self.missing_packages),
            "packages": [item.to_dict() for item in self.packages],
            "issues": list(self.issues),
            "warnings": list(self.warnings),
        }
        if self.gpu is not None:
            payload["gpu"] = self.gpu.to_dict()
        if self.context is not None:
            payload["context"] = self.context.to_dict()
        return payload


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a model bundle's completeness, version compatibility, and integrity."""

    valid: bool
    status: ModelStatus
    bundle_format: BundleFormat
    interface_version: str = INTERFACE_VERSION
    missing_files: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    verified_hashes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "status": self.status.value,
            "statusLabel": self.status.label,
            "bundleFormat": self.bundle_format,
            "interfaceVersion": self.interface_version,
            "missingFiles": list(self.missing_files),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "verifiedHashes": self.verified_hashes,
        }


@dataclass(frozen=True)
class InputValidationIssue:
    """A single validation error or warning for an input record or batch table."""

    field: str
    code: str
    message: str
    row: int | None = None
    value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "field": self.field,
            "code": self.code,
            "message": self.message,
        }
        if self.row is not None:
            payload["row"] = self.row
        if self.value is not None:
            payload["value"] = self.value
        return payload


@dataclass(frozen=True)
class InputValidationResult:
    """Structured result of checking single-row or batch tabular inputs against an InputSchema."""

    ok: bool
    total_rows: int = 0
    missing_columns: tuple[str, ...] = ()
    optional_missing_columns: tuple[str, ...] = ()
    mapped_columns: dict[str, str] = field(default_factory=dict)
    missing_value_cells: int = 0
    missing_value_columns: dict[str, int] = field(default_factory=dict)
    errors: tuple[InputValidationIssue, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "totalRows": self.total_rows,
            "missingColumns": list(self.missing_columns),
            "optionalMissingColumns": list(self.optional_missing_columns),
            "mappedColumns": dict(self.mapped_columns),
            "missingValueCells": self.missing_value_cells,
            "missingValueColumns": dict(self.missing_value_columns),
            "errors": [item.to_dict() for item in self.errors],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ModelMetadata:
    """Unified descriptive metadata for any model installed in ESUR Workbench."""

    model_id: str
    name: str
    version: str
    source: ModelSource
    model_type: ModelType
    engine: str
    bundle_format: BundleFormat
    task: str = "binary_classification"
    target_name: str = ""
    target_description: str = ""
    created_at: str = ""
    feature_count: int = 0
    threshold: float | None = None
    thresholds: dict[str, float] = field(default_factory=dict)
    protocol: str = ""
    f1: float | None = None
    ap: float | None = None
    precision: float | None = None
    recall: float | None = None
    metrics: dict[str, Any] | None = None
    is_default: bool = False
    demo: bool = False
    deletable: bool = True
    interface_version: str = INTERFACE_VERSION
    bundle_path: str = ""
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)
    runtime: RuntimeRequirement = field(default_factory=RuntimeRequirement)
    inference_structure: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source"] = self.source.value
        data["sourceLabel"] = self.source.label
        data["capabilities"] = self.capabilities.to_dict()
        data["runtime"] = self.runtime.to_dict()
        return data
