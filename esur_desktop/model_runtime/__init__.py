"""ESUR Workbench Unified Model Interface (model_runtime)."""

from __future__ import annotations

import os

_WORKER_MINIMAL = os.environ.get("ESUR_WORKER_MODE") == "1"

if not _WORKER_MINIMAL:
    from . import adapters  # noqa: F401 - registers built-in engines
from .base import ModelAdapter, ModelRuntimeError, PredictionCancelledError, ProgressCallback
from .loader import EngineRegistry, InvalidModelAdapter, build_adapter_for_bundle, inspect_bundle_manifest
if not _WORKER_MINIMAL:
    from .manager import ModelManager
    from .registry import UnifiedModelRegistry
from .result import (
    SCORE_TYPE_LABELS,
    BatchPredictionOutcome,
    PredictionExplanation,
    ScoreType,
    ShapGroup,
    ShapTerm,
    StageDecision,
    StageStatus,
    UnifiedPrediction,
    score_type_label,
)
from .runtime_registry import (
    MODEL_CONTEXTS_FILENAME,
    RESERVED_RUNTIME_IDS,
    TRUSTED_RUNTIMES_FILENAME,
    RuntimeRegistry,
    TrustedRuntime,
)
from .worker_client import ExternalWorkerClient, ExternalWorkerError
from .schema import (
    INTERFACE_VERSION,
    SUPPORTED_INTERFACE_VERSIONS,
    BundleFormat,
    ContextCheckResult,
    ContextStatus,
    EnvironmentReport,
    EnvironmentStatus,
    FieldSchema,
    FieldType,
    GpuCheckInfo,
    InputSchema,
    InputValidationIssue,
    InputValidationResult,
    ManifestValidationError,
    ModelCapabilities,
    ModelMetadata,
    ModelSource,
    ModelStatus,
    ModelType,
    PackageCheckItem,
    RuntimeRequirement,
    ValidationReport,
)
from .validation import (
    EXTERNAL_PROBE_TIMEOUT_SECONDS,
    FORBIDDEN_BUNDLE_EXTENSIONS,
    UNIFIED_MANIFEST_NAME,
    align_dataframe_to_schema,
    check_runtime_environment,
    detect_bundle_format,
    is_valid_python_executable_path,
    map_input_columns,
    merge_adapter_packages,
    scan_bundle_safety,
    sha256_file,
    validate_against_schema,
    validate_unified_manifest,
)

__all__ = [
    "INTERFACE_VERSION",
    "SUPPORTED_INTERFACE_VERSIONS",
    "UNIFIED_MANIFEST_NAME",
    "FORBIDDEN_BUNDLE_EXTENSIONS",
    "EXTERNAL_PROBE_TIMEOUT_SECONDS",
    "TRUSTED_RUNTIMES_FILENAME",
    "MODEL_CONTEXTS_FILENAME",
    "RESERVED_RUNTIME_IDS",
    "ExternalWorkerClient",
    "ExternalWorkerError",
    "SCORE_TYPE_LABELS",
    "BundleFormat",
    "FieldType",
    "ModelType",
    "ScoreType",
    "ModelStatus",
    "EnvironmentStatus",
    "ContextStatus",
    "StageStatus",
    "ModelSource",
    "ModelCapabilities",
    "RuntimeRequirement",
    "TrustedRuntime",
    "RuntimeRegistry",
    "FieldSchema",
    "InputSchema",
    "PackageCheckItem",
    "GpuCheckInfo",
    "ContextCheckResult",
    "ModelMetadata",
    "EnvironmentReport",
    "ValidationReport",
    "InputValidationIssue",
    "InputValidationResult",
    "ManifestValidationError",
    "StageDecision",
    "ShapTerm",
    "ShapGroup",
    "PredictionExplanation",
    "UnifiedPrediction",
    "BatchPredictionOutcome",
    "ModelAdapter",
    "ModelRuntimeError",
    "PredictionCancelledError",
    "ProgressCallback",
    "EngineRegistry",
    "InvalidModelAdapter",
    "UnifiedModelRegistry",
    "ModelManager",
    "build_adapter_for_bundle",
    "inspect_bundle_manifest",
    "detect_bundle_format",
    "validate_unified_manifest",
    "scan_bundle_safety",
    "sha256_file",
    "is_valid_python_executable_path",
    "check_runtime_environment",
    "map_input_columns",
    "merge_adapter_packages",
    "validate_against_schema",
    "align_dataframe_to_schema",
    "score_type_label",
]
