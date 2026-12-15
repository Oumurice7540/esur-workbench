"""Engine registration and bundle loader for ESUR Workbench Unified Model Interface."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable

import pandas as pd

from .base import ModelAdapter, ModelRuntimeError
from .result import BatchPredictionOutcome, UnifiedPrediction
from .schema import (
    INTERFACE_VERSION,
    BundleFormat,
    EnvironmentReport,
    EnvironmentStatus,
    InputSchema,
    InputValidationResult,
    ModelCapabilities,
    ModelMetadata,
    ModelSource,
    ModelStatus,
    RuntimeRequirement,
    ValidationReport,
)
from .validation import (
    UNIFIED_MANIFEST_NAME,
    detect_bundle_format,
    read_json_object,
    validate_unified_manifest,
)


AdapterFactory = Callable[..., ModelAdapter]


class EngineRegistry:
    """Central registry mapping engine identifiers to ModelAdapter factories."""

    _engines: dict[str, AdapterFactory] = {}
    _lock = threading.RLock()

    @classmethod
    def register(cls, engine: str, factory: AdapterFactory) -> None:
        key = str(engine).strip()
        if not key:
            raise ValueError("模型引擎名稱不可為空。")
        with cls._lock:
            cls._engines[key] = factory

    @classmethod
    def unregister(cls, engine: str) -> None:
        with cls._lock:
            cls._engines.pop(str(engine).strip(), None)

    @classmethod
    def get(cls, engine: str) -> AdapterFactory | None:
        with cls._lock:
            return cls._engines.get(str(engine).strip())

    @classmethod
    def list_engines(cls) -> tuple[str, ...]:
        with cls._lock:
            return tuple(sorted(cls._engines.keys()))


class InvalidModelAdapter(ModelAdapter):
    """Represents a discovered model bundle that failed validation, version, or engine checks."""

    engine_name = "invalid"

    def __init__(
        self,
        model_id: str,
        bundle_root: Path,
        *,
        name: str,
        source: ModelSource,
        validation: ValidationReport,
        version: str = "未知",
        engine: str = "unknown",
        protocol: str = "",
        deletable: bool = True,
    ) -> None:
        super().__init__()
        self._model_id = model_id
        self._bundle_root = bundle_root
        self._name = name
        self._source = source
        self._validation = validation
        self._version = version
        self._engine = engine
        self._protocol = protocol
        self._deletable = deletable
        self._set_status(validation.status, "；".join(validation.errors) or validation.status.label)

    def get_model_info(self) -> ModelMetadata:
        return ModelMetadata(
            model_id=self._model_id,
            name=self._name,
            version=self._version,
            source=self._source,
            model_type="single",
            engine=self._engine,
            bundle_format=self._validation.bundle_format,
            protocol=self._protocol or self._validation.status.label,
            deletable=self._deletable,
            interface_version=self._validation.interface_version,
            bundle_path=str(self._bundle_root),
            capabilities=self.get_capabilities(),
            runtime=RuntimeRequirement(),
        )

    def get_input_schema(self) -> InputSchema:
        return InputSchema(fields=())

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            single_prediction=False,
            batch_prediction=False,
            probability=False,
            explanation=False,
        )

    def check_environment(self) -> EnvironmentReport:
        return EnvironmentReport(
            ready=False,
            status=EnvironmentStatus.CHECK_FAILED,
            issues=self._validation.errors or (self._validation.status.label,),
        )

    def validate_bundle(self) -> ValidationReport:
        return self._validation

    def load_model(self) -> None:
        raise ModelRuntimeError("；".join(self._validation.errors) or self._validation.status.label)

    def validate_input(self, data: dict[str, Any] | pd.DataFrame, *, strict: bool = False) -> InputValidationResult:
        raise ModelRuntimeError("；".join(self._validation.errors) or self._validation.status.label)

    def predict(
        self,
        record: dict[str, Any],
        *,
        row_id: int | str = 0,
        include_explanation: bool = True,
        context: dict[str, Any] | None = None,
    ) -> UnifiedPrediction:
        raise ModelRuntimeError("；".join(self._validation.errors) or self._validation.status.label)

    def predict_batch(
        self,
        frame: pd.DataFrame,
        *,
        start_row_id: int = 1,
        on_progress=None,
        cancel_event=None,
        context: dict[str, Any] | None = None,
    ) -> BatchPredictionOutcome:
        raise ModelRuntimeError("；".join(self._validation.errors) or self._validation.status.label)

    def unload_model(self) -> None:
        pass


def build_adapter_for_bundle(
    model_id: str,
    directory: Path,
    *,
    source: ModelSource,
    is_default: bool = False,
    extra_meta: dict[str, Any] | None = None,
    deletable: bool = True,
) -> ModelAdapter:
    """Detect bundle format and construct the registered ModelAdapter (or InvalidModelAdapter on failure)."""
    bundle_format, effective_root = detect_bundle_format(directory)
    fallback_name = str((extra_meta or {}).get("name") or directory.name or model_id)

    if bundle_format == "unified_v1":
        validation, manifest = validate_unified_manifest(effective_root)
        name = str((manifest or {}).get("name") or fallback_name)
        version = str((manifest or {}).get("version") or "1.0.0")
        engine = str((manifest or {}).get("engine") or "unknown")
        if not validation.valid or manifest is None:
            return InvalidModelAdapter(
                model_id,
                effective_root,
                name=name,
                source=source,
                validation=validation,
                version=version,
                engine=engine,
                deletable=deletable,
            )
        factory = EngineRegistry.get(engine)
        if factory is None:
            bad = ValidationReport(
                valid=False,
                status=ModelStatus.VERSION_INCOMPATIBLE,
                bundle_format="unified_v1",
                interface_version=str(manifest.get("interface_version", INTERFACE_VERSION)),
                errors=(f"尚未註冊模型引擎「{engine}」，請安裝對應的模型適配器。",),
            )
            return InvalidModelAdapter(
                model_id,
                effective_root,
                name=name,
                source=source,
                validation=bad,
                version=version,
                engine=engine,
                deletable=deletable,
            )
        return factory(
            model_id=model_id,
            bundle_root=effective_root,
            source=source,
            bundle_format="unified_v1",
            manifest=manifest,
            is_default=is_default,
            extra_meta=extra_meta,
            deletable=deletable,
        )

    if bundle_format == "legacy_tabular":
        factory = EngineRegistry.get("tabular_bundle")
        if factory is None:
            raise ModelRuntimeError("缺少一般表格模型適配器（tabular_bundle）。")
        return factory(
            model_id=model_id,
            bundle_root=effective_root,
            source=source,
            bundle_format="legacy_tabular",
            manifest=None,
            is_default=is_default,
            extra_meta=extra_meta,
            deletable=deletable,
        )

    if bundle_format == "legacy_k4":
        factory = EngineRegistry.get("k4_catboost")
        if factory is None:
            raise ModelRuntimeError("缺少 K4 模型適配器（k4_catboost）。")
        return factory(
            model_id=model_id,
            bundle_root=effective_root,
            source=source,
            bundle_format="legacy_k4",
            manifest=None,
            is_default=is_default,
            extra_meta=extra_meta,
            deletable=deletable,
        )

    missing_report = ValidationReport(
        valid=False,
        status=ModelStatus.MISSING_FILES,
        bundle_format="unknown",
        missing_files=(UNIFIED_MANIFEST_NAME,),
        errors=("資料夾缺少可辨識的模型套件清單（model_manifest.json、bundle.json 或 K4 manifest.json）。",),
    )
    return InvalidModelAdapter(
        model_id,
        directory,
        name=fallback_name,
        source=source,
        validation=missing_report,
        deletable=deletable,
    )


def inspect_bundle_manifest(directory: Path) -> tuple[BundleFormat, Path, dict[str, Any] | None]:
    """Quick helper returning (format, effective_root, parsed_manifest_or_none)."""
    fmt, root = detect_bundle_format(directory)
    if fmt == "unified_v1":
        return fmt, root, read_json_object(root / UNIFIED_MANIFEST_NAME)
    if fmt == "legacy_tabular":
        return fmt, root, read_json_object(root / "bundle.json")
    if fmt == "legacy_k4":
        return fmt, root, read_json_object(root / "manifest.json")
    return "unknown", directory, None
