"""Abstract base class and lifecycle state machine for all ESUR Workbench Model Adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
import threading
from typing import Any, Callable

import pandas as pd

from .result import BatchPredictionOutcome, PredictionExplanation, UnifiedPrediction
from .runtime_registry import RuntimeRegistry
from .schema import (
    ContextCheckResult,
    ContextStatus,
    EnvironmentReport,
    InputSchema,
    InputValidationResult,
    ModelCapabilities,
    ModelMetadata,
    ModelStatus,
    ValidationReport,
)


ProgressCallback = Callable[[int, int], None]


class ModelRuntimeError(ValueError):
    """Domain error with a clear Traditional Chinese message for model lifecycle or inference failures."""


class PredictionCancelledError(ModelRuntimeError):
    """Raised when an in-flight batch prediction is cancelled by the user or model switch."""


class ModelAdapter(ABC):
    """Unified interface that every model engine adapter must implement."""

    engine_name: str = ""
    supports_cpu_fallback: bool = False
    supports_gpu_switching: bool = False

    def __init__(self) -> None:
        self._status: ModelStatus = ModelStatus.NOT_LOADED
        self._last_error: str = ""
        self._last_env_report: EnvironmentReport | None = None
        self._lock = threading.RLock()
        self._managed_call = False
        self._verified = None
        self.validation_hits = 0

    @property
    def status(self) -> ModelStatus:
        return self._status

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def is_loaded(self) -> bool:
        return self._status in (ModelStatus.READY, ModelStatus.PREDICTING)

    def _set_status(self, status: ModelStatus, error: str = "") -> None:
        self._status = status
        self._last_error = error
        if status in (ModelStatus.UNLOADED, ModelStatus.ENV_NOT_READY, ModelStatus.LOAD_FAILED):
            self._last_env_report = None

    def resolve_execution_device(self) -> tuple[str, tuple[str, ...]]:
        """Resolve and strictly enforce the active execution device ('cpu' or 'gpu') and any downgrade warnings."""
        env = self._last_env_report or self.check_environment()
        runtime_req = self.get_model_info().runtime
        if not env.ready or not env.execution_supported or env.effective_device == "unsupported":
            message = "；".join(env.issues) or env.status.label
            raise ModelRuntimeError(message)
        if runtime_req.gpu_required:
            if env.effective_device == "gpu" and not self.supports_gpu_switching:
                raise ModelRuntimeError("此模型要求 GPU 推論，但目前適配器尚未支援主動 CPU／GPU 推論裝置切換。")
            if env.effective_device == "cpu" and not (runtime_req.allow_cpu_fallback and self.supports_cpu_fallback):
                raise ModelRuntimeError("此模型要求 GPU 且禁止 CPU 降級，無法以 CPU 執行推論。")
            return env.effective_device, tuple(env.warnings)
        return "cpu", ()

    @abstractmethod
    def get_model_info(self) -> ModelMetadata:
        """Return descriptive metadata for this model."""

    @abstractmethod
    def get_input_schema(self) -> InputSchema:
        """Return the standardized input field schema for this model."""

    @abstractmethod
    def get_capabilities(self) -> ModelCapabilities:
        """Return the capabilities genuinely supported by this model."""

    def check_context(self, context: dict[str, Any] | None = None) -> ContextCheckResult:
        """Verify extra inference context when `runtime.context_required` is True.

        Subclasses requiring extra context (reference tables, fitted stats, indices)
        must override this method and explicitly return READY / MISSING / INVALID.
        """
        meta = self.get_model_info()
        if not meta.runtime.context_required:
            return ContextCheckResult(
                status=ContextStatus.NOT_REQUIRED,
                ready=True,
                detail="此模型不需要額外推論上下文。",
            )
        return ContextCheckResult(
            status=ContextStatus.UNVERIFIED,
            ready=False,
            detail="此模型需要額外推論上下文，但適配器尚未完成上下文驗證。",
        )

    @abstractmethod
    def check_environment(self) -> EnvironmentReport:
        """Check whether the current Python/hardware/context runtime can execute this model."""

    @abstractmethod
    def validate_bundle(self) -> ValidationReport:
        """Verify bundle files, interface version, and file integrity hashes."""

    @abstractmethod
    def load_model(self) -> None:
        """Load model weights and preprocessing artifacts into memory."""

    @abstractmethod
    def validate_input(
        self,
        data: dict[str, Any] | pd.DataFrame,
        *,
        strict: bool = False,
    ) -> InputValidationResult:
        """Validate a single record dict or tabular DataFrame against the model's InputSchema."""

    @abstractmethod
    def predict(
        self,
        record: dict[str, Any],
        *,
        row_id: int | str = 0,
        include_explanation: bool = True,
        context: dict[str, Any] | None = None,
    ) -> UnifiedPrediction:
        """Run single-record prediction and return a UnifiedPrediction."""

    @abstractmethod
    def predict_batch(
        self,
        frame: pd.DataFrame,
        *,
        start_row_id: int = 1,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        context: dict[str, Any] | None = None,
    ) -> BatchPredictionOutcome:
        """Run batch prediction on a DataFrame, preserving row order."""

    def explain(
        self,
        record: dict[str, Any],
        *,
        prediction: UnifiedPrediction | None = None,
        context: dict[str, Any] | None = None,
    ) -> PredictionExplanation | None:
        """Return an explanation if supported by this model; otherwise None."""
        if prediction is not None and prediction.explanation is not None:
            return prediction.explanation
        if not self.get_capabilities().explanation:
            return None
        result = self.predict(record, include_explanation=True, context=context)
        return result.explanation

    @abstractmethod
    def unload_model(self) -> None:
        """Release loaded weights and runtime resources."""

    def _environment_for_load(self):
        return self.check_environment()

    def ensure_loaded(self, *, context: dict[str, Any] | None = None) -> None:
        """Verify execution capability + bundle + environment + context and load on demand.

        Runs runtime capability and environment checks BEFORE honoring `self.is_loaded`
        so cached models can never bypass external runtime or environment restrictions.
        """
        with self._lock:
            if self._managed_call and self.is_loaded:
                return
            runtime_id = (self.get_model_info().runtime.runtime_id or "default").strip() or "default"
            if not RuntimeRegistry.is_execution_supported(runtime_id):
                env_report = self.check_environment()
                message = "；".join(env_report.issues) or "執行環境檢查完成，目前版本尚未支援此獨立環境的模型推論。"
                self._set_status(ModelStatus.ENV_NOT_READY, message)
                raise ModelRuntimeError(message)
            if not self.is_loaded or self._verified is not None:
                bundle_report = self.validate_bundle()
                if not bundle_report.valid:
                    message = "；".join(bundle_report.errors) or bundle_report.status.label
                    self._set_status(bundle_report.status, message)
                    raise ModelRuntimeError(message)
            env_report = self._environment_for_load()
            runtime_req = self.get_model_info().runtime
            if not env_report.ready or not env_report.execution_supported or env_report.effective_device == "unsupported":
                message = "；".join(env_report.issues) or env_report.status.label
                self._set_status(ModelStatus.ENV_NOT_READY, message)
                raise ModelRuntimeError(message)
            if runtime_req.gpu_required:
                if env_report.effective_device == "gpu" and not self.supports_gpu_switching:
                    message = "此模型要求 GPU 推論，但目前適配器尚未支援主動 CPU／GPU 推論裝置切換。"
                    self._set_status(ModelStatus.ENV_NOT_READY, message)
                    raise ModelRuntimeError(message)
                if env_report.effective_device == "cpu" and not (
                    runtime_req.allow_cpu_fallback and self.supports_cpu_fallback
                ):
                    message = "此模型要求 GPU 且禁止 CPU 降級，無法以 CPU 執行推論。"
                    self._set_status(ModelStatus.ENV_NOT_READY, message)
                    raise ModelRuntimeError(message)
            ctx_report = self.check_context(context)
            if not ctx_report.ready:
                message = ctx_report.detail or ctx_report.status.label
                self._set_status(ModelStatus.ENV_NOT_READY, message)
                raise ModelRuntimeError(message)
            self._last_env_report = env_report
            if self.is_loaded:
                return
            self._set_status(ModelStatus.LOADING)
            try:
                self.load_model()
            except Exception as exc:
                msg = str(exc) or "模型載入失敗。"
                self._set_status(ModelStatus.LOAD_FAILED, msg)
                if isinstance(exc, ModelRuntimeError):
                    raise
                raise ModelRuntimeError(msg) from exc
            self._set_status(ModelStatus.READY)
