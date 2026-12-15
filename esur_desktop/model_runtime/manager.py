"""ModelManager: lifecycle orchestration, LRU caching, resource unloading, and unified inference."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Any

import pandas as pd

from .. import autonomous_training
from .. import registry as k4_registry_mod
from .base import ModelAdapter, ModelRuntimeError, ProgressCallback
from .loader import InvalidModelAdapter
from .registry import UnifiedModelRegistry
from .result import BatchPredictionOutcome, PredictionExplanation, UnifiedPrediction
from .runtime_registry import RuntimeRegistry, in_workspace
from .schema import (
    EnvironmentReport,
    InputSchema,
    InputValidationResult,
    ModelMetadata,
    ModelStatus,
    ValidationReport,
)


class ModelManager:
    """High-level facade coordinating model discovery, lifecycle, environment checks, and inference."""

    def __init__(
        self,
        *,
        private_base: Path,
        k4_registry: k4_registry_mod.ModelRegistry,
        autonomous_root: Path,
        manual_models_root: Path,
        max_loaded: int = 4,
    ) -> None:
        self.private_base = Path(private_base)
        RuntimeRegistry.configure_workspace(self.private_base)
        self.registry = UnifiedModelRegistry(
            private_base=self.private_base,
            k4_registry=k4_registry,
            autonomous_root=autonomous_root,
            manual_models_root=manual_models_root,
        )
        self._selection_path = self.private_base / "selected-prediction-model.json"
        self._max_loaded = max(1, int(max_loaded))
        self._loaded_lru: OrderedDict[str, ModelAdapter] = OrderedDict()
        self._lock = threading.RLock()
        self._batch_lock = threading.Lock()
        self._active_batch_cancel: threading.Event | None = None
        self._active_model_id: str = ""
        self._restore_initial_state()

    def _restore_initial_state(self) -> None:
        self.registry.refresh()
        self._active_model_id = self.registry.default_model_id
        if self._selection_path.is_file():
            try:
                saved = autonomous_training.read_json(self._selection_path).get("model")
            except (OSError, ValueError, TypeError):
                saved = None
            if isinstance(saved, str) and saved and saved != "demo":
                adapter = self.registry.get(saved, include_demo=False)
                if adapter is not None and not isinstance(adapter, InvalidModelAdapter):
                    self._active_model_id = saved

    @property
    def active_model_id(self) -> str:
        return self._active_model_id

    @active_model_id.setter
    def active_model_id(self, value: str) -> None:
        self._active_model_id = value

    @in_workspace
    def refresh(self) -> list[ModelAdapter]:
        with self._lock:
            adapters = self.registry.refresh(preserve_loaded=dict(self._loaded_lru))
            valid_ids = {self._adapter_id(a) for a in adapters}
            for cached_id in list(self._loaded_lru.keys()):
                if cached_id != "demo" and self.registry.get(cached_id) is not self._loaded_lru[cached_id]:
                    old = self._loaded_lru.pop(cached_id)
                    try:
                        old.unload_model()
                    except Exception:
                        pass
            if self._active_model_id and self._active_model_id != "demo" and self._active_model_id not in valid_ids:
                self._active_model_id = self.registry.default_model_id
            return adapters

    @staticmethod
    def _adapter_id(adapter: ModelAdapter) -> str:
        return adapter.get_model_info().model_id

    def get_adapter(self, model_id: str | None = None, *, include_demo: bool = True) -> ModelAdapter:
        target = model_id if model_id is not None else self._active_model_id
        if not target:
            raise ModelRuntimeError("請先選擇預測模型。")
        adapter = self.registry.get(target, include_demo=include_demo)
        if adapter is None:
            self.refresh()
            adapter = self.registry.get(target, include_demo=include_demo)
        if adapter is None:
            raise ModelRuntimeError("找不到選定的本機模型。")
        return adapter

    def _effective_status(
        self,
        adapter: ModelAdapter,
        validation: ValidationReport,
        env: EnvironmentReport,
    ) -> tuple[ModelStatus, str, str]:
        if not validation.valid:
            return validation.status, validation.status.label, "；".join(validation.errors) or validation.status.label
        if not env.ready:
            return ModelStatus.ENV_NOT_READY, env.status.label, "；".join(env.issues) or env.status.label
        if adapter.status == ModelStatus.LOAD_FAILED:
            return ModelStatus.LOAD_FAILED, ModelStatus.LOAD_FAILED.label, adapter.last_error or ModelStatus.LOAD_FAILED.label
        if adapter.status in (ModelStatus.LOADING, ModelStatus.PREDICTING, ModelStatus.UNLOADED):
            return adapter.status, adapter.status.label, ""
        # When bundle is valid and environment is ready, treat as usable ("可使用") in management UI
        return ModelStatus.READY, ModelStatus.READY.label, ""

    @in_workspace
    def model_summary(self, model_id: str, *, include_schema: bool = True) -> dict[str, Any]:
        """Serialize model summary compatible with existing Electron ModelInfo + unified fields."""
        adapter = self.get_adapter(model_id)
        validation = adapter.validate_bundle()
        meta = adapter.get_model_info()
        env = adapter.check_environment()
        status, status_label, status_detail = self._effective_status(adapter, validation, env)
        caps = adapter.get_capabilities()

        payload: dict[str, Any] = {
            # Legacy-compatible ModelInfo fields (threshold may be None; never fabricate 0.5)
            "id": meta.model_id,
            "name": meta.name,
            "features": meta.feature_count,
            "threshold": float(meta.threshold) if meta.threshold is not None else None,
            "isDefault": meta.is_default,
            "demo": meta.demo,
            "f1": meta.f1,
            "ap": meta.ap,
            "protocol": meta.protocol,
            # Unified Model Interface fields
            "version": meta.version,
            "source": meta.source.value,
            "sourceLabel": meta.source.label,
            "modelType": meta.model_type,
            "engine": meta.engine,
            "bundleFormat": meta.bundle_format,
            "interfaceVersion": meta.interface_version,
            "task": meta.task,
            "targetName": meta.target_name,
            "targetDescription": meta.target_description,
            "createdAt": meta.created_at,
            "status": status.value,
            "statusLabel": status_label,
            "statusDetail": status_detail,
            "environmentStatus": env.status.value,
            "environmentStatusLabel": env.status.label,
            "usable": status.usable,
            "loaded": adapter.is_loaded,
            "deletable": meta.deletable,
            "precision": meta.precision,
            "recall": meta.recall,
            "thresholds": dict(meta.thresholds),
            "capabilities": caps.to_dict(),
            "runtime": meta.runtime.to_dict(),
            "environment": env.to_dict(),
            "validation": validation.to_dict(),
        }
        if isinstance(meta.metrics, dict) and isinstance(meta.metrics.get("components"), list):
            payload["components"] = meta.metrics["components"]
        if validation.valid and meta.inference_structure:
            payload["inferenceStructure"] = meta.inference_structure
        from .portable import lineage
        if origin := lineage(adapter):
            payload["calibration"] = origin
        if meta.runtime.context_required:
            bound_ctx = RuntimeRegistry.get_model_context_dir(meta.model_id)
            payload["contextPath"] = str(bound_ctx) if bound_ctx is not None else None

        if include_schema and validation.valid:
            try:
                schema = adapter.get_input_schema()
                payload["inputSchema"] = schema.to_dict()
                if not schema.uses_legacy_k4_form:
                    payload["inputContract"] = {
                        "fields": [{"name": f.name, "type": f.type} for f in schema.fields],
                        "explanation": caps.explanation_kind,
                    }
            except Exception:
                pass

        return payload

    def list_model_summaries(self, *, include_demo: bool = False) -> list[dict[str, Any]]:
        adapters = self.registry.list_adapters(include_demo=include_demo)
        summaries: list[dict[str, Any]] = []
        for adapter in adapters:
            try:
                mid = adapter.get_model_info().model_id
                summaries.append(self.model_summary(mid))
            except Exception:
                continue
        return summaries

    def model_details(self, model_id: str) -> dict[str, Any]:
        """Detailed inspection payload for Model Management panel."""
        summary = self.model_summary(model_id, include_schema=True)
        adapter = self.get_adapter(model_id)
        meta = adapter.get_model_info()
        summary["metrics"] = meta.metrics
        summary["bundlePath"] = meta.bundle_path
        return summary

    def check_environment(self, model_id: str) -> dict[str, Any]:
        adapter = self.get_adapter(model_id)
        validation = adapter.validate_bundle()
        env = adapter.check_environment()
        if validation.valid and env.ready and adapter.status in (ModelStatus.ENV_NOT_READY, ModelStatus.LOAD_FAILED):
            adapter._set_status(ModelStatus.NOT_LOADED)
        elif not env.ready:
            adapter._set_status(ModelStatus.ENV_NOT_READY, "；".join(env.issues) or env.status.label)
        status, status_label, detail = self._effective_status(adapter, validation, env)
        return {
            "modelId": model_id,
            "status": status.value,
            "statusLabel": status_label,
            "statusDetail": detail,
            "environmentStatus": env.status.value,
            "environmentStatusLabel": env.status.label,
            "usable": status.usable,
            "environment": env.to_dict(),
            "validation": validation.to_dict(),
        }

    def select_model(self, model_id: str) -> dict[str, Any]:
        """Activate a model by ID, cancelling any running batch prediction."""
        self.cancel_batch()
        adapter = self.get_adapter(model_id)
        summary = self.model_summary(model_id)
        if not summary["usable"]:
            raise ModelRuntimeError(summary["statusDetail"] or f"模型狀態為「{summary['statusLabel']}」，無法選用。")
        if model_id != "demo":
            autonomous_training.atomic_json(self._selection_path, {"model": model_id})
        self._active_model_id = model_id
        return summary

    def _ensure_adapter_loaded(self, adapter: ModelAdapter, *, context: dict[str, Any] | None = None) -> None:
        mid = adapter.get_model_info().model_id
        with self._lock:
            if getattr(adapter, "backend_mode", None) == "real_r4":
                for previous_id, previous in tuple(self._loaded_lru.items()):
                    if previous is not adapter and getattr(previous, "backend_mode", None) == "real_r4":
                        previous.unload_model()
                        self._loaded_lru.pop(previous_id)
            try:
                adapter.ensure_loaded(context=context)
            except Exception:
                self._loaded_lru.pop(mid, None)
                raise
            old = self._loaded_lru.get(mid)
            if old is not None and old is not adapter:
                old.unload_model()
            self._loaded_lru[mid] = adapter
            self._loaded_lru.move_to_end(mid)
            while len(self._loaded_lru) > self._max_loaded:
                evict_id, evict_adapter = self._loaded_lru.popitem(last=False)
                if evict_id == mid:
                    self._loaded_lru[evict_id] = evict_adapter
                    break
                try:
                    evict_adapter.unload_model()
                except Exception:
                    pass

    def warm_active(self, model_id):
        with self._lock:
            if not model_id or model_id != self.active_model_id:
                raise ModelRuntimeError("預測模型已切換。")
            adapter = self.get_adapter(model_id)
            self._ensure_adapter_loaded(adapter)
            if hasattr(adapter, "warm_references"):
                adapter.warm_references()
            return {"id": model_id, "loaded": adapter.is_loaded}

    def unload_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            adapter = self.registry.get(model_id, include_demo=True)
            if adapter is None:
                raise ModelRuntimeError("找不到指定的本機模型。")
            self._loaded_lru.pop(model_id, None)
            adapter.unload_model()
            autonomous_training.clear_bundle_cache()
        return self.model_summary(model_id)

    def unload_all(self) -> None:
        with self._lock:
            for adapter in list(self._loaded_lru.values()):
                try:
                    adapter.unload_model()
                except Exception:
                    pass
            self._loaded_lru.clear()
            autonomous_training.clear_bundle_cache()

    def export_model(self, model_id: str, destination: Path) -> None:
        from .archive import export_archive

        adapter = self.get_adapter(model_id, include_demo=False)
        validation = adapter.validate_bundle()
        if not validation.valid:
            raise ModelRuntimeError("；".join(validation.errors) or "模型套件驗證失敗。")
        export_archive(adapter.get_model_info(), destination)

    @in_workspace
    def import_model(self, source_path: Path, *, activate: bool = True) -> str:
        model_id = self.registry.import_bundle(source_path)
        if activate:
            adapter = self.registry.get(model_id, include_demo=False)
            if adapter is not None:
                validation = adapter.validate_bundle()
                env = adapter.check_environment()
                if validation.valid and env.ready:
                    self._active_model_id = model_id
                    autonomous_training.atomic_json(self._selection_path, {"model": model_id})
        return model_id

    @in_workspace
    def set_model_context(self, model_id: str, context_dir: Path | None) -> dict[str, Any]:
        """Bind or clear a controlled local private context directory for a model requiring context."""
        with self._lock:
            adapter = self.get_adapter(model_id, include_demo=False)
            meta = adapter.get_model_info()
            if not meta.runtime.context_required:
                raise ModelRuntimeError("此模型不需要綁定額外推論上下文。")
            if context_dir is not None:
                resolved = Path(context_dir).resolve()
                if not resolved.is_dir():
                    raise ModelRuntimeError("指定的推論上下文資料夾不存在。")
                RuntimeRegistry.set_model_context_dir(model_id, resolved)
            else:
                RuntimeRegistry.set_model_context_dir(model_id, None)
            cached = self._loaded_lru.pop(model_id, None)
            if cached is not None:
                try:
                    cached.unload_model()
                except Exception:
                    pass
            elif adapter.is_loaded:
                try:
                    adapter.unload_model()
                except Exception:
                    pass
            self.check_environment(model_id)
            return self.model_summary(model_id)

    @in_workspace
    def delete_model(self, model_id: str) -> str:
        """Delete a model and return the fallback active_model_id."""
        self.cancel_batch()
        with self._lock:
            cached = self._loaded_lru.pop(model_id, None)
            if cached is not None:
                try:
                    cached.unload_model()
                except Exception:
                    pass
            try:
                RuntimeRegistry.set_model_context_dir(model_id, None)
            except Exception:
                pass
        self.registry.delete_model(model_id)
        remaining = [a.get_model_info() for a in self.registry.list_adapters(include_demo=False)]
        remaining_ids = {m.model_id for m in remaining}
        if self._active_model_id == model_id or self._active_model_id not in remaining_ids:
            fallback = self.registry.default_model_id
            if not fallback or fallback not in remaining_ids:
                fallback = next((m.model_id for m in remaining if not m.demo), "")
            self._active_model_id = fallback
            autonomous_training.atomic_json(self._selection_path, {"model": self._active_model_id})
        elif self._selection_path.is_file():
            try:
                saved = autonomous_training.read_json(self._selection_path).get("model")
            except (OSError, ValueError, TypeError):
                saved = None
            if saved == model_id:
                autonomous_training.atomic_json(self._selection_path, {"model": self._active_model_id})
        return self._active_model_id

    def validate_input(
        self,
        data: dict[str, Any] | pd.DataFrame,
        *,
        model_id: str | None = None,
        strict: bool = False,
    ) -> InputValidationResult:
        adapter = self.get_adapter(model_id)
        validation = adapter.validate_bundle()
        if not validation.valid:
            raise ModelRuntimeError("；".join(validation.errors) or validation.status.label)
        return adapter.validate_input(data, strict=strict)

    @contextmanager
    def _prediction(self, adapter, context):
        # Pin the adapter while it consumes the validated state. An unload,
        # rebind or eviction cannot interleave between ensure and scoring.
        with self._lock:
            if self.registry.get(self._adapter_id(adapter)) is not adapter:
                raise ModelRuntimeError("模型已變更，請重新預測。")
            self._ensure_adapter_loaded(adapter, context=context)
            adapter._lock.acquire()
        try:
            adapter._managed_call = True
            yield
        finally:
            adapter._managed_call = False
            adapter._lock.release()

    def predict_single(
        self,
        record: dict[str, Any],
        *,
        model_id: str | None = None,
        row_id: int | str = 0,
        include_explanation: bool = True,
        context: dict[str, Any] | None = None,
    ) -> UnifiedPrediction:
        adapter = self.get_adapter(model_id)
        validation = adapter.validate_bundle()
        if not validation.valid:
            raise ModelRuntimeError("；".join(validation.errors) or validation.status.label)
        if not adapter.get_capabilities().single_prediction:
            raise ModelRuntimeError("目前模型不支援單筆預測。")
        with self._prediction(adapter, context):
            return adapter.predict(record, row_id=row_id, include_explanation=include_explanation, context=context)

    def predict_batch(
        self,
        frame: pd.DataFrame,
        *,
        model_id: str | None = None,
        start_row_id: int = 1,
        on_progress: ProgressCallback | None = None,
        context: dict[str, Any] | None = None,
    ) -> BatchPredictionOutcome:
        adapter = self.get_adapter(model_id)
        validation = adapter.validate_bundle()
        if not validation.valid:
            raise ModelRuntimeError("；".join(validation.errors) or validation.status.label)
        if not adapter.get_capabilities().batch_prediction:
            raise ModelRuntimeError("目前模型不支援批次預測。")
        cancel_event = threading.Event()
        with self._batch_lock:
            if self._active_batch_cancel is not None:
                self._active_batch_cancel.set()
            self._active_batch_cancel = cancel_event
        try:
            with self._prediction(adapter, context):
                return adapter.predict_batch(frame, start_row_id=start_row_id, on_progress=on_progress,
                                             cancel_event=cancel_event, context=context)
        finally:
            with self._batch_lock:
                if self._active_batch_cancel is cancel_event:
                    self._active_batch_cancel = None

    def cancel_batch(self) -> bool:
        with self._batch_lock:
            if self._active_batch_cancel is not None:
                self._active_batch_cancel.set()
                return True
            return False

    def explain(
        self,
        record: dict[str, Any],
        *,
        model_id: str | None = None,
        prediction: UnifiedPrediction | None = None,
        context: dict[str, Any] | None = None,
    ) -> PredictionExplanation | None:
        adapter = self.get_adapter(model_id)
        validation = adapter.validate_bundle()
        if not validation.valid:
            raise ModelRuntimeError("；".join(validation.errors) or validation.status.label)
        self._ensure_adapter_loaded(adapter, context=context)
        return adapter.explain(record, prediction=prediction, context=context)
