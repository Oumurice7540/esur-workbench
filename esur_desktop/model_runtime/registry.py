"""Unified Model Registry wrapping existing K4, manual, autonomous, and imported model stores."""

from __future__ import annotations

import json
from pathlib import Path
import re
from shutil import copyfile, copytree, rmtree
from tempfile import TemporaryDirectory
from time import time
from typing import Any
from uuid import uuid4

from .. import autonomous_training, inference
from .. import registry as k4_registry_mod
from .adapters import K4DemoAdapter
from .adapters.tabular import ENGINE_SUFFIXES
from .archive import unpack_archive
from .base import ModelAdapter, ModelRuntimeError
from .loader import InvalidModelAdapter, build_adapter_for_bundle
from .schema import ModelSource, ModelStatus, ValidationReport
from .validation import (
    UNIFIED_MANIFEST_NAME,
    detect_bundle_format,
    read_json_object,
    scan_bundle_safety,
    validate_unified_manifest,
)


IMPORTED_MODELS_DIRNAME = "imported-models"
IMPORT_META_FILENAME = ".esur-import-meta.json"


def _write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class UnifiedModelRegistry:
    """Single unified view over all local model stores without duplicating legacy storage."""

    def __init__(
        self,
        *,
        private_base: Path,
        k4_registry: k4_registry_mod.ModelRegistry,
        autonomous_root: Path,
        manual_models_root: Path,
    ) -> None:
        self.private_base = Path(private_base)
        self.k4_registry = k4_registry
        self.autonomous_root = Path(autonomous_root)
        self.manual_models_root = Path(manual_models_root)
        self.imported_models_root = self.private_base / IMPORTED_MODELS_DIRNAME
        self._adapters: dict[str, ModelAdapter] = {}
        self._order: list[str] = []
        self._demo_adapter = K4DemoAdapter()

    @property
    def default_model_id(self) -> str:
        return self.k4_registry.default_model.model_id if self.k4_registry.default_model else ""

    def refresh(self, *, preserve_loaded: dict[str, ModelAdapter] | None = None) -> list[ModelAdapter]:
        """Rescan all local model stores and rebuild the unified adapter map."""
        self.k4_registry.refresh()
        loaded_pool = preserve_loaded or {}
        found: dict[str, ModelAdapter] = {}
        order: list[str] = []
        default_id = self.default_model_id

        def register_adapter(model_id: str, adapter: ModelAdapter) -> None:
            adapter.private_base = self.private_base
            for child in getattr(adapter, "children", {}).values():
                child.private_base = self.private_base
            existing = loaded_pool.get(model_id)
            if (
                existing is not None
                and type(existing) is type(adapter)
                and existing.is_loaded and existing.validate_bundle().valid
                and existing.get_model_info().bundle_path == adapter.get_model_info().bundle_path
            ):
                found[model_id] = existing
            else:
                found[model_id] = adapter
            order.append(model_id)

        # 1. Existing K4 registry models (default + verified K4 candidates)
        for entry in self.k4_registry.models:
            source = ModelSource.BUILTIN if entry.is_original_default else ModelSource.IMPORTED
            if entry.report_path is not None and not entry.is_original_default:
                source = ModelSource.MANUAL_TRAINING
            adapter = build_adapter_for_bundle(
                entry.model_id,
                entry.bundle_path,
                source=source,
                is_default=(entry.model_id == default_id),
                extra_meta={"registry_entry": entry},
                deletable=True,
            )
            register_adapter(entry.model_id, adapter)

        # 2. Existing AI autonomous training models
        if self.autonomous_root.is_dir():
            for folder in sorted(self.autonomous_root.glob("autonomous-*")):
                if not folder.is_dir():
                    continue
                try:
                    status = autonomous_training.read_status(folder)
                except (OSError, ValueError, KeyError):
                    continue
                if status.get("phase") != "complete":
                    continue
                extra_meta = {
                    "holdout": status.get("holdout"),
                    "holdout_reused": bool(status.get("holdout_reused")),
                    "protocol": (
                        "病患分組保留集（重複評估）"
                        if status.get("holdout_reused")
                        else "病患分組保留集"
                    ),
                    "created": status.get("created"),
                }
                adapter = build_adapter_for_bundle(
                    folder.name,
                    folder,
                    source=ModelSource.AUTONOMOUS_TRAINING,
                    is_default=(folder.name == default_id),
                    extra_meta=extra_meta,
                    deletable=True,
                )
                register_adapter(folder.name, adapter)

        # 3. Existing manual training models (and previously imported manual-* models)
        if self.manual_models_root.is_dir():
            for folder in sorted(self.manual_models_root.glob("manual-*")):
                if not folder.is_dir():
                    continue
                meta_path = folder / "meta.json"
                meta: dict[str, Any] = {}
                if meta_path.is_file():
                    try:
                        meta = read_json_object(meta_path)
                    except ValueError:
                        meta = {}
                protocol = str(meta.get("protocol") or "")
                source = (
                    ModelSource.IMPORTED
                    if "匯入" in protocol
                    else ModelSource.MANUAL_TRAINING
                )
                adapter = build_adapter_for_bundle(
                    folder.name,
                    folder,
                    source=source,
                    is_default=(folder.name == default_id),
                    extra_meta=meta,
                    deletable=True,
                )
                register_adapter(folder.name, adapter)

        # 4. Imported unified / tabular / K4 bundles
        if self.imported_models_root.is_dir():
            for folder in sorted(self.imported_models_root.glob("imported-*")):
                if not folder.is_dir():
                    continue
                # Reuse a previously verified imported directory without running
                # the format loader (and its full hash scan) a second time.
                previous = self._adapters.get(folder.name)
                if (previous is not None and getattr(previous, "_verified", None) is not None
                        and (not previous.is_loaded or previous is loaded_pool.get(folder.name))
                        and getattr(previous, "_bundle_root", getattr(previous, "root", None)) == folder
                        and previous.validate_bundle().valid):
                    found[folder.name] = previous
                    order.append(folder.name)
                    continue
                import_meta: dict[str, Any] = {}
                meta_path = folder / IMPORT_META_FILENAME
                if meta_path.is_file():
                    try:
                        import_meta = read_json_object(meta_path)
                    except ValueError:
                        import_meta = {}
                adapter = build_adapter_for_bundle(
                    folder.name,
                    folder,
                    source=ModelSource.IMPORTED,
                    is_default=(folder.name == default_id),
                    extra_meta=import_meta,
                    deletable=True,
                )
                register_adapter(folder.name, adapter)

        self._adapters = found
        self._order = order
        return self.list_adapters()

    def list_adapters(self, *, include_demo: bool = False) -> list[ModelAdapter]:
        items = [self._adapters[mid] for mid in self._order if mid in self._adapters]
        if include_demo:
            items.append(self._demo_adapter)
        return items

    def get(self, model_id: str, *, include_demo: bool = True) -> ModelAdapter | None:
        if model_id == "demo" and include_demo:
            return self._demo_adapter
        return self._adapters.get(model_id)

    def _existing_names(self) -> set[str]:
        names: set[str] = set()
        for adapter in self._adapters.values():
            try:
                names.add(adapter.get_model_info().name)
            except Exception:
                continue
        return names

    def _deduplicate_name(self, base_name: str, version: str, short_id: str) -> str:
        existing = self._existing_names()
        clean = base_name.strip() or f"匯入模型 · {short_id}"
        if clean not in existing:
            return clean
        if version and version != "1.0.0":
            with_ver = f"{clean} ({version})"
            if with_ver not in existing:
                return with_ver
        return f"{clean} · {short_id}"

    def import_bundle(self, source: Path) -> str:
        """Safely validate and atomically import a unified v1, legacy tabular, or legacy K4 bundle.

        Never overwrites existing models and leaves zero partial artifacts on failure.
        """
        source = Path(source)
        if not source.is_dir():
            self.imported_models_root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="archive-", dir=self.imported_models_root) as temp:
                unpacked = Path(temp) / "bundle"
                unpacked.mkdir()
                unpack_archive(source, unpacked)
                return self._install_directory(unpacked, disposable=True)
        return self._install_directory(source, disposable=False)

    def _install_directory(self, source: Path, *, disposable: bool) -> str:
        safety_errors = scan_bundle_safety(source)
        if safety_errors:
            raise ModelRuntimeError(safety_errors[0])

        bundle_format, effective_source = detect_bundle_format(source)
        if bundle_format == "unknown":
            raise ModelRuntimeError(
                "請選擇包含完整模型套件（model_manifest.json、bundle.json 或 K4 manifest.json）的資料夾。"
            )

        self.imported_models_root.mkdir(parents=True, exist_ok=True)
        model_id = f"imported-{uuid4().hex[:16]}"
        short_id = model_id[9:17]

        with TemporaryDirectory(prefix="model-import-", dir=self.imported_models_root) as tmp_dir:
            staging = Path(tmp_dir) / model_id
            if bundle_format == "unified_v1":
                # Archives are already extracted on the workspace volume. Avoid a second
                # multi-GB copy while keeping user-selected directories untouched.
                if disposable:
                    effective_source.rename(staging)
                else:
                    copytree(effective_source, staging, symlinks=False)
                validation, manifest = validate_unified_manifest(staging)
                if not validation.valid or manifest is None:
                    raise ModelRuntimeError("；".join(validation.errors) or validation.status.label)
                base_name = str(manifest.get("name") or source.name)
                version = str(manifest.get("version") or "1.0.0")
                display_name = self._deduplicate_name(base_name, version, short_id)
                if display_name != base_name:
                    manifest["name"] = display_name
                    _write_atomic_json(staging / UNIFIED_MANIFEST_NAME, manifest)
                extra_meta: dict[str, Any] = {
                    "name": display_name,
                    "version": version,
                    "imported_at": time(),
                    "original_source_name": source.name,
                }
            elif bundle_format == "legacy_tabular":
                staging_bundle = staging / "bundle"
                staging_bundle.mkdir(parents=True)
                bundle_spec = read_json_object(effective_source / "bundle.json")
                members = bundle_spec.get("members")
                features = bundle_spec.get("features")
                if not isinstance(members, list) or not members or not isinstance(features, list) or not features:
                    raise ModelRuntimeError("模型套件 bundle.json 內容不完整。")
                copyfile(effective_source / "bundle.json", staging_bundle / "bundle.json")
                for idx, member in enumerate(members):
                    engine = member.get("engine") if isinstance(member, dict) else None
                    suffix = ENGINE_SUFFIXES.get(str(engine))
                    if not suffix:
                        raise ModelRuntimeError(f"不支援的模型引擎：{engine}。")
                    weight_file = effective_source / f"model-{idx}.{suffix}"
                    if not weight_file.is_file():
                        raise ModelRuntimeError(f"缺少模型權重檔：{weight_file.name}。")
                    copyfile(weight_file, staging_bundle / weight_file.name)
                meta_src = source / "meta.json"
                source_meta = read_json_object(meta_src) if meta_src.is_file() else {}
                algorithms = "＋".join(str(m.get("engine", "model")) for m in members)
                raw_name = str(source_meta.get("name") or "").strip() or (
                    source.name if source.name.lower() != "bundle" else f"{algorithms}（匯入）"
                )
                display_name = self._deduplicate_name(raw_name, "1.0.0", short_id)
                extra_meta = {
                    "id": model_id,
                    "name": display_name,
                    "version": str(source_meta.get("version") or "1.0.0"),
                    "protocol": str(source_meta.get("protocol") or "已匯入模型套件"),
                    "holdout": source_meta.get("holdout") if isinstance(source_meta.get("holdout"), dict) else None,
                    "split": source_meta.get("split") if isinstance(source_meta.get("split"), dict) else {},
                    "created": time(),
                }
            else:
                # Legacy K4 bundle
                staging.mkdir(parents=True)
                for name in inference.BUNDLE_FILES:
                    item = effective_source / name
                    if not item.is_file():
                        raise ModelRuntimeError(f"請選擇包含完整 K4 模型檔的資料夾（缺少 {name}）。")
                    copyfile(item, staging / name)
                manifest = read_json_object(staging / "manifest.json")
                incoming_fit_id = str(manifest.get("fit_id") or "")
                if incoming_fit_id and any(entry.fit_id == incoming_fit_id for entry in self.k4_registry.models):
                    raise ModelRuntimeError("此工作區已匯入相同的 K4 模型套件。")
                raw_name = str(manifest.get("model_version") or source.name)
                display_name = self._deduplicate_name(raw_name, raw_name, short_id)
                extra_meta = {
                    "name": display_name,
                    "version": raw_name,
                    "protocol": "已匯入 K4 模型套件",
                    "created": time(),
                }

            # Legacy K4 bundle: preserve imported-default slot for the first K4 import so
            # existing K4 default-model expectations remain 100% compatible; subsequent K4
            # imports go into imported-models/ without overwriting.
            use_k4_default_slot = (
                bundle_format == "legacy_k4"
                and not self.k4_registry.original_bundle.exists()
            )
            if not use_k4_default_slot:
                _write_atomic_json(staging / IMPORT_META_FILENAME, extra_meta)

            # Strictly verify via the registered adapter before committing.
            candidate = build_adapter_for_bundle(
                k4_registry_mod.ORIGINAL_DEFAULT_ID if use_k4_default_slot else model_id,
                staging,
                source=ModelSource.IMPORTED,
                extra_meta=extra_meta,
            )
            if isinstance(candidate, InvalidModelAdapter):
                report = candidate.validate_bundle()
                raise ModelRuntimeError("；".join(report.errors) or report.status.label)
            validation = candidate.validate_bundle()
            if not validation.valid:
                raise ModelRuntimeError("；".join(validation.errors) or validation.status.label)

            # If local environment is ready AND executable in this runtime, perform a real weight load check.
            env_report = candidate.check_environment()
            if env_report.ready and env_report.execution_supported:
                try:
                    candidate.load_model()
                except Exception as exc:
                    raise ModelRuntimeError(f"模型權重驗證失敗：{exc}") from exc
                finally:
                    candidate.unload_model()

            if use_k4_default_slot:
                self.k4_registry.original_bundle.parent.mkdir(parents=True, exist_ok=True)
                staging.rename(self.k4_registry.original_bundle)
                committed_id = k4_registry_mod.ORIGINAL_DEFAULT_ID
            else:
                destination = self.imported_models_root / model_id
                staging.rename(destination)
                committed_id = model_id

        autonomous_training.clear_bundle_cache()
        self.refresh(preserve_loaded={k:v for k,v in self._adapters.items() if v.is_loaded})
        return committed_id

    def delete_model(self, model_id: str) -> None:
        if not isinstance(model_id, str) or not model_id or len(model_id) > 180:
            raise ModelRuntimeError("模型識別碼無效。")
        if model_id == "demo":
            raise ModelRuntimeError("內建人工示範模型無法刪除。")

        if model_id.startswith("imported-"):
            if not re.fullmatch(r"imported-[a-f0-9]{16}", model_id):
                raise ModelRuntimeError("已匯入模型識別碼無效。")
            folder = self.imported_models_root / model_id
            if not folder.is_dir():
                raise ModelRuntimeError("找不到指定的已匯入模型套件。")
            autonomous_training.clear_bundle_cache()
            rmtree(folder)
        elif model_id.startswith("manual-"):
            if not re.fullmatch(r"manual-[a-f0-9]{32}", model_id):
                raise ModelRuntimeError("手動訓練模型識別碼無效。")
            folder = self.manual_models_root / model_id
            if not folder.is_dir():
                raise ModelRuntimeError("找不到指定的手動訓練模型套件。")
            autonomous_training.clear_bundle_cache()
            rmtree(folder)
        elif model_id.startswith("autonomous-"):
            autonomous_training.delete_job(self.autonomous_root, model_id)
        else:
            self.k4_registry.delete_model(model_id)

        autonomous_training.clear_bundle_cache()
        self.refresh(preserve_loaded={k:v for k,v in self._adapters.items() if v.is_loaded})
