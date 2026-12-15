"""Controlled Workbench Runtime Registry for trusted local and isolated Python runtimes.

Security invariants:
1. Model manifests may only declare a `runtime_id`. Actual executable paths are managed
   strictly by Workbench's trusted local configuration (`trusted-runtimes.json`) or
   explicit programmatic registration—never read from an untrusted imported model bundle.
2. Execution capability (`is_execution_supported`) is determined strictly by Workbench's
   internal code-level executor registry, NEVER by JSON configuration fields (such as
   `worker_supported`), booleans, strings, or model manifests. Currently only `"default"`
   has an in-process executor; external runtimes can be probed for compatibility but
   cannot execute inference until a controlled external worker is implemented in code.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any


TRUSTED_RUNTIMES_FILENAME = "trusted-runtimes.json"
MODEL_CONTEXTS_FILENAME = "model-contexts.json"

# Reserved runtime slot names for multi-environment research models.
RESERVED_RUNTIME_IDS: dict[str, str] = {
    "default": "ESUR Workbench 預設 Python 環境",
    "r4-a1-optimized": "R4-A1-Optimized 獨立推論環境（PyTorch CUDA / TabPFN / Causilo）",
    "research-isolated": "獨立研究模型 Python 環境（預留）",
    "external-authorized": "外部已授權 Python 環境（預留）",
}

# Code-controlled set of runtime IDs backed by an actual implemented execution engine:
# - "default": in-process Workbench Python executor
# - "r4-a1-optimized": controlled external subprocess Worker (worker_client.py / worker_server.py)
# Arbitrary external runtime IDs remain blocked regardless of JSON `worker_supported`.
_IMPLEMENTED_EXECUTOR_RUNTIMES: frozenset[str] = frozenset({"default", "r4-a1-optimized"})


@dataclass(frozen=True)
class TrustedRuntime:
    """One Workbench-authorized Python runtime entry.

    Note: `worker_supported` is retained solely as a non-authoritative metadata field for
    backward signature compatibility. Actual execution authorization is always decided by
    `RuntimeRegistry.is_execution_supported(runtime_id)`.
    """

    runtime_id: str
    python_executable: Path
    label: str
    worker_supported: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtimeId": self.runtime_id,
            "pythonExecutable": str(self.python_executable),
            "label": self.label,
            "executionSupported": RuntimeRegistry.is_execution_supported(self.runtime_id),
            "description": self.description,
        }


_calling_workspace = ContextVar("esur_workspace", default=None)


def in_workspace(fn):
    """Keep concurrent Workbench instances from sharing model context bindings."""
    @wraps(fn)
    def call(self, *args, **kwargs):
        root = getattr(self, "private_base", None)
        if root is None:
            return fn(self, *args, **kwargs)
        token = _calling_workspace.set(root)
        try:
            return fn(self, *args, **kwargs)
        finally:
            _calling_workspace.reset(token)
    return call


class RuntimeRegistry:
    """Registry of Workbench-trusted Python runtimes and code-level execution capabilities."""

    _lock = threading.RLock()
    _custom_runtimes: dict[str, TrustedRuntime] = {}
    _config_dir: Path | None = None

    @classmethod
    def configure_workspace(cls, private_base: Path | None) -> None:
        """Bind the Workbench private workspace directory holding trusted-runtimes.json."""
        with cls._lock:
            cls._config_dir = Path(private_base) if private_base is not None else None

    @classmethod
    def is_execution_supported(cls, runtime_id: str) -> bool:
        """Return True ONLY if Workbench code actually implements an executor for `runtime_id`.

        Configuration files (`trusted-runtimes.json`), `TrustedRuntime.worker_supported`,
        and model manifests CANNOT grant execution capability for non-default runtimes.
        """
        key = str(runtime_id or "default").strip() or "default"
        return key in _IMPLEMENTED_EXECUTOR_RUNTIMES

    @classmethod
    def register(cls, runtime: TrustedRuntime) -> None:
        key = runtime.runtime_id.strip()
        if not key or key == "default":
            raise ValueError("無法覆寫預設執行環境或使用空白 runtime_id。")
        with cls._lock:
            # Always force worker_supported=False on registered external runtimes because
            # execution capability is governed strictly by `_IMPLEMENTED_EXECUTOR_RUNTIMES`.
            cls._custom_runtimes[key] = TrustedRuntime(
                runtime_id=key,
                python_executable=Path(runtime.python_executable),
                label=runtime.label,
                worker_supported=False,
                description=runtime.description,
            )

    @classmethod
    def unregister(cls, runtime_id: str) -> None:
        with cls._lock:
            cls._custom_runtimes.pop(runtime_id.strip(), None)

    @classmethod
    def clear_custom(cls) -> None:
        with cls._lock:
            cls._custom_runtimes.clear()

    @classmethod
    def _load_workspace_config(cls) -> dict[str, TrustedRuntime]:
        with cls._lock:
            config_dir = _calling_workspace.get() or cls._config_dir
        if config_dir is None:
            return {}
        cfg_path = config_dir / TRUSTED_RUNTIMES_FILENAME
        if not cfg_path.is_file() or cfg_path.is_symlink():
            return {}
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {}
        entries = raw.get("runtimes") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return {}
        result: dict[str, TrustedRuntime] = {}
        for rid, item in entries.items():
            if not isinstance(rid, str) or not rid.strip() or rid.strip() == "default":
                continue
            if not isinstance(item, dict):
                continue
            exe = item.get("python_executable") or item.get("pythonExecutable")
            if not isinstance(exe, str) or not exe.strip():
                continue
            # Deliberately ignore any `worker_supported` key in JSON: config cannot grant execution.
            result[rid.strip()] = TrustedRuntime(
                runtime_id=rid.strip(),
                python_executable=Path(exe.strip()),
                label=str(item.get("label") or rid.strip()),
                worker_supported=False,
                description=str(item.get("description") or ""),
            )
        return result

    @classmethod
    def default_runtime(cls) -> TrustedRuntime:
        return TrustedRuntime(
            runtime_id="default",
            python_executable=Path(sys.executable),
            label=RESERVED_RUNTIME_IDS["default"],
            worker_supported=True,
            description="隨 ESUR Workbench 內建執行的 Python 環境。",
        )

    @classmethod
    def default_r4_runtime_path(cls) -> Path:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "ESURWorkbench"
        return base / "runtimes" / "r4-a1-optimized" / "Scripts" / "python.exe"

    @classmethod
    def get(cls, runtime_id: str) -> TrustedRuntime | None:
        key = str(runtime_id or "default").strip() or "default"
        if key == "default":
            return cls.default_runtime()
        with cls._lock:
            if key in cls._custom_runtimes:
                return cls._custom_runtimes[key]
        configured = cls._load_workspace_config().get(key)
        if configured is not None:
            return configured
        if key == "r4-a1-optimized" and os.environ.get("ESUR_ELECTRON_TEST") != "1":
            candidate = cls.default_r4_runtime_path()
            if candidate.is_file() and not candidate.is_symlink():
                return TrustedRuntime(
                    runtime_id="r4-a1-optimized",
                    python_executable=candidate,
                    label=RESERVED_RUNTIME_IDS["r4-a1-optimized"],
                    worker_supported=True,
                    description="本機 ESURWorkbench 專屬獨立 R4-A1-Optimized 推論環境。",
                )
        return None

    @classmethod
    def list_runtimes(cls) -> list[TrustedRuntime]:
        merged: dict[str, TrustedRuntime] = {"default": cls.default_runtime()}
        if os.environ.get("ESUR_ELECTRON_TEST") != "1":
            candidate = cls.default_r4_runtime_path()
            if candidate.is_file() and not candidate.is_symlink():
                merged["r4-a1-optimized"] = TrustedRuntime(
                    runtime_id="r4-a1-optimized",
                    python_executable=candidate,
                    label=RESERVED_RUNTIME_IDS["r4-a1-optimized"],
                    worker_supported=True,
                    description="本機 ESURWorkbench 專屬獨立 R4-A1-Optimized 推論環境。",
                )
        merged.update(cls._load_workspace_config())
        with cls._lock:
            merged.update(cls._custom_runtimes)
        return list(merged.values())

    @classmethod
    def get_workspace_dir(cls) -> Path | None:
        with cls._lock:
            return _calling_workspace.get() or cls._config_dir

    @classmethod
    def _contexts_path(cls) -> Path | None:
        with cls._lock:
            cfg = _calling_workspace.get() or cls._config_dir
        return (cfg / MODEL_CONTEXTS_FILENAME) if cfg is not None else None

    @classmethod
    def get_model_context_dir(cls, model_id: str) -> Path | None:
        """Return user-bound local private context directory for a model_id, if configured."""
        path = cls._contexts_path()
        if path is None or not path.is_file() or path.is_symlink():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        bindings = raw.get("contexts") if isinstance(raw, dict) else None
        if not isinstance(bindings, dict):
            return None
        entry = bindings.get(model_id)
        if isinstance(entry, str) and entry.strip():
            return Path(entry.strip())
        if isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry["path"].strip():
            return Path(entry["path"].strip())
        return None

    @classmethod
    def set_model_context_dir(cls, model_id: str, context_dir: Path | None) -> None:
        """Persist or clear a user-authorized local context directory binding for a model_id."""
        path = cls._contexts_path()
        if path is None:
            raise ValueError("尚未設定 ESUR 工作區路徑，無法保存推論上下文綁定。")
        data: dict[str, Any] = {"version": 1, "contexts": {}}
        if path.is_file() and not path.is_symlink():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict) and isinstance(loaded.get("contexts"), dict):
                    data["contexts"] = dict(loaded["contexts"])
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass
        if context_dir is None:
            data["contexts"].pop(model_id, None)
        else:
            data["contexts"][model_id] = str(Path(context_dir).resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
