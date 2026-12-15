"""Workbench-owned external Python inference Worker (JSON-Lines IPC over stdin/stdout).

Security & lifecycle invariants:
- Strictly launched by ESUR Workbench (`shell=False`) using a trusted Python interpreter.
- Never executes arbitrary scripts supplied by model bundles.
- Separates diagnostic logs (`stderr`) from strict JSON-Lines IPC (`stdout`).
- Supports: initialize, health_check, runtime_info, load_model, validate_input,
  predict, predict_batch, cancel, unload_model, shutdown.
"""

from __future__ import annotations

import gc
import importlib.metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import queue
import sys
import threading
import traceback
from typing import Any


def _ensure_project_paths() -> None:
    """Ensure `esur_desktop` and `surgery_risk` are importable from Workbench's own app tree."""
    here = Path(__file__).resolve()
    app_root = here.parents[2]
    trainer_src = app_root / "python-trainer" / "src"
    for path_str in (str(app_root), str(trainer_src)):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


_ensure_project_paths()
os.environ["ESUR_WORKER_MODE"] = "1"

from esur_desktop.model_runtime.r4_diagnostics import stage


BENCHMARK_PROFILES = {
    "baseline", "lazy", "tabpfn-memory", "tabpfn-host-cache", "causilo-cache",
    "tabpfn-bounded", "tabpfn-bounded-host",
    "causilo-budget", "causilo-cache-budget", "release-cache",
}


class WorkerServer:
    """Thread-safe JSON-Lines IPC server hosting a single active external model runtime."""

    def __init__(self, ipc_out, *, benchmark: bool = False) -> None:
        self._ipc_out = ipc_out
        self._write_lock = threading.Lock()
        self._work_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._cancel_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._loaded_runtime: Any = None
        self._loaded_model_id: str | None = None
        self._loaded_bundle_root: str | None = None
        self._initialized: bool = False
        self._engine: str = ""
        self._runtime_id: str = ""
        self._benchmark = benchmark
        self._gpu_lease = None

    def _emit(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
        with self._write_lock:
            self._ipc_out.write(line)
            self._ipc_out.flush()

    def _respond_ok(self, request_id: str, result: Any) -> None:
        self._emit({"response_id": request_id, "ok": True, "result": result})

    def _respond_error(self, request_id: str, message: str, *, code: str = "worker_error") -> None:
        self._emit({"response_id": request_id, "ok": False, "error": message, "code": code})

    def _emit_progress(self, request_id: str, done: int, total: int) -> None:
        self._emit({"event": "progress", "request_id": request_id, "done": int(done), "total": int(total)})

    def _collect_runtime_info(self) -> dict[str, Any]:
        packages: dict[str, str | None] = {}
        for pkg in ("catboost", "torch", "tabpfn", "causilo", "numpy", "pandas", "scikit-learn", "safetensors"):
            try:
                packages[pkg] = importlib_metadata.version(pkg)
            except importlib_metadata.PackageNotFoundError:
                packages[pkg] = None
            except Exception:
                packages[pkg] = None

        gpu_available = False
        gpu_name = ""
        cuda_version = ""
        gpu_memory_allocated_mb = 0.0
        try:
            import torch  # type: ignore[import-not-found]

            gpu_available = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
            cuda_version = str(getattr(torch.version, "cuda", "") or "")
            if gpu_available:
                gpu_name = str(torch.cuda.get_device_name(0))
                gpu_memory_allocated_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2)
        except Exception:
            pass

        return {
            "worker_pid": os.getpid(),
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "initialized": self._initialized,
            "runtime_id": self._runtime_id,
            "engine": self._engine,
            "loaded": self._loaded_runtime is not None,
            "loaded_model_id": self._loaded_model_id,
            "effective_device": getattr(self._loaded_runtime, "effective_device", "none") if self._loaded_runtime else "none",
            "gpu_available": gpu_available,
            "gpu_name": gpu_name,
            "cuda_version": cuda_version,
            "gpu_memory_allocated_mb": gpu_memory_allocated_mb,
            "packages": packages,
        }

    def _unload_current(self) -> None:
        if self._loaded_runtime is not None:
            try:
                self._loaded_runtime.release()
            except Exception:
                pass
            self._loaded_runtime = None
        self._loaded_model_id = None
        self._loaded_bundle_root = None
        gc.collect()

    def _reserve_gpu(self) -> None:
        """Prevent concurrent Workbench R4 CUDA runtimes on this Windows user session."""
        if os.name != "nt" or self._gpu_lease is not None:
            return
        import msvcrt

        directory = Path(os.environ["LOCALAPPDATA"]) / "ESURWorkbench"
        directory.mkdir(parents=True, exist_ok=True)
        lease = (directory / "r4-cuda0.lock").open("ab")
        try:
            msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            lease.close()
            raise
        self._gpu_lease = lease

    def _serialize_decision(self, decision: Any) -> dict[str, Any]:
        return {
            "has_lab": bool(decision.has_lab),
            "icd_block": decision.icd_block,
            "catboost_score": decision.catboost_score,
            "tabpfn_score": decision.tabpfn_score,
            "l2_score": decision.l2_score,
            "causilo_score": decision.causilo_score,
            "base_prediction": int(decision.base_prediction),
            "rescue_eligible": bool(decision.rescue_eligible),
            "rescue_triggered": bool(decision.rescue_triggered),
            "final_prediction": int(decision.final_prediction),
            "score": float(decision.score),
            "score_type": decision.score_type,
            "threshold": float(decision.threshold),
            "route": decision.route,
            "route_label": decision.route_label,
            "decision_method": decision.decision_method,
            "final_stage": decision.final_stage,
            "selected_engines": list(decision.selected_engines),
            "decision_reason": decision.decision_reason,
            "stages": [
                {
                    "stage_id": s.stage_id,
                    "name": s.name,
                    "status": s.status.value,
                    "route": s.route,
                    "score": s.score,
                    "score_type": s.score_type,
                    "threshold": s.threshold,
                    "prediction": s.prediction,
                    "selected_engine": s.selected_engine,
                    "weight": s.weight,
                    "reason": s.reason,
                    "note": s.note,
                }
                for s in decision.stages
            ],
        }

    def _handle_work_request(self, req: dict[str, Any]) -> None:
        req_id = str(req.get("request_id") or "")
        method = str(req.get("method") or "")
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        try:
            if method == "initialize":
                self._runtime_id = str(params.get("runtime_id") or "r4-a1-optimized")
                self._engine = str(params.get("engine") or "r4_a1_optimized")
                self._initialized = True
                self._respond_ok(req_id, self._collect_runtime_info())
                return

            if method == "runtime_info":
                self._respond_ok(req_id, self._collect_runtime_info())
                return

            if method == "load_model":
                engine = str(params.get("engine") or self._engine or "r4_a1_optimized")
                if engine != "r4_a1_optimized":
                    self._respond_error(req_id, f"外部推論 Worker 尚未支援引擎：{engine}。", code="unsupported_engine")
                    return
                bundle_root = Path(str(params["bundle_root"]))
                model_id = str(params.get("model_id") or bundle_root.name)
                effective_device = str(params.get("effective_device") or "cpu")
                ctx_raw = params.get("context_dir")
                context_dir = Path(str(ctx_raw)) if ctx_raw else None
                profile = params.get("execution_profile")
                if profile is not None and (not self._benchmark or profile not in BENCHMARK_PROFILES):
                    self._respond_error(req_id, "此執行設定僅限正式 R4 Benchmark 使用。",
                                        code="invalid_profile")
                    return

                from esur_desktop.model_runtime.adapters.r4_a1_optimized.inference import load_r4_models
                from esur_desktop.model_runtime.adapters.r4_a1_optimized.validation import validate_r4_bundle_static

                with stage("bundle_validation"):
                    report, validated = validate_r4_bundle_static(bundle_root)
                if not report.valid or validated is None:
                    msg = "；".join(report.errors) or report.status.label
                    self._respond_error(req_id, msg, code="validation_failed")
                    return

                self._unload_current()
                if validated.backend_mode == "real_r4" and effective_device == "gpu":
                    try:
                        self._reserve_gpu()
                    except OSError:
                        self._respond_error(req_id, "已有正式 R4 Worker 使用此 GPU。請先卸載該模型。",
                                            code="gpu_busy")
                        return
                loaded = load_r4_models(
                    validated,
                    effective_device=effective_device,
                    context_dir=context_dir,
                    execution_profile=profile or "baseline",
                )
                self._loaded_runtime = loaded
                self._loaded_model_id = model_id
                self._loaded_bundle_root = str(bundle_root)
                self._respond_ok(
                    req_id,
                    {
                        "loaded": True,
                        "model_id": model_id,
                        "backend_mode": loaded.backend_mode,
                        "effective_device": loaded.effective_device,
                        "context_rows": loaded.context_rows,
                        "load_seconds": round(loaded.load_seconds, 4),
                        "component_versions": loaded.component_versions or {},
                        "worker_pid": os.getpid(),
                    },
                )
                return

            if method == "validate_input":
                from esur_desktop.model_runtime.adapters.r4_a1_optimized.features import R4_INPUT_SCHEMA
                from esur_desktop.model_runtime.validation import validate_against_schema

                records = params.get("records")
                if isinstance(records, dict):
                    res = validate_against_schema(R4_INPUT_SCHEMA, records)
                elif isinstance(records, list):
                    import pandas as pd

                    df = pd.DataFrame(records)
                    res = validate_against_schema(R4_INPUT_SCHEMA, df)
                else:
                    raise ValueError("validate_input 必須提供字典或紀錄陣列。")
                self._respond_ok(req_id, res.to_dict())
                return

            if method == "warm_references":
                if self._loaded_runtime is None:
                    self._respond_error(req_id, "外部 Worker 尚未載入模型。", code="not_loaded")
                    return
                from esur_desktop import contract
                self._loaded_runtime.warm()
                contract.warm_references(self._loaded_runtime.validated.reference_dir)
                self._respond_ok(req_id, {"ready": True})
                return

            if method in ("predict", "predict_batch"):
                if self._loaded_runtime is None:
                    self._respond_error(req_id, "外部 Worker 尚未載入模型。", code="not_loaded")
                    return
                records = params.get("records")
                if method == "predict":
                    if not isinstance(records, dict):
                        raise ValueError("predict 必須提供單筆欄位字典。")
                    record_list = [records]
                else:
                    if not isinstance(records, list) or not records:
                        raise ValueError("predict_batch 必須提供非空紀錄陣列。")
                    record_list = records

                chunk_size = int(params.get("chunk_size", 64 if self._loaded_runtime.backend_mode == "real_r4" else 256))
                self._cancel_event.clear()

                from esur_desktop.model_runtime.adapters.r4_a1_optimized.inference import score_r4_records

                def _on_prog(done: int, total: int) -> None:
                    self._emit_progress(req_id, done, total)

                try:
                    decisions = score_r4_records(
                        self._loaded_runtime,
                        record_list,
                        calibration=method == "predict_batch" and params.get("calibration") is True,
                        chunk_size=chunk_size,
                        on_progress=_on_prog if method == "predict_batch" else None,
                        cancel_event=self._cancel_event,
                    )
                except InterruptedError:
                    self._respond_error(req_id, "已取消多筆預測。", code="cancelled")
                    return

                with stage("serialize_result"):
                    self._respond_ok(
                        req_id,
                        {
                            "worker_pid": os.getpid(),
                            "effective_device": self._loaded_runtime.effective_device,
                            "decisions": [self._serialize_decision(d) for d in decisions],
                        },
                    )
                return

            if method == "unload_model":
                self._unload_current()
                self._respond_ok(req_id, {"unloaded": True, "worker_pid": os.getpid()})
                return

            self._respond_error(req_id, f"未知的 Worker 操作：{method}", code="unknown_method")
        except Exception as exc:
            if method in {"load_model", "warm_references", "predict", "predict_batch"}:
                error_type = type(exc).__name__
                if error_type == "OutOfMemoryError" or "CUDA out of memory" in str(exc):
                    self._respond_error(req_id, "GPU 記憶體不足，正式模型作業已停止。", code="gpu_oom")
                else:
                    # Third-party exceptions can contain in-context feature values.
                    print(f"{method}: {error_type}", file=sys.stderr, flush=True)
                    self._respond_error(req_id, f"模型作業失敗（{method}／{error_type}）。",
                                        code="execution_error")
            else:
                print(traceback.format_exc(), file=sys.stderr, flush=True)
                self._respond_error(req_id, str(exc) or f"{type(exc).__name__}", code="execution_error")

    def _worker_loop(self) -> None:
        while not self._shutdown_event.is_set():
            item = self._work_queue.get()
            if item is None:
                break
            self._handle_work_request(item)

    def serve_forever(self) -> int:
        exec_thread = threading.Thread(target=self._worker_loop, name="esur-worker-exec", daemon=True)
        exec_thread.start()
        try:
            while True:
                raw_line = sys.stdin.readline()
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except json.JSONDecodeError as exc:
                    self._respond_error("", f"無效的 JSON 請求：{exc}", code="invalid_json")
                    continue
                if not isinstance(req, dict):
                    self._respond_error("", "請求必須為 JSON 物件。", code="invalid_request")
                    continue
                req_id = str(req.get("request_id") or "")
                method = str(req.get("method") or "")

                if method == "health_check":
                    self._respond_ok(req_id, {"healthy": True, "worker_pid": os.getpid(), "loaded": self._loaded_runtime is not None})
                elif method == "cancel":
                    self._cancel_event.set()
                    self._respond_ok(req_id, {"cancelled": True, "worker_pid": os.getpid()})
                elif method == "shutdown":
                    self._cancel_event.set()
                    self._shutdown_event.set()
                    self._work_queue.put(None)
                    exec_thread.join(timeout=10.0)
                    self._unload_current()
                    self._respond_ok(req_id, {"shutdown": True, "worker_pid": os.getpid()})
                    return 0
                else:
                    self._work_queue.put(req)
        finally:
            self._cancel_event.set()
            self._shutdown_event.set()
            self._work_queue.put(None)
            exec_thread.join(timeout=5.0)
            self._unload_current()
        return 0


def _preload_native_frameworks() -> None:
    """Preload native C++/CUDA extensions on the main thread BEFORE any blocking stdin read.

    On Windows, importing PyTorch/CUDA DLLs concurrently while another thread is blocked in
    synchronous `ReadFile` on an anonymous stdin pipe can deadlock inside Windows CRT / DLL init.
    Preloading once at Worker startup completely eliminates that deadlock.
    """
    for mod_name in ("numpy", "pandas", "catboost", "torch", "tabpfn", "causilo"):
        try:
            with stage(f"import_{mod_name}"):
                mod = __import__(mod_name)
                if mod_name == "torch":
                    with stage("cuda_probe"):
                        _ = mod.cuda.is_available()
        except Exception:
            pass


def main() -> int:
    # Reserve real stdout strictly for JSON-Lines IPC; redirect library prints to stderr!
    ipc_out = sys.stdout
    sys.stdout = sys.stderr
    _preload_native_frameworks()
    server = WorkerServer(ipc_out, benchmark=sys.argv[1:] == ["--benchmark"])
    return server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
