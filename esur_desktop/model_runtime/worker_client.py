"""Controlled subprocess client for Workbench's external Python inference Worker (JSON-Lines IPC)."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
import json
import os
from pathlib import Path
import subprocess
import threading
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from .base import ModelRuntimeError, PredictionCancelledError
from .validation import is_valid_python_executable_path


ProgressCallback = Callable[[int, int], None]
WORKER_SCRIPT_PATH = Path(__file__).resolve().parent / "worker_server.py"
R4_SINGLE_TIMEOUT = 1800.0
R4_BATCH_CHUNK_SIZE = 64
R4_BATCH_PROGRESS_TIMEOUT = 2 * R4_SINGLE_TIMEOUT + 120
R4_BATCH_MAX_TIMEOUT = 7 * 24 * 60 * 60


def r4_batch_timeout(rows: int, chunk_size: int = R4_BATCH_CHUNK_SIZE) -> float:
    """Bound a batch by its chunk count, allowing both model branches per chunk."""
    chunks = max(1, (max(0, rows) + max(1, chunk_size) - 1) // max(1, chunk_size))
    return min(R4_BATCH_MAX_TIMEOUT, max(3600.0, chunks * R4_BATCH_PROGRESS_TIMEOUT))


class ExternalWorkerError(ModelRuntimeError):
    """Raised when the external inference Worker fails to start, crashes, or returns an error."""


class ExternalWorkerClient:
    """Manages one isolated external Python Worker subprocess via stdin/stdout JSON-Lines IPC."""

    def __init__(
        self,
        *,
        runtime_id: str,
        python_executable: Path,
        engine: str,
        default_timeout: float = 600.0,
        on_diagnostic: Callable[[dict[str, Any]], None] | None = None,
        benchmark: bool = False,
    ) -> None:
        self.runtime_id = runtime_id
        self.python_executable = Path(python_executable)
        self.engine = engine
        self.default_timeout = float(default_timeout)
        self._on_diagnostic = on_diagnostic
        self._benchmark = benchmark
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._pending: dict[str, tuple[Future[dict[str, Any]], ProgressCallback | None]] = {}
        self._stderr_tail: deque[str] = deque(maxlen=60)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._worker_pid: int | None = None

    @property
    def worker_pid(self) -> int | None:
        return self._worker_pid

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, *, timeout: float = 30.0) -> dict[str, Any]:
        """Launch the Workbench-owned worker_server.py in the authorized external Python interpreter."""
        with self._lock:
            if self.is_running:
                return self.runtime_info(timeout=timeout)
            ok, err = is_valid_python_executable_path(self.python_executable)
            if not ok:
                raise ExternalWorkerError(f"無法啟動外部推論 Worker：{err}")
            if not WORKER_SCRIPT_PATH.is_file():
                raise ExternalWorkerError("找不到 ESUR Workbench 內建外部推論 Worker 腳本。")

            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            env["TABPFN_DISABLE_TELEMETRY"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            if self._on_diagnostic is not None:
                env["ESUR_R4_STAGE_EVENTS"] = "1"
            # Do not inherit stale PYTHONPATH that might conflict with isolated runtime
            env.pop("PYTHONPATH", None)

            self._stderr_tail.clear()
            try:
                self._proc = subprocess.Popen(
                    [str(self.python_executable), "-u", "-B", "-X", "utf8", str(WORKER_SCRIPT_PATH),
                     *(["--benchmark"] if self._benchmark else [])],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    shell=False,
                    env=env,
                )
            except OSError as exc:
                self._proc = None
                raise ExternalWorkerError(f"啟動外部推論 Worker 失敗：{exc}") from exc

            self._worker_pid = int(self._proc.pid)
            self._stdout_thread = threading.Thread(
                target=self._read_stdout_loop,
                args=(self._proc,),
                name=f"esur-worker-stdout-{self._worker_pid}",
                daemon=True,
            )
            self._stderr_thread = threading.Thread(
                target=self._read_stderr_loop,
                args=(self._proc,),
                name=f"esur-worker-stderr-{self._worker_pid}",
                daemon=True,
            )
            self._stdout_thread.start()
            self._stderr_thread.start()

        try:
            init_resp = self.call(
                "initialize",
                {"runtime_id": self.runtime_id, "engine": self.engine},
                timeout=timeout,
            )
            if isinstance(init_resp.get("worker_pid"), int):
                self._worker_pid = int(init_resp["worker_pid"])
            return init_resp
        except Exception:
            self.kill()
            raise

    def _read_stderr_loop(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            while True:
                line = stream.readline()
                if not line:
                    break
                cleaned = line.rstrip()
                if cleaned.startswith("ESUR_R4_STAGE "):
                    if self._on_diagnostic is not None:
                        try:
                            self._on_diagnostic(json.loads(cleaned.removeprefix("ESUR_R4_STAGE ")))
                        except Exception:
                            pass
                    continue
                if cleaned:
                    self._stderr_tail.append(cleaned)
        except Exception:
            pass

    def _read_stdout_loop(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            while True:
                raw_line = stream.readline()
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    self._stderr_tail.append(f"[non-json-stdout] {line[:200]}")
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("event") == "progress":
                    req_id = str(msg.get("request_id") or "")
                    with self._lock:
                        entry = self._pending.get(req_id)
                    if entry is not None and entry[1] is not None:
                        try:
                            entry[1](int(msg.get("done", 0)), int(msg.get("total", 0)))
                        except Exception:
                            pass
                    continue
                resp_id = str(msg.get("response_id") or "")
                if resp_id:
                    with self._lock:
                        entry = self._pending.pop(resp_id, None)
                    if entry is not None and not entry[0].done():
                        entry[0].set_result(msg)
        finally:
            rc = proc.poll()
            crash_msg = f"外部推論 Worker 異常終止（退出碼：{rc}）。"
            with self._lock:
                if self._proc is proc:
                    pending_items = list(self._pending.values())
                    self._pending.clear()
                else:
                    pending_items = []
            for fut, _ in pending_items:
                if not fut.done():
                    fut.set_exception(ExternalWorkerError(crash_msg))

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        terminate_on_timeout: bool = True,
        progress_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send one JSON-Lines RPC request and await the matching response_id."""
        if not self.is_running:
            raise ExternalWorkerError("外部推論 Worker 尚未啟動或已終止。")
        proc = self._proc
        assert proc is not None and proc.stdin is not None

        last_progress = [monotonic()]
        if progress_timeout is not None:
            forward_progress = on_progress

            def on_progress(done: int, total: int) -> None:
                last_progress[0] = monotonic()
                if forward_progress is not None:
                    forward_progress(done, total)

        req_id = uuid4().hex
        fut: Future[dict[str, Any]] = Future()
        with self._lock:
            self._pending[req_id] = (fut, on_progress)

        payload = {
            "request_id": req_id,
            "method": method,
            "params": params or {},
        }
        try:
            line = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
            with self._write_lock:
                proc.stdin.write(line)
                proc.stdin.flush()
        except OSError as exc:
            with self._lock:
                self._pending.pop(req_id, None)
            raise ExternalWorkerError(f"無法傳送指令至外部推論 Worker：{exc}") from exc

        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        deadline = monotonic() + effective_timeout
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self.kill()
                raise PredictionCancelledError("已取消多筆預測。")
            remaining = deadline - monotonic()
            if progress_timeout is not None and monotonic() - last_progress[0] >= progress_timeout:
                with self._lock:
                    self._pending.pop(req_id, None)
                if terminate_on_timeout:
                    self.kill()
                raise ExternalWorkerError(f"外部推論 Worker 執行「{method}」超過 {progress_timeout:g} 秒未回報進度。")
            if remaining <= 0:
                with self._lock:
                    self._pending.pop(req_id, None)
                if terminate_on_timeout:
                    self.kill()
                raise ExternalWorkerError(f"外部推論 Worker 執行「{method}」逾時（超過 {effective_timeout:g} 秒）。")
            try:
                response = fut.result(timeout=min(0.1, remaining))
                break
            except TimeoutError:
                continue

        if not response.get("ok"):
            code = str(response.get("code") or "")
            err_msg = str(response.get("error") or "外部推論 Worker 執行失敗。")
            if code == "cancelled":
                raise PredictionCancelledError(err_msg)
            raise ExternalWorkerError(err_msg)
        result = response.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def health_check(self, *, timeout: float = 10.0) -> dict[str, Any]:
        return self.call("health_check", timeout=timeout, terminate_on_timeout=False)

    def runtime_info(self, *, timeout: float = 15.0) -> dict[str, Any]:
        return self.call("runtime_info", timeout=timeout)

    def load_model(
        self,
        *,
        model_id: str,
        bundle_root: Path,
        effective_device: str,
        context_dir: Path | None = None,
        timeout: float = 600.0,
        execution_profile: str | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "load_model",
            {
                "engine": self.engine,
                "model_id": model_id,
                "bundle_root": str(Path(bundle_root).resolve()),
                "effective_device": effective_device,
                "context_dir": str(Path(context_dir).resolve()) if context_dir is not None else None,
                "execution_profile": execution_profile,
            },
            timeout=timeout,
        )

    def validate_input(self, records: dict[str, Any] | list[dict[str, Any]], *, timeout: float = 60.0) -> dict[str, Any]:
        return self.call("validate_input", {"records": records}, timeout=timeout)

    def predict(self, record: dict[str, Any], *, timeout: float = R4_SINGLE_TIMEOUT) -> dict[str, Any]:
        return self.call("predict", {"records": record}, timeout=timeout)

    def predict_batch(
        self,
        records: list[dict[str, Any]],
        *,
        calibration: bool = False,
        chunk_size: int = 64,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "predict_batch",
            {"records": records, "chunk_size": int(chunk_size), "calibration": calibration},
            timeout=r4_batch_timeout(len(records), chunk_size) if timeout is None else timeout,
            on_progress=on_progress,
            cancel_event=cancel_event,
            progress_timeout=R4_BATCH_PROGRESS_TIMEOUT,
        )

    def cancel(self, *, timeout: float = 5.0) -> dict[str, Any]:
        if not self.is_running:
            return {"cancelled": False}
        return self.call("cancel", timeout=timeout)

    def unload_model(self, *, timeout: float = 30.0) -> dict[str, Any]:
        if not self.is_running:
            return {"unloaded": True}
        return self.call("unload_model", timeout=timeout)

    def shutdown(self, *, timeout: float = 10.0) -> None:
        with self._lock:
            proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                self.call("shutdown", timeout=timeout)
                proc.wait(timeout=timeout)
            except Exception:
                self.kill()
                return
        with self._lock:
            self._proc = None
            self._worker_pid = None

    def kill(self) -> None:
        with self._lock:
            proc = self._proc
            real_pid = self._worker_pid
            self._proc = None
            self._worker_pid = None
            pending_items = list(self._pending.values())
            self._pending.clear()
        for fut, _ in pending_items:
            if not fut.done():
                fut.set_exception(ExternalWorkerError("外部推論 Worker 已終止。"))
        if proc is None:
            return
        # Terminate both launcher shim and actual child worker process (e.g. uv venv trampoline on Windows)
        if os.name == "nt" and proc.poll() is None:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
            except Exception:
                pass
        if real_pid is not None and real_pid != proc.pid:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(real_pid)],
                        capture_output=True,
                        timeout=5.0,
                        check=False,
                    )
                else:
                    os.kill(real_pid, 9)
            except Exception:
                pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
