"""ESUR Workbench GPUI Persistent Python Worker (Protocol v1.0).

Independent adapter wrapping `backend/backend.py`'s `Workbench` WITHOUT modifying
any existing Electron or research backend code.

Security & Lifecycle Guarantees:
- Only whitelisted structured operations are permitted (NO arbitrary code execution / shell).
- Strict request_id matching, protocol_version validation, and structured error reporting.
- Keeps loaded models warm in memory across repeated predictions (eliminating 5s restart overhead),
  while supporting explicit `unload_models`, `health_check`, `cancel_batch`, and graceful `shutdown`.
- Parent Rust `esur-runtime` owns the Windows Job Object and workspace/session lifecycle.
"""
from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import traceback

PROTOCOL_VERSION = "1.0"

HERE = Path(__file__).resolve().parent
WORKBENCH_ROOT = Path(os.environ.get("ESUR_WORKBENCH_ROOT", str(HERE.parent.parent))).resolve()

ALLOWED_RPC_METHODS = frozenset({
    "info",
    "refresh",
    "system_details",
    "open",
    "sample",
    "row",
    "preview_grid",
    "preview_image",
    "preview_text",
    "model",
    "model_details",
    "model_check_env",
    "model_unload",
    "model_set_context",
    "model_warm",
    "predict",
    "predict_manual",
    "predict_explanation",
    "predict_check_compatibility",
    "predict_batch",
    "predict_batch_cancel",
    "export_batch_prediction",
    "preview_archive",
    "confirm_archive",
    "import_model",
    "export_model",
    "delete_model",
    "calibration_file",
    "calibration",
    "compose_flow",
    "training_generate",
    "training_schema",
    "training_inspect",
    "training_features",
    "explore_info",
    "manual_inspect",
    "manual_clean_preview",
    "manual_clean_apply",
    "manual_split",
    "manual_train",
    "manual_save",
    "cleaning_preview",
    "cleaning_export",
    "autonomous_draft",
    "autonomous_start",
    "autonomous_change",
    "autonomous_bundle",
    "autonomous_goals",
    "autonomous_review",
    "autonomous_branch",
    "autonomous_wizard_prepare",
    "report_catalog",
    "deep_stage_file",
    "deep_workspace",
    "deep_send",
    "deep_resume",
    "deep_cancel",
    "deep_table_path",
    "deep_explore_draft",
    "deep_open_artifact",
    "deep_artifact_path",
    "deep_retry_export",
    "workspace_index",
    "workspace_tools",
    "workspace_import_skill",
    "workspace_run_skill",
    "workspace_prepare_analysis",
    "workspace_run_analysis",
    "workspace_cancel_analysis",
    "workspace_analysis_folder",
    "assistant_models",
    "assistant_training_analysis",
    "assistant_image",
    "connected_model_chat",
    "school_explanation",
})

_STDOUT_LOCK = threading.Lock()
_RAW_STDOUT = sys.stdout


def _emit(payload: dict) -> None:
    line = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    with _STDOUT_LOCK:
        _RAW_STDOUT.write(line + "\n")
        _RAW_STDOUT.flush()


def _emit_event(event: str, data: dict) -> None:
    _emit({
        "protocolVersion": PROTOCOL_VERSION,
        "type": "event",
        "event": event,
        "data": data,
    })


class PersistentWorkerServer:
    def __init__(self) -> None:
        self.started_monotonic = time.monotonic()
        self.workbench = None
        self._backend_mod = None
        self.demo_sampled = False
        self.request_count = 0
        self.active_model_id: str | None = None
        self._lock = threading.RLock()

    def _ensure_workbench(self):
        with self._lock:
            if self.workbench is not None:
                return self.workbench
            workspace = os.environ.get("ESUR_GPUI_WORKSPACE")
            if not workspace:
                local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
                workspace = str(local_app / "ESURWorkbench" / "gpui-workspace")
            os.environ["ESUR_ELECTRON_PRIVATE"] = workspace
            os.environ["ESUR_ELECTRON_TEST"] = "1"
            os.environ.setdefault("ESUR_WORKBENCH_CLEAN", "1")
            os.environ.setdefault("ESUR_WORKBENCH_OFFLINE", "1")
            os.environ.setdefault("NKUST_IAI_API_KEY", "")
            os.environ.setdefault("PYTHONUTF8", "1")

            # Support both repo layout and standalone RC1 deployment layout (`backend/`)
            candidate_paths = [
                WORKBENCH_ROOT / "backend" / "required_trainer_modules",
                WORKBENCH_ROOT / "backend" / "trainer_src",
                WORKBENCH_ROOT / "backend",
                WORKBENCH_ROOT / "python-trainer" / "src",
                WORKBENCH_ROOT,
            ]
            for p_obj in candidate_paths:
                if p_obj.is_dir():
                    p = str(p_obj)
                    if p not in sys.path:
                        sys.path.insert(0, p)

            with contextlib.redirect_stdout(sys.stderr):
                # In standalone RC1 deployment, ensure bundled public CDC/CMS ICD-10-CM
                # reference ZIPs (verified by SHA-256 in esur_desktop.contract) are seeded
                # into the user's writable %LOCALAPPDATA%\ESURWorkbench\reference\icd10cm
                # directory so every default-arg path works offline on fresh machines!
                bundled_icd_dir = WORKBENCH_ROOT / "resources" / "reference" / "icd10cm"
                if bundled_icd_dir.is_dir():
                    try:
                        import shutil
                        local_app = os.environ.get("LOCALAPPDATA")
                        target_icd = (Path(local_app) if local_app else Path.home()) / "ESURWorkbench" / "reference" / "icd10cm"
                        target_icd.mkdir(parents=True, exist_ok=True)
                        for zname in ("2014.zip", "2023.zip", "tabular-2014.zip", "tabular-2023.zip"):
                            src_z = bundled_icd_dir / zname
                            dst_z = target_icd / zname
                            if src_z.is_file() and not dst_z.is_file():
                                shutil.copy2(src_z, dst_z)
                    except Exception:
                        pass

                import backend as electron_backend
                from esur_desktop.model_runtime.r4_diagnostics import stage_sink

                stage_sink.set(lambda fields: _emit_event("r4_stage", fields))

                # Intercept backend.emit_json so streaming progress events forward cleanly to GPUI
                def _forward_backend_event(obj: dict) -> None:
                    if isinstance(obj, dict) and "event" in obj and "id" not in obj:
                        ev_name = str(obj.get("event", "backend"))
                        _emit_event(ev_name, obj)

                electron_backend.emit_json = _forward_backend_event
                self._backend_mod = electron_backend
                self.workbench = electron_backend.Workbench(event_sink=_forward_backend_event)
                self.active_model_id = self.workbench.active_model
            return self.workbench

    def handle_request(self, msg: dict) -> tuple[dict, bool]:
        req_id = msg.get("requestId")
        version = msg.get("protocolVersion")
        op = msg.get("operation")
        params = msg.get("params") or {}

        if version != PROTOCOL_VERSION:
            return (
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "requestId": req_id,
                    "ok": False,
                    "errorCode": "PROTOCOL_VERSION_MISMATCH",
                    "error": f"Unsupported protocol version: {version}",
                },
                False,
            )
        if not isinstance(op, str) or not op:
            return (
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "requestId": req_id,
                    "ok": False,
                    "errorCode": "INVALID_REQUEST",
                    "error": "Missing operation",
                },
                False,
            )
        if not isinstance(params, dict):
            return (
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "requestId": req_id,
                    "ok": False,
                    "errorCode": "INVALID_PARAMS",
                    "error": "params must be a JSON object",
                },
                False,
            )

        self.request_count += 1
        t0 = time.perf_counter()

        try:
            if op == "health_check":
                return self._ok(req_id, self._op_health(), t0), False

            if op == "shutdown":
                self._op_unload_all()
                return self._ok(req_id, {"shutdown": True}, t0), True

            if op == "unload_models":
                res = self._op_unload_all()
                return self._ok(req_id, res, t0), False

            if op == "predict_demo_case":
                res = self._op_predict_demo_case(params)
                return self._ok(req_id, res, t0), False

            if op == "predict_dataset_row":
                res = self._op_predict_dataset_row(params)
                return self._ok(req_id, res, t0), False

            if op == "predict_snapshot_batch":
                res = self._op_predict_snapshot_batch(params)
                return self._ok(req_id, res, t0), False

            if op == "check_prediction_eligibility":
                res = self._op_check_prediction_eligibility(params)
                return self._ok(req_id, res, t0), False

            if op == "rpc":
                method = params.get("method")
                rpc_params = params.get("params") or {}
                if not isinstance(method, str) or method not in ALLOWED_RPC_METHODS:
                    return (
                        {
                            "protocolVersion": PROTOCOL_VERSION,
                            "requestId": req_id,
                            "ok": False,
                            "errorCode": "FORBIDDEN_OPERATION",
                            "error": f"不允許的後端命令：{method}",
                        },
                        False,
                    )
                if not isinstance(rpc_params, dict):
                    raise ValueError("RPC params must be a JSON object")
                res = self._op_rpc(method, rpc_params)
                return self._ok(req_id, res, t0), False

            return (
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "requestId": req_id,
                    "ok": False,
                    "errorCode": "UNKNOWN_OPERATION",
                    "error": f"未知 Worker 操作：{op}",
                },
                False,
            )
        except ValueError as exc:
            return (
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "requestId": req_id,
                    "ok": False,
                    "errorCode": "VALIDATION_ERROR",
                    "error": str(exc),
                },
                False,
            )
        except Exception as exc:
            sys.stderr.write(traceback.format_exc() + "\n")
            sys.stderr.flush()
            return (
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "requestId": req_id,
                    "ok": False,
                    "errorCode": "INTERNAL_ERROR",
                    "error": f"Python Worker 執行錯誤：{exc}",
                },
                False,
            )

    def _ok(self, req_id, result, t0: float) -> dict:
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "requestId": req_id,
            "ok": True,
            "result": result,
            "workerElapsedMs": total_ms,
        }

    def _op_health(self) -> dict:
        loaded_models: list[str] = []
        if self.workbench is not None and hasattr(self.workbench, "model_manager"):
            mm = self.workbench.model_manager
            if hasattr(mm, "_loaded"):
                loaded_models = list(mm._loaded.keys())
        return {
            "ready": True,
            "pid": os.getpid(),
            "pythonVersion": sys.version.split()[0],
            "workbenchInitialized": self.workbench is not None,
            "loadedModels": loaded_models,
            "activeModelId": self.active_model_id,
            "requestCount": self.request_count,
            "uptimeSec": round(time.monotonic() - self.started_monotonic, 2),
        }

    def _op_unload_all(self) -> dict:
        with self._lock:
            unloaded = 0
            if self.workbench is not None and hasattr(self.workbench, "model_manager"):
                mm = self.workbench.model_manager
                if hasattr(mm, "_loaded"):
                    unloaded = len(mm._loaded)
                mm.unload_all()
            self.demo_sampled = False
            gc.collect()
            return {"unloadedCount": unloaded}

    def _op_predict_demo_case(self, params: dict) -> dict:
        case_id = params.get("id")
        if type(case_id) is not int or case_id not in (1, 2, 3):
            raise ValueError("人工範例編號僅允許 1、2 或 3。")
        t_init0 = time.perf_counter()
        app = self._ensure_workbench()
        with contextlib.redirect_stdout(sys.stderr):
            t_pre0 = time.perf_counter()
            # Ensure demo model is active and sample dataset is loaded once per warm session
            if not self.demo_sampled:
                app.sample({})
                self.demo_sampled = True
            # Verify demo model is selected when running A01-A03 synthetic demo cases
            if params.get("forceDemo", True):
                if getattr(app, "active_model", None) != "demo":
                    try:
                        app.model({"id": "demo"})
                    except Exception:
                        pass
            t_inf0 = time.perf_counter()
            defer_shap = bool(params.get("deferShap", False))
            result = app.predict({"position": case_id, "deferShap": defer_shap})
            t_end = time.perf_counter()
        self.active_model_id = result.get("modelId") or "demo"
        return {
            "id": case_id,
            "prediction": result,
            "timing": {
                "initMs": round((t_pre0 - t_init0) * 1000.0, 2),
                "preprocessMs": round((t_inf0 - t_pre0) * 1000.0, 2),
                "inferenceMs": round((t_end - t_inf0) * 1000.0, 2),
                "totalMs": round((t_end - t_init0) * 1000.0, 2),
            },
        }

    def _sync_active_model(self, app, model_id: str | None) -> str:
        if model_id and getattr(app, "active_model", None) != model_id:
            app.model({"id": model_id})
            self.active_model_id = model_id
        return app.active_model

    def _evaluate_eligibility(
        self,
        app,
        *,
        model_id: str | None,
        source_kind: str,
        csv_path: Path | None = None,
        fields: dict | None = None,
        synthetic_authorized: bool = False,
    ) -> dict:
        """Authoritative unified eligibility validator shared by UI preflight and actual inference."""
        resolved_model_id = str(model_id or getattr(app, "active_model", "") or "")
        if not resolved_model_id:
            return {
                "status": "model_not_ready",
                "canPredict": False,
                "compatible": False,
                "modelId": "",
                "totalRows": 0,
                "missingRequiredFields": [],
                "missingOptionalFields": [],
                "invalidTypeFields": [],
                "warnings": [],
                "errors": ["尚未選用預測模型。"],
                "reason": "尚未選用預測模型。",
                "syntheticAuthorized": False,
            }

        try:
            self._sync_active_model(app, resolved_model_id)
        except Exception as exc:
            return {
                "status": "model_not_ready",
                "canPredict": False,
                "compatible": False,
                "modelId": resolved_model_id,
                "totalRows": 0,
                "missingRequiredFields": [],
                "missingOptionalFields": [],
                "invalidTypeFields": [],
                "warnings": [],
                "errors": [str(exc)],
                "reason": f"無法切換至模型 {resolved_model_id}：{exc}",
                "syntheticAuthorized": False,
            }

        # Inspect model readiness (usable, context, runtime, package validity)
        model_meta = None
        try:
            info = app.info({})
            for m in info.get("models") or []:
                if m.get("id") == resolved_model_id:
                    model_meta = m
                    break
        except Exception:
            model_meta = None

        is_builtin_demo = resolved_model_id == "demo"
        is_demo_model = is_builtin_demo or bool((model_meta or {}).get("demo"))
        if model_meta is not None:
            validation = model_meta.get("validation") or {}
            if validation.get("valid") is False:
                return {
                    "status": "invalid_model_package",
                    "canPredict": False,
                    "compatible": False,
                    "modelId": resolved_model_id,
                    "totalRows": 0,
                    "missingRequiredFields": [],
                    "missingOptionalFields": [],
                    "invalidTypeFields": [],
                    "warnings": [],
                    "errors": [model_meta.get("statusDetail") or "模型套件驗證失敗"],
                    "reason": model_meta.get("statusDetail") or "模型套件無效或損毀。",
                    "syntheticAuthorized": False,
                }
            rt = model_meta.get("runtime") or {}
            env_info = model_meta.get("environment") or {}
            ctx_info = env_info.get("context") or {}
            if rt.get("contextRequired") and not ctx_info.get("ready", False):
                return {
                    "status": "missing_context",
                    "canPredict": False,
                    "compatible": False,
                    "modelId": resolved_model_id,
                    "totalRows": 0,
                    "missingRequiredFields": [],
                    "missingOptionalFields": [],
                    "invalidTypeFields": [],
                    "warnings": [],
                    "errors": [ctx_info.get("detail") or "缺少推論上下文"],
                    "reason": ctx_info.get("detail") or "此模型需要綁定推論上下文才能執行預測。",
                    "syntheticAuthorized": False,
                }
            if model_meta.get("usable") is False:
                env_st = str(model_meta.get("environmentStatus") or "")
                st_code = "missing_runtime" if env_st and env_st != "ready" else "model_not_ready"
                detail = model_meta.get("statusDetail") or model_meta.get("statusLabel") or "模型尚未就緒"
                return {
                    "status": st_code,
                    "canPredict": False,
                    "compatible": False,
                    "modelId": resolved_model_id,
                    "totalRows": 0,
                    "missingRequiredFields": [],
                    "missingOptionalFields": [],
                    "invalidTypeFields": [],
                    "warnings": [],
                    "errors": [detail],
                    "reason": detail,
                    "syntheticAuthorized": False,
                }

        # Strict Demo vs Formal model authorization (P0-4):
        # Built-in `demo` model NEVER accepts arbitrary user-imported files unless explicitly authorized
        # as synthetic demo/test fixture or manual form! Synthetic exemption NEVER applies to formal models.
        # Explicitly imported `.esurmodel` packages (e.g. R4-A1-Optimized-Synthetic) validate via their schema.
        effective_synth_auth = bool(synthetic_authorized and is_demo_model)
        if is_builtin_demo and source_kind in ("batch_dataset", "dataset_row"):
            if not effective_synth_auth:
                msg = "請選擇已驗收的模型來預測匯入的資料。人工示範模型僅適用於內建範例、手動人工案例或明確授權的人工驗收測試模式。"
                return {
                    "status": "demo_only",
                    "canPredict": False,
                    "compatible": False,
                    "modelId": resolved_model_id,
                    "totalRows": 0,
                    "missingRequiredFields": [],
                    "missingOptionalFields": [],
                    "invalidTypeFields": [],
                    "warnings": [],
                    "errors": [msg],
                    "reason": msg,
                    "syntheticAuthorized": False,
                }

        # Validate tabular CSV/XLSX input directly via the EXACT loader used by predict_snapshot_batch!
        if csv_path is not None:
            if not csv_path.is_file():
                return {
                    "status": "validation_failed",
                    "canPredict": False,
                    "compatible": False,
                    "modelId": resolved_model_id,
                    "totalRows": 0,
                    "missingRequiredFields": [],
                    "missingOptionalFields": [],
                    "invalidTypeFields": [],
                    "warnings": [],
                    "errors": [f"找不到資料檔案：{csv_path}"],
                    "reason": "找不到資料檔案。",
                    "syntheticAuthorized": effective_synth_auth,
                }
            frame = app._load_generic_table(csv_path, cache=False)
            total_rows = int(len(frame))
            if total_rows == 0:
                return {
                    "status": "validation_failed",
                    "canPredict": False,
                    "compatible": False,
                    "modelId": resolved_model_id,
                    "totalRows": 0,
                    "missingRequiredFields": [],
                    "missingOptionalFields": [],
                    "invalidTypeFields": [],
                    "warnings": [],
                    "errors": ["預測資料沒有任何資料列。"],
                    "reason": "預測資料沒有任何資料列。",
                    "syntheticAuthorized": effective_synth_auth,
                }
            checked = app.model_manager.validate_input(frame, model_id=resolved_model_id)
            cd = checked.to_dict()
            missing_req = list(cd.get("missingColumns") or [])
            missing_opt = list(cd.get("optionalMissingColumns") or [])
            errs = list(cd.get("errors") or [])
            warns = list(cd.get("warnings") or [])
            if not checked.ok or missing_req or errs:
                status_str = "missing_required_fields" if missing_req else "invalid_data_types"
                reason = (
                    f"缺少模型必要欄位（{len(missing_req)} 項）：{'、'.join(missing_req[:6])}"
                    if missing_req
                    else (errs[0] if errs else "資料格式與模型不相容。")
                )
                return {
                    "status": status_str,
                    "canPredict": False,
                    "compatible": False,
                    "modelId": resolved_model_id,
                    "totalRows": total_rows,
                    "missingRequiredFields": missing_req,
                    "missingOptionalFields": missing_opt,
                    "invalidTypeFields": [],
                    "warnings": warns,
                    "errors": errs or [reason],
                    "reason": reason,
                    "syntheticAuthorized": effective_synth_auth,
                }
            if effective_synth_auth:
                status_str = "synthetic_test_mode"
                reason = f"人工驗收測試模式已授權（共 {total_rows} 筆 · 欄位相容）"
            elif warns:
                status_str = "ready_with_warnings"
                reason = f"欄位相容，但有 {len(warns)} 項注意事項（共 {total_rows} 筆）"
            elif missing_opt:
                status_str = "missing_optional_fields"
                reason = f"欄位相容（缺 {len(missing_opt)} 個可選欄位，將依模型缺值規則處理 · 共 {total_rows} 筆）"
            else:
                status_str = "ready"
                reason = f"欄位相容，可執行推論（共 {total_rows} 筆）"
            return {
                "status": status_str,
                "canPredict": True,
                "compatible": True,
                "modelId": resolved_model_id,
                "totalRows": total_rows,
                "missingRequiredFields": [],
                "missingOptionalFields": missing_opt,
                "invalidTypeFields": [],
                "warnings": warns,
                "errors": [],
                "reason": reason,
                "syntheticAuthorized": effective_synth_auth,
            }

        # Single-row / manual form readiness check
        return {
            "status": "synthetic_test_mode" if effective_synth_auth else "ready",
            "canPredict": True,
            "compatible": True,
            "modelId": resolved_model_id,
            "totalRows": 1 if fields is not None else 0,
            "missingRequiredFields": [],
            "missingOptionalFields": [],
            "invalidTypeFields": [],
            "warnings": [],
            "errors": [],
            "reason": "模型已就緒，可執行單筆推論。",
            "syntheticAuthorized": effective_synth_auth,
        }

    def _op_check_prediction_eligibility(self, params: dict) -> dict:
        app = self._ensure_workbench()
        model_id = params.get("modelId")
        source_kind = str(params.get("sourceKind") or "batch_dataset")
        csv_path_str = params.get("csvPath")
        csv_path = Path(csv_path_str) if isinstance(csv_path_str, str) and csv_path_str.strip() else None
        synthetic_authorized = bool(params.get("syntheticAuthorized", False))
        with contextlib.redirect_stdout(sys.stderr):
            return self._evaluate_eligibility(
                app,
                model_id=model_id,
                source_kind=source_kind,
                csv_path=csv_path,
                synthetic_authorized=synthetic_authorized,
            )

    def _op_predict_dataset_row(self, params: dict) -> dict:
        """Predicts a single record using live edited field values from GPUI's DatasetStore
        or Manual Form, preserving exact StableRowId and never reading stale raw CSV rows."""
        fields = params.get("fields")
        if not isinstance(fields, dict):
            raise ValueError("predict_dataset_row 必須提供欄位字典 fields。")
        stable_row_id = params.get("stableRowId")
        if stable_row_id is not None and (type(stable_row_id) is not int or stable_row_id < 1):
            raise ValueError("stableRowId 必須為正整數或 null。")
        requested_model = params.get("modelId")
        allow_demo = bool(params.get("allowDemo", False))
        synthetic_authorized = bool(params.get("syntheticAuthorized", allow_demo))
        source_kind = str(params.get("sourceKind") or ("dataset_row" if stable_row_id is not None else "manual_form"))
        defer_shap = bool(params.get("deferShap", False))
        source_label = params.get("sourceLabel")
        explicit_all_missing = bool(params.get("explicitAllMissing", False))

        # P0-3 Backend Defense-in-Depth: reject completely empty manual form unless explicitly confirmed!
        non_empty_count = sum(
            1 for v in fields.values() if v is not None and str(v).strip() != ""
        )
        if source_kind == "manual_form" and non_empty_count == 0 and not explicit_all_missing:
            raise ValueError("手動輸入表單為空白，無法執行預測。請先輸入欄位數值或帶入人工範例欄位。")

        t_init0 = time.perf_counter()
        app = self._ensure_workbench()
        with contextlib.redirect_stdout(sys.stderr):
            t_pre0 = time.perf_counter()
            elig = self._evaluate_eligibility(
                app,
                model_id=str(requested_model) if requested_model else None,
                source_kind=source_kind,
                fields=fields,
                synthetic_authorized=synthetic_authorized,
            )
            if not elig.get("canPredict"):
                raise ValueError(elig.get("reason") or "目前模型與資料不符合推論資格。")
            str_fields = {str(k): ("" if v is None else str(v)) for k, v in fields.items()}
            t_inf0 = time.perf_counter()
            standalone_demo = bool(
                source_kind in ("manual_form", "synthetic_fixture") or elig.get("syntheticAuthorized")
            )
            result = app.predict_manual({
                "fields": str_fields,
                "sourcePosition": stable_row_id,
                "standalone": standalone_demo,
                "deferShap": defer_shap,
            })
            t_end = time.perf_counter()
        if isinstance(source_label, str) and source_label:
            result["sourceLabel"] = source_label
        if stable_row_id is not None:
            result["rowId"] = stable_row_id
            result["position"] = stable_row_id
        self.active_model_id = result.get("modelId") or app.active_model
        return {
            "prediction": result,
            "timing": {
                "initMs": round((t_pre0 - t_init0) * 1000.0, 2),
                "preprocessMs": round((t_inf0 - t_pre0) * 1000.0, 2),
                "inferenceMs": round((t_end - t_inf0) * 1000.0, 2),
                "totalMs": round((t_end - t_init0) * 1000.0, 2),
            },
        }

    def _op_predict_snapshot_batch(self, params: dict) -> dict:
        """Runs authoritative full-dataset batch prediction against a live managed CSV/XLSX
        snapshot (reflecting all user edits and active filters) while preserving StableRowId
        mapping in both preview rows and `export_batch_prediction` CSV output."""
        from dataclasses import replace
        from uuid import uuid4

        csv_path_str = params.get("csvPath")
        if not isinstance(csv_path_str, str) or not csv_path_str.strip():
            raise ValueError("predict_snapshot_batch 必須提供 csvPath。")
        csv_path = Path(csv_path_str)
        temporary = bool(params.get("temporary", False))
        filename = str(params.get("filename") or csv_path.name)
        stable_row_ids = params.get("stableRowIds")
        requested_model = params.get("modelId")
        synthetic_authorized = bool(params.get("syntheticAuthorized", params.get("allowDemo", False)))
        job_id = str(params.get("jobId") or uuid4().hex[:12])
        max_preview = 2000

        app = self._ensure_workbench()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                elig = self._evaluate_eligibility(
                    app,
                    model_id=str(requested_model) if requested_model else None,
                    source_kind="batch_dataset",
                    csv_path=csv_path,
                    synthetic_authorized=synthetic_authorized,
                )
                if not elig.get("canPredict"):
                    raise ValueError(elig.get("reason") or "此資料檔與目前模型不相容，已阻止批次推論。")

                model_id = app._ensure_demo_allowed(allow_demo=bool(elig.get("syntheticAuthorized")))
                request_rev = app._invalidate_analysis()
                import_rev = app.import_revision
                frame = app._load_generic_table(csv_path, cache=False)
                if frame.empty:
                    raise ValueError("預測資料沒有資料列。")

                total_rows = len(frame)
                row_id_list: list[int] | None = None
                if isinstance(stable_row_ids, list) and len(stable_row_ids) == total_rows:
                    row_id_list = [int(x) for x in stable_row_ids]

                def emit_progress(completed: int, total: int) -> None:
                    _emit_event("batch_progress", {
                        "event": "batch_progress",
                        "jobId": job_id,
                        "modelId": model_id,
                        "completed": completed,
                        "total": total,
                        "done": False,
                    })

                try:
                    outcome = app.model_manager.predict_batch(
                        frame,
                        model_id=model_id,
                        start_row_id=1,
                        on_progress=emit_progress,
                    )
                finally:
                    _emit_event("batch_progress", {
                        "event": "batch_progress",
                        "jobId": job_id,
                        "modelId": model_id,
                        "completed": total_rows,
                        "total": total_rows,
                        "done": True,
                    })

                preds = list(outcome.predictions)
                if row_id_list is not None:
                    preds = [
                        replace(item, row_id=row_id_list[i])
                        for i, item in enumerate(preds)
                    ]
                    outcome = replace(outcome, predictions=tuple(preds))

                total = len(preds)
                positives = sum(1 for item in preds if item.positive)
                preview_cols = [
                    col for col in outcome.preview_columns if col in frame.columns
                ] or list(frame.columns[:4])

                with app._analysis_lock:
                    if request_rev != app._analysis_revision or app.active_model != model_id:
                        raise ValueError("預測來源已變更，請重新執行。")
                    app._last_batch = {
                        "frame": frame.reset_index(drop=True),
                        "revision": import_rev,
                        "outcome": outcome,
                        "filename": filename,
                    }

                from esur_desktop.model_runtime import score_type_label

                shown = min(total, max_preview)
                rows = []
                for idx in range(shown):
                    item = preds[idx]
                    raw_row = frame.iloc[idx]
                    rid_int = int(item.row_id) if isinstance(item.row_id, int) else idx + 1
                    row_payload = {
                        "position": idx + 1,
                        "rowId": item.row_id,
                        "stableRowId": rid_int,
                        "score": item.score,
                        "scoreType": item.score_type,
                        "scoreTypeLabel": score_type_label(item.score_type),
                        "threshold": item.threshold,
                        "prediction": item.prediction,
                        "label": item.label,
                        "positive": item.positive,
                        "route": item.route,
                        "routeLabel": item.route_label,
                        "decisionMethod": item.decision_method,
                        "decisionReason": item.decision_reason,
                        "finalStage": item.final_stage,
                        "selectedEngines": list(item.selected_engines),
                        "stages": [stage.to_dict() for stage in item.stages],
                        "warnings": list(item.warnings),
                        "values": {col: str(raw_row[col]) for col in preview_cols},
                    }
                    rows.append(row_payload)

                self.active_model_id = outcome.model_id
                return {
                    "jobId": job_id,
                    "model": outcome.model_name,
                    "modelId": outcome.model_id,
                    "modelVersion": outcome.model_version,
                    "filename": filename,
                    "threshold": outcome.threshold,
                    "multipleThresholds": outcome.multiple_thresholds,
                    "supportsProbability": outcome.supports_probability,
                    "total": total,
                    "positives": positives,
                    "negatives": total - positives,
                    "truncated": total > max_preview,
                    "shown": shown,
                    "previewColumns": preview_cols,
                    "supportsShap": outcome.supports_shap,
                    "elapsedMs": round(outcome.elapsed_ms, 2),
                    "warnings": list(outcome.warnings),
                    "metadata": dict(outcome.metadata) if outcome.metadata else {},
                    "rows": rows,
                }
        finally:
            if temporary:
                try:
                    csv_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _op_rpc(self, method: str, rpc_params: dict):
        t0 = time.perf_counter()
        app = self._ensure_workbench()
        # Look up method using backend.COMMANDS dispatch table so behavior matches Electron 1:1
        with contextlib.redirect_stdout(sys.stderr):
            electron_backend = self._backend_mod
            if electron_backend is None:
                import backend as electron_backend
                self._backend_mod = electron_backend

            if method not in electron_backend.COMMANDS:
                raise ValueError(f"後端未實作命令：{method}")
            handler = getattr(app, method, None)
            if handler is None or not callable(handler):
                raise ValueError(f"後端命令不可呼叫：{method}")
            if method == "sample":
                self.demo_sampled = True
            elif method in ("open", "delete_model", "model_unload"):
                self.demo_sampled = False
            result = handler(rpc_params)
            if method == "model" and isinstance(result, dict):
                self.active_model_id = result.get("id")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "method": method,
            "data": result,
            "elapsedMs": elapsed_ms,
        }


def main() -> None:
    server = PersistentWorkerServer()
    # Emit ready banner immediately (before importing heavy ML libraries!) so Rust knows IPC is live
    _emit({
        "protocolVersion": PROTOCOL_VERSION,
        "type": "ready",
        "pid": os.getpid(),
        "pythonVersion": sys.version.split()[0],
    })

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _emit({
                "protocolVersion": PROTOCOL_VERSION,
                "requestId": None,
                "ok": False,
                "errorCode": "MALFORMED_JSON",
                "error": f"JSON 解析失敗：{exc}",
            })
            continue
        if not isinstance(msg, dict):
            _emit({
                "protocolVersion": PROTOCOL_VERSION,
                "requestId": None,
                "ok": False,
                "errorCode": "INVALID_REQUEST",
                "error": "請求必須為 JSON 物件",
            })
            continue

        reply, should_exit = server.handle_request(msg)
        _emit(reply)
        if should_exit:
            break

    logging.shutdown()


if __name__ == "__main__":
    main()
