"""Local, line-delimited JSON bridge to the ESUR Python model code."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
from shutil import copyfile, rmtree
import sys
from tempfile import TemporaryDirectory
import threading
from uuid import uuid4
import pandas as pd

from backend_autonomous import AutonomousMixin
from backend_cleaning import (
    CLEANING_CV_LABELS,
    CLEANING_REASON_LABELS,
    CleaningMixin,
    format_cleaning_report,
)
from backend_deep import DeepMixin
from backend_logging import log_unhandled_command_error, setup_backend_logger
from backend_manual import ManualMixin
from esur_desktop import (
    autonomous_training,
    contract,
    demo,
    explanation,
    exploration_features,
    generic_data_tools,
    iai,
    inference,
    k4_data,
    prepared_quality,
    prepared_training,
    registry,
    testset,
)
from esur_desktop.model_runtime import (
    ModelManager,
    ModelRuntimeError,
    PredictionCancelledError,
    score_type_label,
)
from esur_desktop.workspace_operations import WorkspaceOperations
from esur_desktop.file_revision import file_revision
from file_preview import Grid, LocalPreview, StreamingCases, is_legacy_raw_csv
from school_agent import MAX_PREDICTION_ROWS, SchoolAgent, search_knowledge


_STDOUT_LOCK = threading.Lock()


def emit_json(payload):
    with _STDOUT_LOCK:
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


CATEGORY_SUGGESTIONS = {
    "psex": ("1", "2"),
    "TRI_triageid": ("1", "2", "3", "4", "5"),
}


def number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def feature_catalog():
    for name in contract.FEATURE_ORDER:
        group, sources = contract.feature_origin(name)
        yield {
            "name": name,
            "label": contract.field_label(name) if name in contract.RAW_ORDER else name,
            "group": group,
            "sources": list(sources),
        }


def raw_field_catalog():
    for name in contract.RAW_ORDER:
        if name in contract.NUMERICAL:
            kind = "numeric"
            options = None
        elif name in contract.BINARY:
            kind = "binary"
            options = ["0", "1"]
        else:
            kind = "categorical"
            options = list(CATEGORY_SUGGESTIONS[name]) if name in CATEGORY_SUGGESTIONS else None
        item = {
            "name": name,
            "label": contract.field_label(name),
            "group": contract.raw_group(name),
            "kind": kind,
        }
        if options is not None:
            item["options"] = options
        yield item


class _ElectronPdfBridge:
    """Coordinate reverse-RPC HTML-to-PDF rendering via Electron Chromium, with pure-Python fallback."""

    def __init__(self, emit_event):
        self._emit_event = emit_event
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[threading.Event, dict]] = {}

    def complete(self, job_id: str, ok: bool, error: str = "") -> None:
        with self._lock:
            entry = self._pending.get(job_id)
        if entry is None:
            return
        event, result = entry
        result["ok"] = bool(ok)
        result["error"] = error
        event.set()

    def render(self, html_content: str, output_path: Path) -> int:
        if self._emit_event is None or os.environ.get("ESUR_PDF_ELECTRON") != "1":
            return generic_data_tools.render_html_to_pdf_pure(html_content, output_path)
        import pypdfium2 as pdfium

        output_path.parent.mkdir(parents=True, exist_ok=True)
        job_id = uuid4().hex
        event = threading.Event()
        result: dict = {}
        with self._lock:
            self._pending[job_id] = (event, result)
        try:
            self._emit_event({
                "event": "render_pdf",
                "jobId": job_id,
                "html": html_content,
                "outputPath": str(output_path),
            })
            if not event.wait(timeout=30.0) or not result.get("ok") or not output_path.is_file():
                return generic_data_tools.render_html_to_pdf_pure(html_content, output_path)
            doc = pdfium.PdfDocument(str(output_path))
            try:
                pages = len(doc)
            finally:
                doc.close()
            if pages < 1:
                return generic_data_tools.render_html_to_pdf_pure(html_content, output_path)
            return pages
        finally:
            with self._lock:
                self._pending.pop(job_id, None)


class Workbench(CleaningMixin, AutonomousMixin, DeepMixin, ManualMixin):
    def __init__(self, *, event_sink=None):
        override = os.environ.get("ESUR_ELECTRON_PRIVATE")
        self.clean = True
        local = Path(os.environ.get("LOCALAPPDATA", "."))
        workspace_name = "offline-workspace" if os.environ.get("ESUR_WORKBENCH_OFFLINE") == "1" else "workspace"
        private_base = (
            Path(override)
            if override and os.environ.get("ESUR_ELECTRON_TEST") == "1"
            else local / "ESURWorkbench" / workspace_name
        )
        self._private_base = private_base
        self._inspection = None
        self._calibration_data = None
        self._calibration = None
        self._log_dir = private_base / "logs"
        self.logger = setup_backend_logger(self._log_dir)
        self.registry = registry.ModelRegistry(
            original_bundle=private_base / "imported-default", private_dir=private_base, historical=False,
        )
        self.dataset = None
        self.preview = None
        self.synthetic = False
        self._generic_path: Path | None = None
        self._generic_table_cache = None
        self._csv_reuse = None
        self.loaded = None
        self._analysis_lock = threading.RLock()
        self._warm_lock = threading.Lock()
        self._invalidate_analysis()
        self._last_batch = None
        self.position = None
        self.agent = SchoolAgent(count_binary_records=self.count_binary_records, predict_rows=self.predict_rows)
        self.training_summary = None
        self.cleaning_preview_state = None
        self.import_revision = 0
        self._import_lock = threading.RLock()
        self._deep_lock = threading.Lock()
        self._event_sink = event_sink
        self._pdf_bridge = _ElectronPdfBridge(event_sink)
        self._pending_stream = None
        self._deep_artifacts_root = private_base / "esur-deep-agent-artifacts" / f"session-{uuid4().hex[:8]}"
        self._deep_store = generic_data_tools.WorkspaceArtifactStore(
            self._deep_artifacts_root, pdf_renderer=self._pdf_bridge.render,
        )
        self._operations = WorkspaceOperations(private_base, self._deep_store)
        self._autonomous_root = private_base / "esur-autonomous-training"
        self._manual_models_root = private_base / "manual-models"
        self._manual_draft = None
        self._model_selection = private_base / "selected-prediction-model.json"
        self._autonomous_drafts = {}
        if os.environ.get("ESUR_ELECTRON_TEST") == "1" and os.environ.get("ESUR_ENABLE_TEST_COMPOSITE_ADAPTER") == "1":
            self._register_test_only_adapters()
        self.model_manager = ModelManager(
            private_base=private_base,
            k4_registry=self.registry,
            autonomous_root=self._autonomous_root,
            manual_models_root=self._manual_models_root,
        )
        self._deep_session = None
        self._deep_conversation = None
        self._deep_linked_runs = ()
        self._deep_page = "predict"
        self._deep_training = {}
        iai.load_startup_key(os.environ.get("LOCALAPPDATA"))

    @staticmethod
    def _register_test_only_adapters() -> None:
        """Load test-only synthetic adapters strictly under test env flags (never shipped in release)."""
        import importlib.util

        candidate = Path(__file__).resolve().parent / "tests" / "synthetic_composite_test_adapter.py"
        if not candidate.is_file():
            return
        spec = importlib.util.spec_from_file_location("_esur_test_composite_adapter", candidate)
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        register_fn = getattr(mod, "register_test_adapters", None)
        if callable(register_fn):
            register_fn()

    @property
    def active_model(self) -> str:
        return self.model_manager.active_model_id

    @active_model.setter
    def active_model(self, value: str) -> None:
        self.model_manager.active_model_id = value

    def _pdf_done(self, params):
        self._pdf_bridge.complete(
            str(params.get("jobId") or ""),
            bool(params.get("ok")),
            str(params.get("error") or ""),
        )
        return {"ok": True}

    def start_pending_stream(self, preview_id=None):
        with self._import_lock:
            pending = self._pending_stream
            if pending and preview_id and pending.id != preview_id:
                return
            self._pending_stream = None
        if pending is not None:
            pending.start_stream()

    def _emit_event(self, payload):
        if self._event_sink is not None:
            self._event_sink(payload)

    def _dataset_count(self):
        if self.dataset is None:
            return 0
        if isinstance(self.dataset, StreamingCases):
            return self.dataset.loaded_count()
        return len(self.dataset.rows)

    def _dataset_loading(self):
        return isinstance(self.dataset, StreamingCases) and self.dataset.loading

    def model_info(self, model_id):
        return self.model_manager.model_summary(model_id)

    def model_details(self, params):
        model_id = params.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("模型識別碼無效。")
        return self.model_manager.model_details(model_id)

    def model_check_env(self, params):
        model_id = params.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("模型識別碼無效。")
        return self.model_manager.check_environment(model_id)

    def model_unload(self, params):
        model_id = params.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("模型識別碼無效。")
        if model_id == self.active_model:
            self.loaded = None
            self._invalidate_analysis()
            self._last_batch = None
        self._drop_calibration(model_id)
        return self.model_manager.unload_model(model_id)

    def model_set_context(self, params):
        model_id = params.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("模型識別碼無效。")
        raw_path = params.get("path")
        ctx_dir = Path(raw_path) if isinstance(raw_path, str) and raw_path.strip() else None
        if model_id == self.active_model:
            self.loaded = None
            self._invalidate_analysis()
            self._last_batch = None
        self._drop_calibration(model_id)
        return self.model_manager.set_model_context(model_id, ctx_dir)

    def info(self, _params):
        default_id = self._default_model_id()
        self.model_manager.refresh()
        models = self.model_manager.list_model_summaries(include_demo=self.synthetic)
        return {
            "models": models,
            "defaultModel": default_id,
            "cleanWorkspace": True,
            "activeModel": self.active_model,
            "schoolConfigured": bool(iai.api_key()),
            "features": list(feature_catalog()),
            "presets": contract.FEATURE_PRESETS,
            "rawFields": list(raw_field_catalog()),
            "manualSample": demo.example_fields(),
        }

    def _begin_import(self):
        # Reserve in IPC arrival order, before a pool thread can overtake us.
        self.model_manager.cancel_batch()
        self._invalidate_analysis()
        with self._import_lock:
            self.import_revision += 1
            revision = self.import_revision
            previous = self.preview
            self._generic_table_cache = None
            self._last_batch = None
        if previous is not None:
            previous.cancel_stream()

        return revision

    def open(self, params):
        revision = params.get("_revision") or self._begin_import()
        path = Path(params["path"]).resolve()
        suffix = path.suffix.lower()
        version = file_revision(path)

        def cancelled():
            return revision != self.import_revision

        if cancelled():
            raise ValueError("已取消舊檔案的匯入。")

        def assistant_data():
            parsed = None
            if suffix == ".csv" and snapshot is not None:
                parsed = csv_rows.encoding, list(enumerate(snapshot, 1))
            elif suffix == ".xlsx" and preview.assistant_compatible:
                parsed = "xlsx", preview.assistant_headers + preview.grid.records
            try:
                return self._deep_store.prepare_import(path, parsed=parsed, cancelled=cancelled)
            except generic_data_tools.ToolOperationError:
                return None

        def on_progress(preview_id, loaded, done, error):
            if done and not error and not cancelled():
                try:
                    ds = assistant_data()
                    with self._import_lock:
                        if ds and not cancelled() and file_revision(path) == version:
                            self._deep_store.activate_dataset(ds)
                except OSError:
                    error = "匯入時無法讀取來源檔。"
            with self._import_lock:
                if revision != self.import_revision:
                    return
                if self.preview is None or self.preview.id != preview_id:
                    return
            payload = {
                "event": "xlsx_load",
                "previewId": preview_id,
                "revision": revision,
                "loaded": loaded,
                "done": done,
            }
            if error:
                payload["error"] = error
            self._emit_event(payload)

        old = self._csv_reuse
        hit = old and old[:2] == (path, version)
        preview = LocalPreview.open(path, on_progress=on_progress, defer_stream=True,
                                    cancelled=cancelled, reuse_grid=old[2] if hit else None)
        csv_rows = preview.grid.records if suffix == ".csv" else None
        snapshot = csv_rows.snapshot if csv_rows is not None else None
        cases = preview.cases
        if csv_rows is not None and preview.grid.esur_columns:
            try:
                if hit:
                    cases = old[3]
                elif snapshot is not None and csv_rows.encoding == "utf-8-sig":
                    cases = testset.cases_from_rows(path, iter(snapshot), version[3])
                else:
                    cases = testset.read_cases(path)
            except ValueError:
                cases = None
            if cases and len(csv_rows) != len(cases.rows):
                cases = None
            preview.linked = cases is not None
        table = suffix in (".csv", ".xlsx")
        ds = assistant_data() if table and not preview.loading and not cancelled() else None
        with self._import_lock:
            if cancelled() or file_revision(path) != version:
                preview.cancel_stream()
                preview.close()
                raise ValueError("資料已變更或匯入已取消。")
            self._invalidate_analysis()
            self._generic_table_cache = self._last_batch = None
            self._csv_reuse = (path, version, preview.grid, cases) if snapshot is not None else None
            self._generic_path = path if table else None
            if table:
                self.dataset = cases
                self.synthetic = False
                self.position = None
                if ds:
                    self._deep_store.activate_dataset(ds)
                else:
                    self._deep_store.active_dataset_ref = self._deep_store.active_check_ref = None
            result = self.set_preview(preview, self.data_view() if cases else None)
            if preview.loading:
                if self._event_sink is None:
                    preview.start_stream()
                else:
                    self._pending_stream = preview
            return result

    def sample(self, _params):
        self._csv_reuse = None
        self.model_manager.cancel_batch()
        self._generic_path = None
        self._generic_table_cache = None
        self._last_batch = None
        self.active_model = "demo"
        self.loaded = None
        with self._import_lock:
            self.import_revision += 1
            previous = self.preview
        if previous is not None:
            previous.cancel_stream()
        base = demo.example_fields()
        records = [
            dict(base, hage_y="39", TRI_triageid="3", LAB_WBC="", IMG_CT="0"),
            dict(base, hage_y="61", LAB_WBC="19", VS_pulse1="108"),
            dict(base, hage_y="0", TRI_triageid="4", LAB_WBC="", ER_hicd10_0="Z00.00"),
        ]
        values = tuple(tuple(case.get(name, "") for name in contract.RAW_ORDER) for case in records)
        self.dataset = testset.WorksheetCases("ESUR 人工範例", values, column_count=len(contract.RAW_ORDER))
        self.synthetic = True
        preview = LocalPreview(self.dataset.filename, "grid")
        preview.sheets = ["人工範例"]
        preview.grid = Grid.from_rows((contract.RAW_ORDER, *values), True)
        preview.linked = True
        return self.set_preview(preview, self.data_view())

    def set_preview(self, preview, data):
        with self._import_lock:
            old = self.preview
            self.preview = preview
        if old is not None and old is not preview:
            old.close()
        return {"preview": preview.info(), "data": data}

    def match_preview(self, params):
        if self.preview is None or params["id"] != self.preview.id:
            raise ValueError("預覽已更換，請重新開啟資料。")
        return self.preview

    def preview_grid(self, params):
        return self.match_preview(params).grid_window(params["sheet"], params["anchor"])

    def preview_image(self, params):
        return self.match_preview(params).image(params["page"])

    def preview_text(self, params):
        preview = self.match_preview(params)
        if preview.kind != "text":
            raise ValueError("目前檔案不是純文字。")
        return preview.content

    def data_view(self):
        return {
            "dataset": {
                "name": self.dataset.filename,
                "count": self._dataset_count(),
                "columns": self.dataset.column_count,
                "synthetic": self.synthetic,
                "loading": self._dataset_loading(),
            },
            "row": self.row({"position": 1}),
        }

    def fields_at(self, position):
        if self.dataset is None:
            raise ValueError("請先匯入資料。")
        if isinstance(self.dataset, StreamingCases):
            return self.dataset.fields_at(position)
        if type(position) is not int or not 1 <= position <= len(self.dataset.rows):
            raise ValueError("資料列編號超出範圍。")
        return self.dataset.fields_at(position)

    def row(self, params):
        position = params["position"]
        fields = self.fields_at(position)
        checked = contract.inspect_input(fields)
        self.position = position
        self._invalidate_analysis()
        total = self._dataset_count()
        start = min(max(1, position - 2), max(1, total - 4))
        preview = []
        for index in range(start, min(start + 5, total + 1)):
            case = self.fields_at(index)
            preview.append({
                "position": index,
                "age": case["hage_y"],
                "triage": case["TRI_triageid"],
                "diagnosis": case[contract.DX],
            })
        return {
            "position": position,
            "coverage": {
                "filled": sum(value.value is not None and not value.error for value in checked.values()),
                "missing": sum(value.value is None and not value.error for value in checked.values()),
                "invalid": sum(bool(value.error) for value in checked.values()),
            },
            "fields": [
                {"name": name, "label": contract.field_label(name), "group": contract.raw_group(name),
                 "value": value, "missing": checked[name].value is None and not checked[name].error,
                 "invalid": bool(checked[name].error)}
                for name, value in fields.items()
            ],
            "preview": preview,
        }

    def model(self, params):
        model_id = params["id"]
        previous = self.active_model
        info = self.model_manager.select_model(model_id)
        if model_id != previous:
            self.loaded = None
            self._invalidate_analysis()
            self._last_batch = None
        return info

    def refresh(self, params):
        snapshot = self.info(params)
        if self.active_model not in {item["id"] for item in snapshot["models"]}:
            self.active_model = snapshot["defaultModel"]
            self.loaded = None
            self._invalidate_analysis()
            snapshot["activeModel"] = self.active_model
        return snapshot

    def preview_archive(self, params):
        from esur_desktop.model_runtime.portable import preview
        from esur_desktop.model_runtime.validation import sha256_file
        self._inspection = None
        source = Path(params["path"])
        digest = sha256_file(source)
        summary = preview(self.model_manager, source)
        token = uuid4().hex
        self._inspection = (token, source, digest, any(m["exact"] for m in summary["matches"]))
        return {**summary, "token": token, "sha256": digest}

    def confirm_archive(self, params):
        from esur_desktop.model_runtime.validation import sha256_file
        if not self._inspection or params.get("token") != self._inspection[0]:
            raise ValueError("預覽已過期，請重新選擇檔案。")
        _, source, digest, duplicate = self._inspection
        self._inspection = None
        if duplicate:
            raise ValueError("已存在內容完全相同的模型。")
        if digest != sha256_file(source):
            raise ValueError("檔案在預覽後已變更，請重新選擇。")
        return self.import_model({"path": str(source)})

    def _drop_calibration(self, model_id):
        if self._calibration and self._calibration.mid == model_id:
            self._calibration = None

    def calibration_file(self, params):
        from esur_desktop.model_runtime.validation import sha256_file
        path = Path(params["path"])
        if path.suffix.lower() not in (".csv", ".xlsx"):
            raise ValueError("請選擇 CSV 或 XLSX 開發資料。")
        self._calibration = self._calibration_data = None
        token = uuid4().hex
        digest = sha256_file(path)
        frame = self._load_generic_table(path, cache=False)
        self._calibration_data = (token, path, digest, frame if frame.memory_usage(deep=True).sum() <= 48*1024**2 else None)
        return dict(token=token, filename=path.name, columns=list(frame.columns), rows=len(frame))

    def calibration(self, params):
        from esur_desktop.model_runtime.calibration import Calibration
        from esur_desktop.model_runtime.validation import sha256_file
        action = params.get("action")
        if action == "clear":
            if self._calibration and self._calibration.token == params.get("token"):
                self._calibration = None
            return {}
        if action == "start":
            if not self._calibration_data or params.get("file") != self._calibration_data[0]:
                raise ValueError("請重新選取開發資料。")
            if params.get("development") is not True:
                raise ValueError("僅限開發或校正資料，請先確認用途。")
            _, path, digest, frame = self._calibration_data
            if sha256_file(path) != digest:
                raise ValueError("資料已變更，請重新選擇檔案。")
            self._calibration = None
            if frame is None:
                frame = self._load_generic_table(path, cache=False)
            self._calibration = Calibration(self.model_manager, params["id"], frame, params["label"],
                                            params["positive"].strip(), params["negative"].strip())
            return self._calibration.update({})
        if not self._calibration or self._calibration.token != params.get("token"):
            raise ValueError("校正已結束，請重新計算分數。")
        self._calibration.check_source(self.model_manager)
        if action == "save":
            return {"id": self._calibration.save(self.model_manager, params)}
        return self._calibration.update(params)

    def compose_flow(self, params):
        from esur_desktop.model_runtime.flow import compose
        return compose(self.model_manager, params.get("graph"), params.get("save") is True)

    def export_model(self, params):
        path = Path(params["path"])
        self.model_manager.export_model(params["id"], path)
        return {"path": str(path)}

    def import_model(self, params):
        source = Path(params["path"])
        self.model_manager.import_model(source, activate=True)
        self.loaded = None
        self._invalidate_analysis()
        self._last_batch = None
        return self.refresh({})

    def delete_model(self, params):
        model_id = params.get("id")
        self._drop_calibration(model_id)
        self.model_manager.delete_model(model_id)
        self.loaded = None
        self._invalidate_analysis()
        self._last_batch = None
        return self.info({})

    def training_generate(self, _params):
        directory = self.registry.private_dir / "electron-training-inputs"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"synthetic-{uuid4().hex}.json"
        k4_data.generate_synthetic_dev_dataset(path)
        return {"path": str(path), "name": "人工合成開發資料"}

    def training_schema(self, params):
        path = Path(params["path"])
        if is_legacy_raw_csv(path):
            raise ValueError("這是含兩列標頭的舊原始 CSV，可在右側唯讀預覽。訓練請選擇清洗版 prepared.csv。")
        return prepared_training.inspect_header(path)

    def training_inspect(self, params):
        if params["mode"] == "formal":
            raise ValueError("請使用已備妥特徵的 CSV 或 Excel。")
        path = Path(params["path"])
        first = k4_data.sha_file(path)
        if params["mode"] == prepared_training.MODE:
            table = prepared_training.read_table(path, params.get("mapping"))
            quality = prepared_quality.summarize(table)
            fold_check = {"name": "病患分組", "passed": True, "detail": "開發集三折與保留集可分開評估"}
            try:
                autonomous_training._split(table, autonomous_training.SEED)
            except (ValueError, RuntimeError):
                fold_check.update(passed=False, detail="請確認正負類各有足夠且互不重疊的病患分組。")
            if first != k4_data.sha_file(path):
                raise ValueError("檢查期間資料檔已更改，請重新檢查。")
            gpu = k4_data.inspect_gpu()
            self.training_summary = {"ok": fold_check["passed"], "rows": len(table.truth), "positives": int(table.truth.sum())}
            return {
                **self.training_summary, "digest": first, "reusable": 0,
                "gpu": gpu.available, "gpuReason": gpu.reason,
                "checks": [
                    {"name": "表內特徵", "passed": True, "detail": f"{len(table.frame.columns)} 欄可供選取"},
                    fold_check,
                ],
                "preparedFeatures": list(table.frame.columns),
                "excludedColumns": list(table.excluded),
                "preparedQuality": quality,
                "preparedMapping": table.schema,
            }
        report = k4_data.inspect_dataset(path, mode=params["mode"], private_dir=self.registry.private_dir)
        if first != k4_data.sha_file(path):
            raise ValueError("檢查期間資料檔已更改，請重新檢查。")
        gpu = k4_data.inspect_gpu()
        self.training_summary = {"ok": report.ok, "rows": report.rows, "positives": report.positive_rows}
        return {
            **self.training_summary,
            "digest": first,
            "checks": [{"name": item.name, "passed": item.passed, "detail": item.detail} for item in report.checks],
            "gpu": gpu.available, "gpuReason": gpu.reason,
            "reusable": int(report.cache_plan.get("reusable_historical", 0))
                        + int(report.cache_plan.get("reusable_prior_build", 0)),
        }

    def training_features(self, params):
        order = contract.select_features(params["features"])
        return {"order": order, "name": contract.feature_plan_name(order), "full": order == contract.FEATURE_ORDER}

    def explore_info(self, _params):
        return {"ready": False, "error": "請在 AI 助理中匯入訓練資料並建立自主訓練任務。",
                "scopes": [], "models": [], "cacheIssues": [], "replicationStatus": {},
                "tools": [], "retrainingBudget": 0, "formalTestExcluded": True}

    def agent_state(self, page):
        state = {"page": page, "rows": self._dataset_count(), "position": self.position}
        if self.dataset and self.position:
            checked = contract.inspect_input(self.fields_at(self.position))
            state["missing"] = sum(value.value is None and not value.error for value in checked.values())
            state["invalid"] = sum(bool(value.error) for value in checked.values())
            state["filled"] = len(checked) - state["missing"] - state["invalid"]
        if self.last_analysis is not None:
            analysis = self.last_analysis
            state["prediction"] = {"score": analysis.score, "threshold": analysis.threshold,
                                   "positive": analysis.positive,
                                   "groups": [{"group": iai.FACTOR_NAMES[key], "direction": explanation.direction(value)}
                                              for key, value in analysis.groups]}
        if self.training_summary:
            state["training_check"] = self.training_summary
        return state

    def agent_forbidden(self):
        return tuple(name for name in (
            None if self.dataset is None or self.synthetic else self.dataset.filename,
            None if self.preview is None else self.preview.name,
        ) if name and name != "ESUR 人工範例")

    def count_binary_records(self, columns):
        if self.dataset is None:
            return "請先匯入預測資料，再查詢就診筆數。"
        all_rows = self.dataset.wait_complete() if isinstance(self.dataset, StreamingCases) else self.dataset.rows
        positions = [contract.RAW_ORDER.index(name) for name in columns]
        counts = dict.fromkeys(columns, 0)
        matched = undetermined = 0
        for row in all_rows:
            has_positive = False
            has_unknown = False
            for name, position in zip(columns, positions, strict=True):
                field = contract.parse_field(name, row[position])
                if field.value is None or field.error:
                    has_unknown = True
                elif contract.parse_numeric(field.value).value == 1:
                    has_positive = True
                    counts[name] += 1
            matched += has_positive
            undetermined += not has_positive and has_unknown
        total = len(all_rows)
        lines = [f"目前預測資料共 **{total:,} 筆**，指定欄位中至少一欄為 1 的就診有 **{matched:,} 筆**。"]
        lines.extend(f"- {contract.field_label(name)}（`{name}`）為 1：**{count:,} 筆**。" for name, count in counts.items())
        if undetermined:
            lines.append(f"另有 **{undetermined:,} 筆**因指定欄位缺失或無效而無法判定。")
        lines.append("同一列即使多欄為 1 也只算一筆。統計單位為就診列。")
        return "\n\n".join(lines)

    def system_details(self, _params):
        gpu = k4_data.inspect_gpu()
        return {"python": sys.version.split()[0], "cpuThreads": os.cpu_count() or 1,
                "gpuAvailable": gpu.available, "gpuReason": gpu.reason}

    def _ensure_demo_allowed(self, *, allow_demo: bool = False) -> str:
        model_id = self.active_model
        if not model_id:
            if allow_demo:
                return "demo"
            raise ValueError("請先完成訓練並選用模型。")
        if model_id == "demo" and not (self.synthetic or allow_demo):
            raise ValueError("請選擇已驗收的模型來預測匯入的資料。人工示範模型適用於內建範例或新建人工案例。")
        return model_id

    def _active_table_and_name(self, *, model_id: str | None = None) -> tuple[pd.DataFrame, str]:
        adapter = self.model_manager.get_adapter(model_id or self.active_model)
        schema = adapter.get_input_schema()
        if schema.uses_legacy_k4_form and self.dataset is not None:
            all_rows = self.dataset.wait_complete() if isinstance(self.dataset, StreamingCases) else self.dataset.rows
            if not all_rows:
                return pd.DataFrame(columns=list(contract.RAW_ORDER)), self.dataset.filename
            return pd.DataFrame(all_rows, columns=list(contract.RAW_ORDER)), self.dataset.filename
        if self._generic_path is not None:
            return self._load_generic_table(self._generic_path), self._generic_path.name
        if self.dataset is not None:
            all_rows = self.dataset.wait_complete() if isinstance(self.dataset, StreamingCases) else self.dataset.rows
            return pd.DataFrame(all_rows, columns=list(contract.RAW_ORDER)), self.dataset.filename
        raise ValueError("請先匯入用於預測的 CSV 或 Excel。")

    def _record_at(self, position: int, *, model_id: str) -> dict[str, str]:
        if type(position) is not int or position < 1:
            raise ValueError("請指定有效資料列。")
        adapter = self.model_manager.get_adapter(model_id)
        schema = adapter.get_input_schema()
        if schema.uses_legacy_k4_form and self.dataset is not None:
            return self.fields_at(position)
        frame, _ = self._active_table_and_name(model_id=model_id)
        if position > len(frame):
            raise ValueError(f"資料只有 {len(frame)} 筆。")
        row = frame.iloc[position - 1]
        return {col: "" if row[col] is None else str(row[col]) for col in frame.columns}

    def predict_rows(self, start, end):
        if type(start) is not int or type(end) is not int or not 1 <= start <= end < start + MAX_PREDICTION_ROWS:
            raise ValueError(f"請指定有效的連續列號，每次最多預測 {MAX_PREDICTION_ROWS} 筆。")
        model_id = self._ensure_demo_allowed()
        try:
            frame, _ = self._active_table_and_name(model_id=model_id)
        except ValueError:
            return "請先匯入預測資料。"
        if end > len(frame):
            return f"目前資料只有 **{len(frame):,} 筆**，請指定範圍內的起訖列號。"
        subset = frame.iloc[start - 1:end].reset_index(drop=True)
        outcome = self.model_manager.predict_batch(subset, model_id=model_id, start_row_id=start)
        lines = [f"已在本機完成第 **{start}–{end} 筆**預測。",
                 "", "| 列號 | 分數 | 門檻 | 判定 |", "| ---: | ---: | ---: | :--- |"]
        for item in outcome.predictions:
            score_txt = f"{item.score:.5f}" if item.score is not None else "—"
            thr_txt = f"{item.threshold:.5f}" if item.threshold is not None else "—"
            lines.append(f"| {item.row_id} | {score_txt} | {thr_txt} | {item.label} |")
        return "\n".join(lines)

    def model_warm(self, params):
        mid = params.get("id")
        if not self._warm_lock.acquire(blocking=False):
            raise ValueError("已有模型正在預熱。")
        try:
            return self.model_manager.warm_active(mid)
        finally:
            self._warm_lock.release()

    def _invalidate_analysis(self):
        with self._analysis_lock:
            self._analysis_revision = uuid4().hex
            self._pending_explanation = self.last_analysis = None
            return self._analysis_revision

    def _single(self, model_id, record, position, manual, label, params):
        revision = self._invalidate_analysis()
        adapter = self.model_manager.get_adapter(model_id)
        defer = params.get("deferShap") is True and hasattr(adapter, "finish_shap")
        capture = {}
        unified = self.model_manager.predict_single(
            record, model_id=model_id, row_id=position, include_explanation=not defer,
            context={"manual": manual, "source_label": label, "capture_shap_out": capture, "defer_shap": defer},
        )
        payload = unified.to_dict()
        with self._analysis_lock:
            if revision != self._analysis_revision or model_id != (self.active_model or "demo"):
                raise ValueError("預測來源已變更。")
            if defer and "prepared" in capture:
                self._pending_explanation = (adapter, unified, capture)
                payload["explanationToken"] = revision
            elif capture.get("shap") is not None and (manual or position == self.position):
                self.last_analysis = iai.analyze_result(capture["result"], capture["shap"])
        return payload

    def predict_explanation(self, params):
        from dataclasses import replace
        token = params.get("token")
        with self._analysis_lock:
            if token != self._analysis_revision or not self._pending_explanation:
                raise ValueError("預測已更新，解釋請求已失效。")
            adapter, unified, capture = self._pending_explanation
            self._pending_explanation = None
        detail, shap = adapter.finish_shap(capture)
        analysis = iai.analyze_result(capture["result"], shap)
        with self._analysis_lock:
            if (token != self._analysis_revision or self.model_manager.get_adapter(self.active_model or "demo") is not adapter
                    or not adapter.is_loaded):
                raise ValueError("預測已更新，解釋請求已失效。")
            if unified.manual or unified.row_id == self.position:
                self.last_analysis = analysis
        return replace(unified, explanation=detail).to_dict()

    def predict(self, params):
        self._invalidate_analysis()
        position = params["position"]
        model_id = self._ensure_demo_allowed()
        record = self._record_at(position, model_id=model_id)
        return self._single(model_id, record, position, False, None, params)

    def _load_generic_table(self, path: Path, *, cache=True) -> pd.DataFrame:
        resolved = path.resolve()
        version = file_revision(resolved)
        revision = self.import_revision
        cached = self._generic_table_cache
        if cache and cached and cached[:2] == (resolved, version):
            return cached[2]
        reuse = self._csv_reuse if cache else None
        rows = None
        if reuse and reuse[:2] == (resolved, version):
            records = reuse[2].records
            snapshot = records.snapshot
            # pandas skips blank lines, treats NUL specially and reads the
            # first record as names. Do not reuse normalized assistant headers.
            if (records.encoding in ("utf-8-sig", "cp950") and reuse[2].header_row == 1
                    and snapshot and len(snapshot[0]) > 1
                    and all(len(row) == len(snapshot[0]) and "\0" not in "".join(row) for row in snapshot)):
                rows = snapshot
        options = {"header": None, "dtype": str, "keep_default_na": False}
        if rows is not None:
            table = pd.DataFrame(rows, dtype=str)
        elif path.suffix.lower() == ".xlsx":
            table = pd.read_excel(path, **options)
        else:
            try:
                table = pd.read_csv(path, encoding="utf-8-sig", **options)
            except UnicodeDecodeError:
                table = pd.read_csv(path, encoding="cp950", **options)
        if table.empty:
            raise ValueError("預測資料沒有標頭或資料列。")
        names = [contract.text(value).strip() for value in table.iloc[0]]
        named = [name.casefold() for name in names if name]
        if len(named) != len(set(named)):
            raise ValueError("預測資料含重複欄名。")
        frame = table.iloc[1:].set_axis(names, axis="columns")
        frame = frame.loc[:, [bool(name) for name in names]]
        if file_revision(resolved) != version:
            raise ValueError("讀取期間檔案已變更。")
        if cache:
            within_budget = (rows is not None and frame.size <= 600000 and resolved.stat().st_size <= 2*1024**2) or (
                frame.size <= 1200000 and frame.memory_usage(deep=True).sum() <= 48*1024**2)
            with self._import_lock:
                if revision != self.import_revision:
                    raise ValueError("已取消舊檔案的讀取。")
                if within_budget:
                    self._generic_table_cache = (resolved, version, frame)
        return frame

    def predict_check_compatibility(self, _params):
        if not self.active_model:
            return {
                "hasFile": False,
                "filename": "",
                "modelId": "",
                "compatible": False,
                "totalRows": 0,
                "missingColumns": [],
                "optionalMissingColumns": [],
                "mappedColumns": {},
                "missingValueCells": 0,
                "missingValueColumns": {},
                "errors": [],
                "warnings": ["尚未選擇預測模型。"],
            }
        try:
            frame, filename = self._active_table_and_name(model_id=self.active_model)
        except ValueError:
            return {
                "hasFile": False,
                "filename": "",
                "modelId": self.active_model,
                "compatible": False,
                "totalRows": 0,
                "missingColumns": [],
                "optionalMissingColumns": [],
                "mappedColumns": {},
                "missingValueCells": 0,
                "missingValueColumns": {},
                "errors": [],
                "warnings": [],
            }
        checked = self.model_manager.validate_input(frame, model_id=self.active_model)
        return {
            "hasFile": True,
            "filename": filename,
            "modelId": self.active_model,
            "compatible": checked.ok,
            **checked.to_dict(),
        }

    def predict_manual(self, params):
        self._invalidate_analysis()
        raw = params.get("fields")
        if not isinstance(raw, dict):
            raise ValueError("手動輸入欄位格式無效。")
        if any(value is not None and not isinstance(value, str) for value in raw.values()):
            raise ValueError("手動輸入欄位的內容無效。")
        source_position = params.get("sourcePosition")
        if source_position is not None and (type(source_position) is not int or source_position < 1):
            raise ValueError("手動草稿來源列號無效。")
        standalone = bool(params.get("standalone"))
        model_id = self._ensure_demo_allowed(allow_demo=standalone)
        adapter = self.model_manager.get_adapter(model_id)
        schema = adapter.get_input_schema()
        if schema.uses_legacy_k4_form:
            label = f"手動草稿（改自第 {source_position} 筆）" if source_position else "手動草稿（人工案例）"
        else:
            label = "手動輸入"
        return self._single(model_id, raw, source_position or 0, True, label, params)

    def predict_batch_cancel(self, _params):
        cancelled = self.model_manager.cancel_batch()
        return {"cancelled": cancelled}

    def predict_batch(self, params):
        request = self._invalidate_analysis()
        revision = self.import_revision
        max_preview = 2000
        model_id = self._ensure_demo_allowed()
        frame, filename = self._active_table_and_name(model_id=model_id)
        if frame.empty:
            raise ValueError("預測資料沒有資料列。")

        job_id = str((params or {}).get("jobId") or uuid4().hex[:12])
        total_rows = len(frame)

        def emit_progress(completed: int, total: int) -> None:
            self._emit_event({
                "event": "batch_progress",
                "jobId": job_id,
                "modelId": model_id,
                "completed": completed,
                "total": total,
                "done": False,
            })

        try:
            outcome = self.model_manager.predict_batch(
                frame,
                model_id=model_id,
                start_row_id=1,
                on_progress=emit_progress,
            )
        finally:
            self._emit_event({
                "event": "batch_progress",
                "jobId": job_id,
                "modelId": model_id,
                "completed": total_rows,
                "total": total_rows,
                "done": True,
            })

        preds = outcome.predictions
        total = len(preds)
        positives = sum(1 for item in preds if item.positive)
        preview_cols = [col for col in outcome.preview_columns if col in frame.columns] or list(frame.columns[:4])
        with self._analysis_lock:
            if request != self._analysis_revision or revision != self.import_revision or self.active_model != model_id:
                raise ValueError("預測來源已變更，請重新執行。")
            self._last_batch = {
                "frame": frame.reset_index(drop=True),
                "revision": revision,
                "outcome": outcome,
                "filename": filename,
            }
        shown = min(total, max_preview)
        rows = []
        for idx in range(shown):
            item = preds[idx]
            raw_row = frame.iloc[idx]
            row_payload = {
                "position": int(item.row_id) if isinstance(item.row_id, int) else idx + 1,
                "rowId": item.row_id,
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
            if item.explanation is not None and item.explanation.kind == "decision":
                row_payload["decision"] = {
                    "method": item.explanation.method or item.decision_method or "single",
                    "branch": item.explanation.branch,
                    "engines": list(item.explanation.engines or item.selected_engines),
                }
            rows.append(row_payload)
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

    def export_batch_prediction(self, params):
        batch = self._last_batch
        if batch is None:
            raise ValueError("目前沒有可匯出的多筆預測結果，請先執行多筆預測。")
        out_path = Path(params["path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if batch.get("revision", self.import_revision) != self.import_revision:
            raise ValueError("預測資料已變更，請重新執行。")
        outcome = batch["outcome"]
        preds = outcome.predictions
        preserve_precision = bool(outcome.metadata.get("preserveScorePrecision", False))

        def export_number(value):
            return value if preserve_precision else round(value, 6)

        export_df = batch["frame"].copy()
        export_df.insert(0, "row_number", [item.row_id for item in preds])
        export_df["model_id"] = outcome.model_id
        export_df["model_name"] = outcome.model_name
        export_df["model_version"] = outcome.model_version
        export_df["predicted_score"] = [export_number(item.score) if item.score is not None else "" for item in preds]
        export_df["score_type"] = [item.score_type for item in preds]
        export_df["threshold"] = [export_number(item.threshold) if item.threshold is not None else "" for item in preds]
        if any(item.route for item in preds):
            export_df["route"] = [item.route or "" for item in preds]
        if any(item.route_label for item in preds):
            export_df["route_label"] = [item.route_label or "" for item in preds]
        if any(item.final_stage for item in preds):
            export_df["final_stage"] = [item.final_stage or "" for item in preds]
        if any(item.decision_reason for item in preds):
            export_df["decision_reason"] = [item.decision_reason or "" for item in preds]
        # Optional per-stage scores & thresholds: leave unexecuted branches strictly blank (never fabricate)
        stage_ids_with_score: list[str] = []
        stage_ids_with_thr: list[str] = []
        seen_score: set[str] = set()
        seen_thr: set[str] = set()
        for item in preds:
            for st in item.stages:
                sid = (st.stage_id or st.name).strip()
                if not sid:
                    continue
                if st.status.value == "executed" and st.score is not None and sid not in seen_score:
                    seen_score.add(sid)
                    stage_ids_with_score.append(sid)
                if st.status.value == "executed" and st.threshold is not None and sid not in seen_thr:
                    seen_thr.add(sid)
                    stage_ids_with_thr.append(sid)
        for sid in stage_ids_with_score:
            col_vals: list[Any] = []
            for item in preds:
                matched = next((s for s in item.stages if (s.stage_id or s.name).strip() == sid), None)
                if matched is not None and matched.status.value == "executed" and matched.score is not None:
                    col_vals.append(export_number(matched.score))
                else:
                    col_vals.append("")
            export_df[f"stage_{sid}_score"] = col_vals
        for sid in stage_ids_with_thr:
            col_vals = []
            for item in preds:
                matched = next((s for s in item.stages if (s.stage_id or s.name).strip() == sid), None)
                if matched is not None and matched.status.value == "executed" and matched.threshold is not None:
                    col_vals.append(export_number(matched.threshold))
                else:
                    col_vals.append("")
            export_df[f"stage_{sid}_threshold"] = col_vals
        # Classification strictly comes from the adapter's prediction, never recomputed here.
        export_df["predicted_positive"] = [int(item.prediction) for item in preds]
        export_df["predicted_label"] = [item.label for item in preds]
        export_df["error_status"] = ["；".join(item.errors) if item.errors else "" for item in preds]
        export_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        return {"path": str(out_path), "rows": len(preds)}


COMMANDS = (
    "info", "open", "sample", "row", "model", "model_details", "model_check_env", "model_unload", "model_set_context",
    "model_warm", "predict_explanation", "predict", "predict_manual", "predict_batch", "predict_batch_cancel", "predict_check_compatibility",
    "export_batch_prediction", "school_explanation", "refresh", "import_model", "export_model", "delete_model", "compose_flow",
    "calibration", "calibration_file", "preview_archive", "confirm_archive",
    "cleaning_preview", "cleaning_export", "explore_info",
    "deep_stage_file", "deep_workspace", "deep_send", "deep_resume", "deep_cancel", "deep_table_path", "deep_explore_draft",
    "deep_open_artifact", "deep_artifact_path", "deep_retry_export", "_pdf_done",
    "autonomous_draft", "autonomous_start", "autonomous_change", "autonomous_bundle", "autonomous_goals", "autonomous_review",
    "autonomous_branch", "autonomous_wizard_prepare",
    "manual_inspect", "manual_clean_preview", "manual_clean_apply", "manual_split", "manual_train", "manual_save",
    "workspace_index", "workspace_tools", "workspace_import_skill", "workspace_run_skill",
    "workspace_prepare_analysis", "workspace_run_analysis", "workspace_cancel_analysis", "workspace_analysis_folder",
    "training_generate", "training_inspect", "training_schema", "training_features", "report_catalog",
    "assistant_models", "assistant_training_analysis", "system_details", "connected_model_chat",
    "assistant_image", "preview_grid", "preview_image", "preview_text",
)

ASYNC_COMMANDS = frozenset((
    "model_warm", "predict_explanation",
    "deep_send", "deep_resume", "deep_retry_export",
    "autonomous_review", "autonomous_wizard_prepare", "autonomous_start",
    "manual_clean_preview", "manual_clean_apply", "manual_split", "manual_train", "manual_save",
    "cleaning_preview", "cleaning_export", "training_inspect",
    "predict_batch", "predict_check_compatibility", "export_batch_prediction",
    "model_check_env", "model_set_context",
    "workspace_run_skill", "workspace_run_analysis",
    "connected_model_chat", "assistant_models", "assistant_training_analysis",
    "assistant_image", "school_explanation",
))


def _dispatch_command(app: Workbench, request_id, name: str, params):
    try:
        if name not in COMMANDS:
            raise ValueError("不支援的操作。")
        value = getattr(app, name)(params)
        response = {"id": request_id, "result": value}
    except ValueError as exc:
        response = {"id": request_id, "error": str(exc)}
    except Exception as exc:
        log_unhandled_command_error(app.logger, str(name), exc)
        response = {"id": request_id, "error": "本機資料或模型處理失敗。"}
    emit_json(response)
    if name == "open" and "result" in response:
        app.start_pending_stream(response["result"]["preview"]["id"])


def main():
    app = Workbench(event_sink=emit_json)
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="esur-rpc") as pool:
        for line in sys.stdin:
            request_id = None
            try:
                command = json.loads(line)
                request_id = command["id"]
                name = command["method"]
                params = command.get("params", {})
            except Exception as exc:
                log_unhandled_command_error(app.logger, "<parse>", exc)
                emit_json({"id": request_id, "error": "本機資料或模型處理失敗。"})
                continue
            if name == "open" and isinstance(params, dict):
                params["_revision"] = app._begin_import()
                pool.submit(_dispatch_command, app, request_id, name, params)
            elif name in ASYNC_COMMANDS:
                pool.submit(_dispatch_command, app, request_id, name, params)
            else:
                _dispatch_command(app, request_id, name, params)


if __name__ == "__main__":
    main()
