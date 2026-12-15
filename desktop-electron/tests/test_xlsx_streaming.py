"""Unit tests for single-pass progressive XLSX streaming, parity with testset.read_cases, and last-import-wins cancellation."""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

from openpyxl import Workbook

DESKTOP_DIR = Path(__file__).resolve().parents[1]
if str(DESKTOP_DIR) not in sys.path:
    sys.path.insert(0, str(DESKTOP_DIR))

import backend  # noqa: E402
import file_preview  # noqa: E402
from esur_desktop import contract, demo, testset  # noqa: E402


def _make_esur_xlsx(path: Path, *, rows: int, tag: str, age_offset: int = 0) -> None:
    headers = ("hisnummark", *contract.RAW_ORDER, "OPwithin72hr")
    desc = ["識別", *(contract.field_label(name) for name in contract.RAW_ORDER), "標籤"]
    base = demo.example_fields()
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("Data")
    ws.append(desc)
    ws.append(list(headers))
    for idx in range(1, rows + 1):
        rec = dict(base)
        rec["hage_y"] = 0 if idx == 1 else (age_offset + (idx % 60))
        rec["LAB_WBC"] = "" if idx % 4 == 0 else ("NA" if idx % 11 == 0 else float(8 + (idx % 12)))
        rec["VS_pulse1"] = 75 + (idx % 35)
        rec["IMG_CT"] = 1 if idx % 2 == 0 else 0
        rec["ER_hicd10_0"] = "K35.80" if idx % 2 == 0 else "Z00.00"
        row_vals = [f"{tag}-{idx:04d}"]
        for name in contract.RAW_ORDER:
            v = rec.get(name)
            row_vals.append(None if v == "" else v)
        row_vals.append(None)
        ws.append(row_vals)
        if idx in (25, 250):
            ws.append([None] * len(headers))
    wb.save(path)
    wb.close()


def test_xlsx_single_pass_streaming_matches_testset_and_calls_load_workbook_once(tmp_path, monkeypatch):
    from bundle_fixture import _write_verified_synthetic_bundle

    monkeypatch.setenv("ESUR_ELECTRON_TEST", "1")
    monkeypatch.setenv("ESUR_ELECTRON_PRIVATE", str(tmp_path / "private"))
    xlsx = tmp_path / "cohort_600.xlsx"
    _make_esur_xlsx(xlsx, rows=600, tag="C600")

    # Ground truth via legacy testset.read_cases
    legacy_cases = testset.read_cases(xlsx)
    assert len(legacy_cases.rows) == 600

    # Spy on openpyxl.load_workbook and testset.read_cases
    load_calls = 0
    real_load = file_preview.load_workbook

    def counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return real_load(*args, **kwargs)

    def forbid_read_cases(_path):
        raise AssertionError("XLSX open must not run a second pass through testset.read_cases")

    monkeypatch.setattr(file_preview, "load_workbook", counted_load)
    monkeypatch.setattr(testset, "read_cases", forbid_read_cases)

    events: list[dict] = []
    done_ev = threading.Event()

    def sink(ev):
        events.append(ev)
        if ev.get("event") == "xlsx_load" and ev.get("done"):
            done_ev.set()

    wb = backend.Workbench(event_sink=sink)
    model_dir = tmp_path / "synthetic-model"
    _write_verified_synthetic_bundle(
        model_dir, tmp_path / "report.json", candidate_id="streaming-fixture",
        model_version="人工驗收", source_sha="a" * 64, split_sha="b" * 64,
    )
    info = wb.import_model({"path": str(model_dir)})
    wb.model({"id": info["models"][0]["id"]})
    opened = wb.open({"path": str(xlsx)})
    assert opened["preview"]["linked"] is True
    assert opened["preview"]["loading"] is True
    assert opened["preview"]["loadedRows"] == file_preview.XLSX_FIRST_BATCH_ROWS
    assert opened["data"]["dataset"]["loading"] is True
    assert opened["data"]["dataset"]["count"] == file_preview.XLSX_FIRST_BATCH_ROWS

    # First batch is already readable & predictable before background stream even starts
    first_window = wb.preview_grid({"id": opened["preview"]["id"], "sheet": 0, "anchor": 1})
    assert len(first_window["rows"]) == 72
    assert first_window["loading"] is True
    pred_first = wb.predict({"position": 1})

    # Start deferred remainder stream (exact same flow as main() loop)
    wb.start_pending_stream()
    assert done_ev.wait(timeout=15.0)

    # Single scan verified
    assert load_calls == 1
    assert any(ev.get("done") and ev.get("loaded") == 600 for ev in events)
    assert wb.preview.info()["loading"] is False
    assert wb.preview.info()["loadedRows"] == 600

    # Exact row order, column mapping, missing/zero parity across ALL 600 rows
    streamed_rows = wb.dataset.wait_complete()
    assert len(streamed_rows) == len(legacy_cases.rows) == 600
    assert streamed_rows == legacy_cases.rows
    for pos in (1, 2, 26, 251, 600):
        assert wb.fields_at(pos) == legacy_cases.fields_at(pos)

    # Prediction parity on row 1 (predicted during first batch) vs row 1 after full load
    pred_after = wb.predict({"position": 1})
    assert math.isclose(pred_first["score"], pred_after["score"], rel_tol=0, abs_tol=1e-12)
    assert pred_first["positive"] == pred_after["positive"]
    wb.preview.close()


def test_switching_files_cancels_previous_stream_and_drops_stale_events(tmp_path, monkeypatch):
    monkeypatch.setenv("ESUR_ELECTRON_TEST", "1")
    monkeypatch.setenv("ESUR_ELECTRON_PRIVATE", str(tmp_path / "private"))
    slow_a = tmp_path / "slow_a.xlsx"
    fast_b = tmp_path / "final_b.xlsx"
    _make_esur_xlsx(slow_a, rows=1200, tag="A", age_offset=10)
    _make_esur_xlsx(fast_b, rows=5, tag="B", age_offset=40)

    events: list[dict] = []
    wb = backend.Workbench(event_sink=events.append)

    opened_a = wb.open({"path": str(slow_a)})
    id_a = opened_a["preview"]["id"]
    assert opened_a["preview"]["loading"] is True
    wb.start_pending_stream()

    # Immediately switch to File B while File A is streaming in background
    opened_b = wb.open({"path": str(fast_b)})
    id_b = opened_b["preview"]["id"]
    wb.start_pending_stream()
    assert opened_b["preview"]["name"] == "final_b.xlsx"
    assert opened_b["preview"]["loading"] is False
    assert opened_b["data"]["dataset"]["count"] == 5

    # Give any background thread time to wind down and confirm ZERO stale events from File A appear after switch
    events_after_switch_start = len(events)
    time.sleep(0.4)
    stale_after_switch = [ev for ev in events[events_after_switch_start:] if ev.get("previewId") == id_a]
    assert stale_after_switch == []
    assert wb.preview.id == id_b
    assert wb.dataset.filename == "final_b.xlsx"
    assert wb.row({"position": 2})["fields"][0]["value"] == "42"
    wb.preview.close()
