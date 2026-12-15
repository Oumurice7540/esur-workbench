"""Backend unit tests for manual draft prediction and legacy CSV cleaning bridge."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

DESKTOP_DIR = Path(__file__).resolve().parents[1]
if str(DESKTOP_DIR) not in sys.path:
    sys.path.insert(0, str(DESKTOP_DIR))

import backend  # noqa: E402
from esur_desktop import contract, k4_data, prepared_quality, prepared_training  # noqa: E402
from surgery_risk.intake_schema import INTAKE_FIELDS  # noqa: E402
from surgery_risk.real_data_spec import (  # noqa: E402
    CATEGORICAL_FEATURES,
    ENCOUNTER_COLUMN,
    NUMERICAL_FEATURES,
    PATIENT_COLUMN,
    TARGET_COLUMN,
)


def test_clean_workspace_only_loads_k4_after_explicit_import(tmp_path, monkeypatch):
    from bundle_fixture import _write_verified_synthetic_bundle

    workspace = tmp_path / "new"
    legacy = tmp_path / "legacy" / "bundle"
    _write_verified_synthetic_bundle(
        legacy, tmp_path / "legacy" / "report.json", candidate_id="legacy-model",
        model_version="人工舊套件", source_sha="a" * 64, split_sha="b" * 64,
    )
    monkeypatch.setenv("ESUR_WORKBENCH_CLEAN", "1")
    monkeypatch.setenv("ESUR_ELECTRON_TEST", "1")
    monkeypatch.setenv("ESUR_ELECTRON_PRIVATE", str(workspace))
    before = backend.k4_data.sha_file(legacy / "model.cbm")
    workbench = backend.Workbench()
    assert workbench.info({})["models"] == []
    assert workbench.report_catalog({})["rows"] == []
    assert not workbench.explore_info({})["ready"]
    assert backend.search_knowledge("0.5896886009317517") == []

    models = workbench.import_model({"path": str(legacy)})["models"]
    assert [model["name"] for model in models] == ["人工舊套件"]
    assert backend.k4_data.sha_file(workspace / "imported-default" / "model.cbm") == before
    assert backend.k4_data.sha_file(legacy / "model.cbm") == before
    assert backend.Workbench().info({})["models"] == models
    with pytest.raises(ValueError, match="已匯入"):
        workbench.import_model({"path": str(legacy)})


def _write_artificial_raw_csv(path: Path, *, valid_rows: int = 60) -> None:
    """Create a 2-header-row raw CSV matching INTAKE_FIELDS with valid and intentionally quarantined rows."""
    columns = list(INTAKE_FIELDS.keys())
    chinese_row = [f"說明_{col}" for col in columns]
    rows: list[list[str]] = [chinese_row, columns]

    def blank_row() -> dict[str, str]:
        return {col: "" for col in columns}

    for idx in range(valid_rows):
        row = blank_row()
        label = idx % 2
        row[PATIENT_COLUMN] = f"SYN-P-{idx:03d}"
        row[ENCOUNTER_COLUMN] = f"SYN-E-{idx:03d}"
        row[TARGET_COLUMN] = str(label)
        row["OPtm_hr"] = "24" if label == 1 else "96"
        row["age"] = "0" if idx == 0 else str(30 + (idx % 50))
        row["psex"] = "1" if idx % 2 == 0 else "2"
        row["triageid"] = str((idx % 4) + 1)
        row["hbp1"] = str(110 + (idx % 20))
        row["lbp1"] = str(70 + (idx % 10))
        row["pulse1"] = str(80 + (idx % 25))
        row["RTALP"] = "0" if idx == 1 else ("" if idx % 5 == 0 else str(60 + (idx % 30)))
        row["etgcse"] = "4"
        row["etgcsv"] = "5"
        row["etgcsm"] = "6"
        rows.append([row[col] for col in columns])

    # 1. Missing patient ID
    q1 = blank_row()
    q1[ENCOUNTER_COLUMN] = "SYN-Q-001"
    q1[TARGET_COLUMN] = "0"
    rows.append([q1[col] for col in columns])

    # 2. Invalid target label
    q2 = blank_row()
    q2[PATIENT_COLUMN] = "SYN-PQ-002"
    q2[ENCOUNTER_COLUMN] = "SYN-Q-002"
    q2[TARGET_COLUMN] = "2"
    rows.append([q2[col] for col in columns])

    # 3. Negative surgery interval
    q3 = blank_row()
    q3[PATIENT_COLUMN] = "SYN-PQ-003"
    q3[ENCOUNTER_COLUMN] = "SYN-Q-003"
    q3[TARGET_COLUMN] = "1"
    q3["OPtm_hr"] = "-5"
    rows.append([q3[col] for col in columns])

    # 4. Unresolved numeric value (<0.1) in a real BASE_PROFILE numerical feature
    q4 = blank_row()
    q4[PATIENT_COLUMN] = "SYN-PQ-004"
    q4[ENCOUNTER_COLUMN] = "SYN-Q-004"
    q4[TARGET_COLUMN] = "0"
    q4["RTALP"] = "<0.1"
    rows.append([q4[col] for col in columns])

    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(rows)


def test_info_and_manual_predict_distinguish_blank_from_zero_and_preserve_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("ESUR_ELECTRON_TEST", "1")
    monkeypatch.setenv("ESUR_ELECTRON_PRIVATE", str(tmp_path / "private"))
    wb = backend.Workbench()
    info = wb.info({})
    raw_fields = info["rawFields"]
    assert len(raw_fields) == len(contract.RAW_ORDER) == 143
    assert sum(1 for item in raw_fields if item["kind"] == "numeric") == len(contract.NUMERICAL)
    assert sum(1 for item in raw_fields if item["kind"] == "binary") == len(contract.BINARY)
    assert sum(1 for item in raw_fields if item["kind"] == "categorical") == len(contract.RAW_CATEGORICAL) - len(contract.BINARY)

    # Standalone manual prediction works even with zero imported dataset (using demo model if no formal bundle in private dir)
    base = {name: "" for name in contract.RAW_ORDER}
    base.update(info["manualSample"])
    with_zero = {**base, "hage_y": "0", "VS_breathe3": "0", "consult": "0"}
    with_blank = {**base, "hage_y": "", "VS_breathe3": "", "consult": ""}
    parsed_zero = contract.parse_input(with_zero)
    parsed_blank = contract.parse_input(with_blank)
    assert parsed_zero["hage_y"] == 0.0 and parsed_blank["hage_y"] is None
    assert parsed_zero["VS_breathe3"] == 0.0 and parsed_blank["VS_breathe3"] is None
    assert parsed_zero["consult"] == "0" and parsed_blank["consult"] is None
    res_zero = wb.predict_manual({"fields": with_zero, "standalone": True})
    res_blank = wb.predict_manual({"fields": with_blank, "standalone": True})
    assert res_zero["manual"] is True
    assert res_zero["sourceLabel"] == "手動草稿（人工案例）"
    assert res_zero["score"] != res_blank["score"]
    assert wb.last_analysis is not None

    # Invalid numeric / binary input raises ValueError
    with pytest.raises(ValueError, match="確切數值"):
        wb.predict_manual({"fields": {**base, "LAB_WBC": "<0.1"}, "standalone": True})
    with pytest.raises(ValueError, match="0、1"):
        wb.predict_manual({"fields": {**base, "IMG_CT": "2"}, "standalone": True})

    # Modifying an imported sample row via predict_manual must not mutate self.dataset
    wb.sample({})
    orig_row2 = wb.fields_at(2)
    modified = {**orig_row2, "hage_y": "85", "LAB_WBC": ""}
    res_mod = wb.predict_manual({"fields": modified, "sourcePosition": 2, "standalone": False})
    assert res_mod["sourceLabel"] == "手動草稿（改自第 2 筆）"
    assert wb.fields_at(2) == orig_row2


def test_cleaning_preview_export_and_development_inspection_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("ESUR_ELECTRON_TEST", "1")
    monkeypatch.setenv("ESUR_ELECTRON_PRIVATE", str(tmp_path / "private"))
    wb = backend.Workbench()
    source = tmp_path / "raw_artificial.csv"
    _write_artificial_raw_csv(source, valid_rows=60)
    before_bytes = source.read_bytes()

    # Export before preview must be rejected
    dest = tmp_path / "cleaned-out"
    with pytest.raises(ValueError, match="先使用目前設定完成試跑"):
        wb.cleaning_export({"source": str(source), "encoding": "utf-8-sig", "headerRecord": 2, "destination": str(dest)})

    # Dry-run preview
    report = wb.cleaning_preview({"source": str(source), "encoding": "utf-8-sig", "headerRecord": 2})
    assert report["records"]["total"] == 64
    assert report["records"]["acceptedCandidates"] == 60
    assert report["records"]["quarantined"] == 4
    assert report["cv"]["status"] == "verified"
    assert report["ruleSummary"] == {
        "numericalCount": len(NUMERICAL_FEATURES),
        "categoricalCount": len(CATEGORICAL_FEATURES),
    }
    reason_counts = {item["code"]: item["count"] for item in report["quarantineReasons"]}
    assert reason_counts["PATIENT_ID_MISSING"] == 1
    assert reason_counts["TARGET_MISSING_OR_INVALID"] == 1
    assert reason_counts["SURGERY_INTERVAL_NEGATIVE"] == 1
    assert reason_counts["FEATURE_NUMERIC_UNRESOLVED"] == 1
    assert not dest.exists()

    # Export to new directory, verify source untouched
    exported = wb.cleaning_export({
        "source": str(source),
        "encoding": "utf-8-sig",
        "headerRecord": 2,
        "destination": str(dest),
    })
    assert exported["canLoadDevelopment"] is True
    assert source.read_bytes() == before_bytes
    for filename in ("prepared.csv", "quarantine.csv", "fold_assignments.csv", "preparation_schema.json", "summary.json"):
        assert (dest / filename).is_file()

    # Verify prepared.csv & quarantine.csv contents
    prepared_path = dest / "prepared.csv"
    with prepared_path.open("r", encoding="utf-8", newline="") as stream:
        prepared_rows = list(csv.reader(stream))
    assert len(prepared_rows) == 61  # 1 header + 60 candidates
    with (dest / "quarantine.csv").open("r", encoding="utf-8", newline="") as stream:
        quarantine_rows = list(csv.reader(stream))
    assert len(quarantine_rows) == 5  # 1 header + 4 quarantined

    # Feed exported prepared.csv into the existing development data inspection pipeline
    schema = wb.training_schema({"path": str(prepared_path)})
    assert schema["mapping"]["label"] == TARGET_COLUMN
    assert schema["mapping"]["group"] == PATIENT_COLUMN
    assert schema["mapping"]["encounter"] == ENCOUNTER_COLUMN
    inspected = wb.training_inspect({"path": str(prepared_path), "mode": prepared_training.MODE, "mapping": schema["mapping"]})
    assert inspected["ok"] is True
    assert inspected["rows"] == 60
    assert inspected["positives"] == 30
    assert len(inspected["preparedFeatures"]) == len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES)
    assert inspected["preparedQuality"]["duplicates"]["groups"] == 0
    # Verify outer-5-inner-3 grouped plans succeed
    table = prepared_training.read_table(prepared_path, schema["mapping"])
    plans = prepared_training.grouped_plans(table.truth, table.groups, k4_data.SEED)
    assert len(plans) == 5
    quality = prepared_quality.summarize(table)
    assert quality["shift"]["count"] == 0
