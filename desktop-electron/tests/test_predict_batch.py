"""Unit tests for multi-row CSV batch prediction and CSV result export."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from backend import Workbench


def _make_workbench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workbench:
    private_dir = tmp_path / "workspace"
    monkeypatch.setenv("ESUR_ELECTRON_TEST", "1")
    monkeypatch.setenv("ESUR_ELECTRON_PRIVATE", str(private_dir))
    return Workbench()


def _train_and_save_manual_model(wb: Workbench, tmp_path: Path) -> str:
    train_csv = tmp_path / "train.csv"
    rows = [
        f"{(i // 2) % 2},P{i // 2},{100 + ((i // 2) % 2) * 40 + (i % 5)},{'A' if i % 3 else 'B'}"
        for i in range(120)
    ]
    train_csv.write_text("outcome,patient_id,reading,category\n" + "\n".join(rows) + "\n", encoding="utf-8")
    wb.manual_inspect({"path": str(train_csv), "encoding": "utf-8-sig", "headerRow": 1})
    wb.manual_clean_apply({
        "mode": "prepared",
        "mapping": {"label": "outcome", "group": "patient_id", "encounter": "", "positive": "1", "negative": "0"},
    })
    wb.manual_split({"holdoutRatio": 0.2, "seed": 20260914})
    wb.manual_train({
        "features": ["reading", "category"],
        "featureTypes": {"reading": "numeric", "category": "categorical"},
        "missingStrategy": "native",
        "hyperparams": {
            "iterations": 30,
            "depth": 4,
            "learningRate": 0.1,
            "classWeight": 1,
            "optimizeThreshold": True,
            "fixedThreshold": 0.5,
        },
    })
    saved = wb.manual_save({"name": "批次預測測試模型", "activate": True})
    return saved["saved"]["id"]


def test_predict_batch_and_export_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wb = _make_workbench(tmp_path, monkeypatch)
    model_id = _train_and_save_manual_model(wb, tmp_path)
    assert wb.active_model == model_id

    batch_csv = tmp_path / "batch_input.csv"
    batch_csv.write_text(
        "case_id,reading,category\n"
        "C1,142,A\n"
        "C2,101,B\n"
        "C3,144,A\n"
        "C4,,B\n",
        encoding="utf-8",
    )
    wb.open({"path": str(batch_csv)})

    result = wb.predict_batch({})
    assert result["modelId"] == model_id
    assert result["filename"] == "batch_input.csv"
    assert result["total"] == 4
    assert result["positives"] + result["negatives"] == 4
    assert result["truncated"] is False
    assert result["previewColumns"] == ["reading", "category"]
    assert len(result["rows"]) == 4
    assert result["rows"][0]["position"] == 1
    assert result["rows"][0]["values"]["reading"] == "142"

    # Single-row manual prediction matches batch row 1 score
    single = wb.predict_manual({"fields": {"reading": "142", "category": "A"}})
    assert single["score"] == pytest.approx(result["rows"][0]["score"], abs=1e-9)

    out_csv = tmp_path / "predictions_out.csv"
    exported = wb.export_batch_prediction({"path": str(out_csv)})
    assert exported["rows"] == 4
    assert out_csv.is_file()
    df = pd.read_csv(out_csv, encoding="utf-8-sig")
    assert list(df["row_number"]) == [1, 2, 3, 4]
    assert list(df["case_id"]) == ["C1", "C2", "C3", "C4"]
    assert set(("predicted_score", "threshold", "predicted_positive", "predicted_label")).issubset(df.columns)


def test_predict_batch_rejects_missing_columns_and_unloaded_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wb = _make_workbench(tmp_path, monkeypatch)
    _train_and_save_manual_model(wb, tmp_path)

    with pytest.raises(ValueError, match="請先匯入"):
        wb.predict_batch({})

    bad_csv = tmp_path / "missing_col.csv"
    bad_csv.write_text("reading\n120\n", encoding="utf-8")
    wb.open({"path": str(bad_csv)})
    with pytest.raises(ValueError, match="category"):
        wb.predict_batch({})


def test_import_workbench_bundle_predicts_and_deletes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wb1 = _make_workbench(tmp_path / "src", monkeypatch)
    orig_id = _train_and_save_manual_model(wb1, tmp_path)
    bundle_dir = wb1._manual_models_root / orig_id / "bundle"
    orig_pred = wb1.predict_manual({"fields": {"reading": "142", "category": "A"}})

    wb2 = _make_workbench(tmp_path / "dst", monkeypatch)
    imported = wb2.import_model({"path": str(bundle_dir)})
    assert len(imported["models"]) == 1
    imp_id = imported["models"][0]["id"]
    assert imported["activeModel"] == imp_id
    imp_pred = wb2.predict_manual({"fields": {"reading": "142", "category": "A"}})
    assert imp_pred["score"] == pytest.approx(orig_pred["score"], abs=1e-9)

    after_delete = wb2.delete_model({"id": imp_id})
    assert after_delete["models"] == []
