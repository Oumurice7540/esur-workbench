import csv
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_preview import LocalPreview, MAX_GRID_CELLS, is_legacy_raw_csv
from surgery_risk.real_data_spec import VITALS_PROFILE


def test_large_csv_keeps_tail_access_beyond_previous_grid_limit(tmp_path):
    path = tmp_path / "large.csv"
    width = 130
    size = MAX_GRID_CELLS // width + 1
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([f"column-{index}" for index in range(width)])
        for index in range(1, size + 1):
            writer.writerow([f"{index:06}", "a,workbook\nvalue", *([""] * (width - 2))])
    preview = LocalPreview.open(path)
    first = preview.grid_window(0, 1)
    last = preview.grid_window(0, size)
    assert first["total"] == size
    assert first["rows"][0]["cells"][:2] == ["000001", "a,workbook\nvalue"]
    assert last["rows"][0]["number"] == size + 1
    assert last["rows"][0]["cells"][0] == f"{size:06}"
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="重新開啟"):
        preview.grid_window(0, 1)


def test_legacy_latin1_preview_uses_second_header_and_preserves_ragged_row(tmp_path):
    path = tmp_path / "old.csv"
    columns = VITALS_PROFILE.required_columns
    with path.open("w", encoding="latin1", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["café"])
        writer.writerow(columns)
        writer.writerow(["synthetic", "record", "0"])
    assert is_legacy_raw_csv(path)
    preview = LocalPreview.open(path)
    grid = preview.grid_window(0, 1)
    assert grid["headerRow"] == 2
    assert grid["headers"] == columns
    assert grid["rows"] == [{"number": 3, "cells": ["synthetic", "record", "0"]}]
    assert not preview.info()["linked"]
    assert "清洗版" in preview.info()["notice"]
