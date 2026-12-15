"""Read local ESUR tables without spreadsheet type inference for CSV cells."""

from contextlib import contextmanager
import csv
from itertools import chain
from pathlib import Path

from openpyxl import load_workbook


TABLE_SUFFIXES = (".xlsx", ".csv")
TABLE_FILTER = "ESUR 資料 (*.xlsx *.csv);;Excel 工作簿 (*.xlsx);;CSV (*.csv)"


@contextmanager
def table_rows(path: Path, *, preferred_sheet: str = ""):
    if path.suffix.lower() == ".csv":
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                yield csv.reader(stream, strict=True)
        except (UnicodeError, csv.Error) as error:
            raise ValueError("無法解析 CSV。請使用逗號分隔的 UTF-8 CSV（可含 BOM）。") from error
        return
    if path.suffix.lower() != ".xlsx":
        raise ValueError("請選擇 ESUR 的 .xlsx 或 .csv 檔。")
    try:
        book = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    except Exception:
        raise ValueError("無法以唯讀方式開啟這個 Excel 檔。") from None
    try:
        if preferred_sheet and preferred_sheet in book.sheetnames:
            sheet = book[preferred_sheet]
        elif len(book.worksheets) == 1:
            sheet = book.worksheets[0]
        else:
            raise ValueError("請提供一張資料工作表，或使用指定的 ESUR 訓練工作表。")
        yield sheet.values
    finally:
        book.close()


def split_header(records, required):
    first = tuple(next(records, ()))
    if set(required).issubset(first):
        return first, records
    second = tuple(next(records, ()))
    if len(set(required).intersection(second)) > len(set(required).intersection(first)):
        return second, records
    return first, chain((second,), records)


def data_rows(records, *, csv_width: int | None = None):
    for record in records:
        if csv_width is not None:
            if not record:
                continue
            if len(record) != csv_width:
                raise ValueError("CSV 資料列的欄數與標頭不符，請檢查分隔符及引號。")
        elif not any(value is not None for value in record):
            continue
        yield record
