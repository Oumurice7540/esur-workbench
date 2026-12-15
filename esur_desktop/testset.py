"""Read only K4 input columns from an ESUR table, in file order."""

from dataclasses import dataclass
from pathlib import Path

from .contract import RAW_ORDER, text
from .tabular import data_rows, split_header, table_rows


@dataclass(frozen=True)
class WorksheetCases:
    filename: str
    rows: tuple[tuple[str, ...], ...]
    size_bytes: int | None = None
    column_count: int | None = None

    def fields_at(self, position):
        if not 1 <= position <= len(self.rows):
            raise IndexError("worksheet row out of range")
        return dict(zip(RAW_ORDER, self.rows[position - 1], strict=True))


def read_cases(path: Path):
    try:
        size_bytes = path.stat().st_size
    except OSError:
        size_bytes = None
    with table_rows(path) as records:
        return cases_from_rows(path, records, size_bytes)


def cases_from_rows(path, records, size_bytes):
    header, records = split_header(records, RAW_ORDER)
    names = [value for value in header if isinstance(value, str) and value]
    if len(names) != len(set(names)):
        raise ValueError("測試檔含有重複的欄名。")
    positions = {name: index for index, name in enumerate(header) if name in RAW_ORDER}
    missing = [name for name in RAW_ORDER if name not in positions]
    if missing:
        raise ValueError("測試檔缺少 K4 原始欄位　" + "、".join(missing) + "。")
    indices = tuple(positions[name] for name in RAW_ORDER)
    csv_width = len(header) if path.suffix.lower() == ".csv" else None
    rows = tuple(
        tuple(text(record[index]) if index < len(record) else "" for index in indices)
        for record in data_rows(records, csv_width=csv_width)
    )
    if not rows:
        raise ValueError("測試檔沒有可預覽的資料列。")
    return WorksheetCases(path.name, rows, size_bytes, len(names))
