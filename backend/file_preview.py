"""Local, read-only readers for the Electron preview pane."""

from array import array
from base64 import b64encode
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import csv
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory
import threading
from uuid import uuid4

from openpyxl import load_workbook

from esur_desktop.file_revision import file_revision
from esur_desktop.contract import RAW_ORDER, text as contract_text
from surgery_risk.real_data_spec import FEATURE_ORDER as CLEANING_FEATURE_ORDER, VITALS_PROFILE


TABLES = (".xlsx", ".csv")
DOCUMENTS = (".pdf", ".docx", ".doc", ".txt")
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_GRID_CELLS = 4_000_000
XLSX_FIRST_BATCH_ROWS = 120
XLSX_PROGRESS_STEP = 500
_ESUR_HEADERS = frozenset(RAW_ORDER)
_LEGACY_HEADERS = frozenset(VITALS_PROFILE.required_columns)
_EMERGENCY_HEADERS = frozenset(CLEANING_FEATURE_ORDER) | frozenset({"hisnummark", "hcaseno", "OPwithin72hr"})


def decode_text(raw):
    for encoding in (("utf-16",) if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp950")):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            continue
    raise ValueError("文字編碼無法辨識。請使用 UTF-8、帶 BOM 的 UTF-16 或繁體中文 Big5。")


def cell_text(value):
    if value is None:
        return ""
    return str(value)


def _header_position(first, second):
    def score(row):
        return max(len(columns.intersection(row)) for columns in (_ESUR_HEADERS, _LEGACY_HEADERS, _EMERGENCY_HEADERS))
    return 2 if score(second) > score(first) else 1


def is_legacy_raw_csv(path):
    if path.suffix.lower() != ".csv":
        return False
    try:
        with path.open(encoding="latin1", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            first, second = next(rows, ()), next(rows, ())
    except (OSError, csv.Error):
        return False
    return (
        (_LEGACY_HEADERS.issubset(second) or _EMERGENCY_HEADERS.issubset(second))
        and not (_LEGACY_HEADERS.issubset(first) or _EMERGENCY_HEADERS.issubset(first))
    )


def _source_version(path):
    return file_revision(path.resolve())


@dataclass
class CsvRecords:
    path: Path
    encoding: str
    version: tuple[int, ...]
    offsets: Sequence[int]
    numbers: Sequence[int]
    snapshot: list | None = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, window):
        if _source_version(self.path) != self.version:
            raise ValueError("CSV 在預覽期間已變更，請重新開啟。")
        with self.path.open(encoding=self.encoding, newline="") as stream:
            rows = csv.reader(iter(stream.readline, ""), strict=True)
            records = []
            for index in range(*window.indices(len(self))):
                stream.seek(self.offsets[index])
                records.append((self.numbers[index], next(rows)))
        if _source_version(self.path) != self.version:
            raise ValueError("CSV 在預覽期間已變更，請重新開啟。")
        return records


@dataclass
class Grid:
    headers: tuple[str, ...]
    header_row: int
    records: list[tuple[int, tuple[str, ...]]] | CsvRecords
    esur_columns: bool
    row_before_header: tuple[str, ...] | None = None
    _lock: object | None = None
    loading: bool = False

    @classmethod
    def from_rows(cls, rows, csv_input=False):
        rows = iter(rows)
        first = tuple(next(rows, ()))
        second = tuple(next(rows, ()))
        header_row = _header_position(first, second)
        header = second if header_row == 2 else first
        row_before_header = tuple(map(cell_text, first)) if header_row == 2 else None
        records = []
        width = max(len(header), len(row_before_header or ()))
        cell_count = len(header) + len(row_before_header or ())

        def add(number, raw):
            nonlocal width, cell_count
            if not raw or (not csv_input and all(value is None for value in raw)):
                return
            width = max(width, len(raw))
            cell_count += len(raw)
            if width > 2048 or cell_count > MAX_GRID_CELLS:
                raise ValueError("工作表超過預覽容量上限（2,048 欄或 400 萬儲存格）。")
            records.append((number, tuple(map(cell_text, raw))))

        if header_row == 1:
            add(2, second)
        for number, raw in enumerate(rows, start=3):
            add(number, raw)
        if width > 2048:
            raise ValueError("工作表超過預覽容量上限（2,048 欄）。")
        headers = tuple(map(cell_text, header)) + ("",) * (width - len(header))
        return cls(headers, header_row, records, _ESUR_HEADERS.issubset(header), row_before_header)

    @classmethod
    def from_csv(cls, path, cancelled=None):
        version = _source_version(path)
        with path.open("rb") as stream:
            bom = stream.read(2)
        encodings = ("utf-16",) if bom in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp950")
        if is_legacy_raw_csv(path):
            encodings += ("latin1",)
        for encoding in encodings:
            try:
                return cls._index_csv(path, encoding, version, cancelled)
            except UnicodeError:
                continue
        raise ValueError("CSV 編碼無法辨識。請使用 UTF-8、帶 BOM 的 UTF-16 或繁體中文 Big5。")

    @classmethod
    def _index_csv(cls, path, encoding, version, cancelled):
        offsets, numbers = [], array("Q")
        with path.open(encoding=encoding, newline="") as stream:
            rows = csv.reader(iter(stream.readline, ""), strict=True)
            first = next(rows, ())
            second_offset = stream.tell()
            second = next(rows, ())
            # Keep only a bounded, exact csv.reader snapshot. Offsets remain
            # authoritative for large files and random-access preview.
            cells = len(first) + len(second)
            snapshot = [tuple(first), tuple(second)] if path.stat().st_size <= 8*1024**2 else None
            header_row = _header_position(first, second)
            header = second if header_row == 2 else first
            row_before_header = tuple(first) if header_row == 2 else None
            width = max(len(header), len(row_before_header or ()))
            if header_row == 1 and second:
                offsets.append(second_offset)
                numbers.append(2)
                width = max(width, len(second))
            number = 2
            while True:
                offset = stream.tell()
                row = next(rows, None)
                if row is None:
                    break
                number += 1
                if number % 128 == 0 and cancelled and cancelled():
                    raise ValueError("已取消舊檔案的匯入。")
                if snapshot is not None:
                    cells += len(row)
                    if cells > 650000 or number > 50000:
                        snapshot = None
                    else:
                        snapshot.append(tuple(row))
                if row:
                    offsets.append(offset)
                    numbers.append(number)
                    width = max(width, len(row))
                    if width > 2048:
                        raise ValueError("CSV 超過 2,048 欄的預覽上限。")
        if width > 2048:
            raise ValueError("CSV 超過 2,048 欄的預覽上限。")
        if _source_version(path) != version:
            raise ValueError("CSV 在預覽期間已變更，請重新開啟。")
        headers = tuple(header) + ("",) * (width - len(header))
        return cls(headers, header_row, CsvRecords(path, encoding, version, offsets, numbers, snapshot),
                   _ESUR_HEADERS.issubset(header), row_before_header)

    def window(self, anchor, linked):
        if self._lock is not None:
            with self._lock:
                total = len(self.records)
                headers = self.headers
                clamped = min(max(1, anchor), max(total, 1))
                slice_rows = list(self.records[clamped - 1:clamped + 71])
                loading = self.loading
        else:
            total = len(self.records)
            headers = self.headers
            clamped = min(max(1, anchor), max(total, 1))
            slice_rows = self.records[clamped - 1:clamped + 71]
            loading = self.loading
        return {
            "headers": headers,
            "headerRow": self.header_row,
            "rowBeforeHeader": self.row_before_header,
            "total": total,
            "first": clamped,
            "linked": linked,
            "loading": loading,
            "rows": [{"number": number, "cells": cells} for number, cells in slice_rows],
        }


class StreamingCases:
    """Thread-safe ESUR prediction cases backed by the SAME single-pass XLSX stream as Grid."""

    def __init__(self, filename, size_bytes, column_count, case_rows, lock, cond, state):
        self.filename = filename
        self.size_bytes = size_bytes
        self.column_count = column_count
        self._case_rows = case_rows
        self._lock = lock
        self._cond = cond
        self._state = state

    @property
    def loading(self):
        with self._lock:
            return not self._state["done"]

    @property
    def rows(self):
        with self._lock:
            return tuple(self._case_rows)

    def loaded_count(self):
        with self._lock:
            return len(self._case_rows)

    def wait_for_row(self, position):
        with self._cond:
            while len(self._case_rows) < position and not self._state["done"]:
                self._cond.wait(timeout=0.05)
            if self._state["cancelled"]:
                raise ValueError("資料已切換，請重新操作。")
            if self._state["error"]:
                raise ValueError(self._state["error"])
            if position < 1 or position > len(self._case_rows):
                raise ValueError("資料列編號超出範圍。")
            return self._case_rows[position - 1]

    def wait_complete(self):
        with self._cond:
            while not self._state["done"]:
                self._cond.wait(timeout=0.05)
            if self._state["cancelled"]:
                raise ValueError("資料已切換，請重新操作。")
            if self._state["error"]:
                raise ValueError(self._state["error"])
            return tuple(self._case_rows)

    def fields_at(self, position):
        if type(position) is not int or position < 1:
            raise ValueError("資料列編號超出範圍。")
        row = self.wait_for_row(position)
        return dict(zip(RAW_ORDER, row, strict=True))


def word_pdf(path):
    office = shutil.which("soffice")
    if not office and os.name == "nt":
        default = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "LibreOffice/program/soffice.com"
        office = str(default) if default.is_file() else None
    if not office:
        raise ValueError("Word 預覽需要本機 LibreOffice。安裝後即可預覽 DOC 和 DOCX。")
    with TemporaryDirectory(prefix="esur-preview-") as directory:
        temp = Path(directory)
        profile = temp / "profile"
        profile.joinpath("user").mkdir(parents=True)
        profile.joinpath("user/registrymodifications.xcu").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
            '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
            '<prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop></item>'
            '<item oor:path="/org.openoffice.Office.Writer/Content/Update">'
            '<prop oor:name="Link" oor:op="fuse"><value>0</value></prop>'
            '<prop oor:name="Field" oor:op="fuse"><value>false</value></prop>'
            '<prop oor:name="Chart" oor:op="fuse"><value>false</value></prop></item></oor:items>',
            encoding="utf-8",
        )
        # A fixed temporary filename avoids collisions with original names or the Office profile.
        source = temp / f"document{path.suffix.lower()}"
        shutil.copyfile(path, source)
        try:
            subprocess.run(
                [office, f"-env:UserInstallation={profile.as_uri()}", "--headless", "--convert-to",
                 "pdf:writer_pdf_Export", "--outdir", str(temp), str(source)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=35, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            rendered = temp / "document.pdf"
            if rendered.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("Word 轉出的預覽超過 64 MB。")
            return rendered.read_bytes()
        except (OSError, subprocess.SubprocessError):
            raise ValueError("無法預覽 Word 檔。請確認檔案完整、未加密，或先另存為 PDF。") from None


class LocalPreview:
    def __init__(self, name, kind):
        self.name = name
        self.kind = kind
        self.id = uuid4().hex
        self.sheets = []
        self.grid = None
        self.sheet = 0
        self.linked = False
        self.book = None
        self.pdf = None
        self.content = None
        self.cases = None
        self.loading = False
        self._raw_xlsx_bytes = None
        self._stream_lock = None
        self._stream_cond = None
        self._stream_state = None
        self._stream_cancel = None
        self._stream_thread = None

    @classmethod
    def open(cls, path, *, on_progress=None, first_batch_rows=XLSX_FIRST_BATCH_ROWS, defer_stream=False, cancelled=None, reuse_grid=None):
        suffix = path.suffix.lower()
        if suffix not in (*TABLES, *DOCUMENTS):
            raise ValueError("請開啟 XLSX、CSV、PDF、TXT、DOCX 或 DOC 檔。")
        if not path.is_file():
            raise ValueError("找不到指定的本機檔案，請核對路徑。")
        size = path.stat().st_size
        if size > MAX_FILE_BYTES or (suffix == ".txt" and size > 4 * 1024 * 1024):
            raise ValueError("檔案超過預覽容量上限（一般文件 64 MB，TXT 4 MB）。")
        if suffix == ".txt":
            preview = cls(path.name, "text")
            preview.content = decode_text(path.read_bytes())
            return preview
        if suffix in TABLES:
            preview = cls(path.name, "grid")
            try:
                if suffix == ".csv":
                    preview.sheets = ["CSV"]
                    preview.grid = reuse_grid or Grid.from_csv(path, cancelled)
                else:
                    preview._open_xlsx_streaming(
                        path,
                        size,
                        on_progress=on_progress,
                        first_batch_rows=first_batch_rows,
                        defer_stream=defer_stream,
                    )
            except ValueError:
                preview.close()
                raise
            except Exception:
                preview.close()
                raise ValueError("無法讀取表格。請確認檔案格式正確且未加密。") from None
            return preview
        try:
            from pypdfium2 import PdfDocument, PdfiumError
        except ImportError:
            raise ValueError("PDF 預覽元件尚未安裝。請以 ESUR 啟動檔重新開啟工作台。") from None
        preview = cls(path.name, "pages")
        raw = path.read_bytes() if suffix == ".pdf" else word_pdf(path)
        try:
            preview.pdf = PdfDocument(raw)
        except PdfiumError:
            raise ValueError("無法讀取 PDF。請確認檔案完整且未加密。") from None
        if len(preview.pdf) < 1:
            preview.close()
            raise ValueError("此文件沒有可預覽的頁面。")
        return preview

    def _open_xlsx_streaming(
        self, path, size_bytes, *, on_progress=None, first_batch_rows=XLSX_FIRST_BATCH_ROWS, defer_stream=False
    ):
        """Stream sheet 0 once for BOTH preview Grid and ESUR prediction cases; return as soon as first batch is ready."""
        raw_bytes = path.read_bytes()
        book = load_workbook(BytesIO(raw_bytes), read_only=True, keep_links=False, data_only=False)
        self.sheets = [sheet.title for sheet in book.worksheets]
        if len(self.sheets) > 1:
            self._raw_xlsx_bytes = raw_bytes
        if not self.sheets:
            book.close()
            raise ValueError("工作簿沒有可預覽的工作表。")

        # Formula cells require a distinct data_only=True read by the assistant.
        self.assistant_compatible = True
        def values():
            for cells in book.worksheets[0]:
                if any(c.data_type == "f" or isinstance(c.value, bool) for c in cells):
                    self.assistant_compatible = False
                yield tuple(c.value for c in cells)
        row_iter = iter(values())
        first = tuple(next(row_iter, ()))
        second = tuple(next(row_iter, ()))
        header_row = _header_position(first, second)
        header = second if header_row == 2 else first
        row_before_header = tuple(map(cell_text, first)) if header_row == 2 else None
        self.assistant_headers = [(1, tuple(map(cell_text, first)))]
        if header_row == 2:
            self.assistant_headers.append((2, tuple(map(cell_text, second))))
        width = max(len(header), len(row_before_header or ()))
        if width > 2048:
            book.close()
            raise ValueError("工作表超過預覽容量上限（2,048 欄）。")

        esur_columns = _ESUR_HEADERS.issubset(header)
        named_headers = [value for value in header if isinstance(value, str) and value]
        esur_indices = None
        if len(self.sheets) == 1 and esur_columns and len(named_headers) == len(set(named_headers)):
            positions = {name: index for index, name in enumerate(header) if name in _ESUR_HEADERS}
            esur_indices = tuple(positions[name] for name in RAW_ORDER)

        lock = threading.RLock()
        cond = threading.Condition(lock)
        cancel_event = threading.Event()
        state = {"done": False, "cancelled": False, "error": None}
        records: list[tuple[int, tuple[str, ...]]] = []
        case_rows: list[tuple[str, ...]] = []
        base_headers = tuple(map(cell_text, header)) + ("",) * (width - len(header))
        cell_count = len(header) + len(row_before_header or ())
        grid = Grid(base_headers, header_row, records, esur_columns, row_before_header, _lock=lock, loading=True)

        self.grid = grid
        self._stream_lock = lock
        self._stream_cond = cond
        self._stream_state = state
        self._stream_cancel = cancel_event

        def consume(number, raw):
            nonlocal width, cell_count
            if not raw or all(value is None for value in raw):
                return False
            row_len = len(raw)
            next_width = max(width, row_len)
            next_cells = cell_count + row_len
            if next_width > 2048 or next_cells > MAX_GRID_CELLS:
                raise ValueError("工作表超過預覽容量上限（2,048 欄或 400 萬儲存格）。")
            preview_cells = tuple(map(cell_text, raw))
            case_row = (
                tuple(contract_text(raw[index]) if index < row_len else "" for index in esur_indices)
                if esur_indices is not None
                else None
            )
            width = next_width
            cell_count = next_cells
            with cond:
                if width > len(grid.headers):
                    grid.headers = grid.headers + ("",) * (width - len(grid.headers))
                records.append((number, preview_cells))
                if case_row is not None:
                    case_rows.append(case_row)
                cond.notify_all()
            return True

        next_number = 3
        exhausted = False
        try:
            if header_row == 1:
                consume(2, second)
            batch_limit = max(1, int(first_batch_rows)) if first_batch_rows else None
            while batch_limit is None or len(records) < batch_limit:
                raw = next(row_iter, None)
                if raw is None:
                    exhausted = True
                    break
                consume(next_number, raw)
                next_number += 1
        except Exception:
            book.close()
            raise

        if esur_indices is not None and len(case_rows) > 0:
            self.linked = True
            self.cases = StreamingCases(
                path.name,
                size_bytes,
                len(named_headers),
                case_rows,
                lock,
                cond,
                state,
            )

        if exhausted:
            book.close()
            with cond:
                state["done"] = True
                grid.loading = False
                self.loading = False
                cond.notify_all()
            return

        self.loading = True

        def stream_remainder():
            number = next_number
            last_emitted = len(records)
            err_msg = None
            try:
                for raw in row_iter:
                    if cancel_event.is_set():
                        with cond:
                            state["cancelled"] = True
                        return
                    consume(number, raw)
                    number += 1
                    current_count = len(records)
                    if on_progress is not None and current_count - last_emitted >= XLSX_PROGRESS_STEP:
                        last_emitted = current_count
                        if not cancel_event.is_set():
                            on_progress(self.id, current_count, False, None)
            except ValueError as exc:
                err_msg = str(exc)
            except Exception:
                err_msg = "無法讀取表格。請確認檔案格式正確且未加密。"
            finally:
                try:
                    book.close()
                except Exception:
                    pass
                with cond:
                    if cancel_event.is_set():
                        state["cancelled"] = True
                    if err_msg is not None and not state["cancelled"]:
                        state["error"] = err_msg
                    state["done"] = True
                    grid.loading = False
                    self.loading = False
                    final_count = len(records)
                    cancelled = state["cancelled"]
                    cond.notify_all()
                if on_progress is not None and not cancelled:
                    on_progress(self.id, final_count, True, err_msg)

        thread = threading.Thread(target=stream_remainder, name=f"xlsx-stream-{self.id[:8]}", daemon=True)
        self._stream_thread = thread
        self._stream_started = False
        if not defer_stream:
            self.start_stream()

    def start_stream(self):
        if self._stream_thread is not None and not getattr(self, "_stream_started", True):
            self._stream_started = True
            self._stream_thread.start()

    def cancel_stream(self):
        if self._stream_cancel is not None:
            self._stream_cancel.set()
        if self._stream_thread is not None and not getattr(self, "_stream_started", True):
            # Never started; make sure the thread runs its finally block to close the openpyxl book cleanly.
            self._stream_started = True
            self._stream_thread.start()
        if self._stream_cond is not None and self._stream_state is not None:
            with self._stream_cond:
                self._stream_state["cancelled"] = True
                self._stream_cond.notify_all()

    def info(self):
        if self.grid is not None and self._stream_lock is not None:
            with self._stream_lock:
                headers = self.grid.headers
                esur_cols = self.grid.esur_columns
                loaded = len(self.grid.records)
                loading = self.grid.loading
        else:
            headers = self.grid.headers if self.grid is not None else ()
            esur_cols = self.grid.esur_columns if self.grid is not None else False
            loaded = len(self.grid.records) if self.grid is not None else 0
            loading = self.loading
        legacy = self.grid is not None and _LEGACY_HEADERS.issubset(headers) and not esur_cols
        return {
            "id": self.id, "name": self.name, "kind": self.kind, "sheets": self.sheets,
            "pages": len(self.pdf) if self.pdf is not None else 0,
            "linked": self.linked,
            "loading": loading,
            "loadedRows": loaded,
            **({"notice": "舊版資料可唯讀預覽。訓練請在「訓練方案」選擇清洗版。"} if legacy else {}),
        }

    def grid_window(self, sheet, anchor):
        if self.kind != "grid" or not 0 <= sheet < len(self.sheets):
            raise ValueError("找不到指定的工作表。")
        if self.sheet != sheet:
            self.cancel_stream()
            if self._stream_thread is not None and self._stream_thread.is_alive():
                self._stream_thread.join(timeout=2.0)
            if self._raw_xlsx_bytes is not None:
                book = load_workbook(BytesIO(self._raw_xlsx_bytes), read_only=True, keep_links=False, data_only=False)
                try:
                    self.grid = Grid.from_rows(book.worksheets[sheet].values)
                finally:
                    book.close()
            elif self.book is not None:
                self.grid = Grid.from_rows(self.book.worksheets[sheet].values)
            self._stream_lock = None
            self.loading = False
            self.sheet = sheet
        return self.grid.window(anchor, self.linked and sheet == 0)

    def image(self, page):
        if self.pdf is None or not 1 <= page <= len(self.pdf):
            raise ValueError("找不到指定的文件頁面。")
        pdf_page = self.pdf[page - 1]
        try:
            longest = max(pdf_page.get_size())
            bitmap = pdf_page.render(scale=min(2.5, 1650 / max(longest, 1)))
            try:
                stream = BytesIO()
                bitmap.to_pil().save(stream, format="PNG")
                return "data:image/png;base64," + b64encode(stream.getvalue()).decode("ascii")
            finally:
                bitmap.close()
        finally:
            pdf_page.close()

    def close(self):
        self.cancel_stream()
        if self.book is not None:
            self.book.close()
            self.book = None
        if self.pdf is not None:
            self.pdf.close()
            self.pdf = None
        self._raw_xlsx_bytes = None
