"""Generic cross-dataset tabular inspection, quality diagnostics, role mapping, and PDF export tools.

Designed to be shared by both Electron UI controls and Deep Agents SDK tools.
Zero ESUR-specific assumptions on unfamiliar CSV/XLSX files; all raw paths and cell values stay local.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import html as html_lib
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any, Callable
from uuid import uuid4

from openpyxl import load_workbook

from esur_desktop import contract
from surgery_risk.real_data_spec import parse_numeric


DEFAULT_MISSING_MARKERS: tuple[str, ...] = ("NA", "N/A", "NaN", "null", "NULL", "None")
MAX_TABLE_BYTES = 64 * 1024 * 1024
MAX_TABLE_ROWS = 500_000
MAX_TABLE_COLS = 2048
_ESUR_RAW_SET = frozenset(contract.RAW_ORDER)

_LABEL_NAME_HINTS = frozenset((
    "label", "target", "outcome", "y", "class", "opwithin72hr", "event", "is_positive", "positive", "diagnosis_label",
))
_GROUP_NAME_HINTS = frozenset((
    "patient_id", "hisnummark", "__patient_group", "group_id", "entity_id", "subject_id", "user_id", "member_id", "customer_id",
))
_ID_NAME_HINTS = frozenset((
    "id", "record_id", "record_key", "row_id", "encounter_id", "hcaseno", "case_id", "order_id", "tx_id", "no", "uuid",
))


class ToolOperationError(ValueError):
    """Structured tool error with a fixed machine-readable error_code."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _cell_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def _is_real_zero(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    parsed = parse_numeric(stripped)
    return parsed.status == "number" and parsed.value is not None and float(parsed.value) == 0.0


def _is_numeric_value(text: str) -> tuple[bool, float | None]:
    stripped = text.strip()
    if not stripped:
        return False, None
    parsed = parse_numeric(stripped)
    if parsed.status == "number" and parsed.value is not None and math.isfinite(float(parsed.value)):
        return True, float(parsed.value)
    return False, None


def _classify_cell(text: str, missing_markers_cf: frozenset[str]) -> tuple[str, float | None]:
    """Return (kind, numeric_value) where kind in ('blank', 'marker_missing', 'zero', 'number', 'text')."""
    stripped = text.strip()
    if stripped == "":
        return "blank", None
    # Real zero is ALWAYS numeric zero, NEVER treated as missing unless someone literally passes it?
    # Guard: real numeric zero is never a missing marker.
    if _is_real_zero(stripped):
        return "zero", 0.0
    if stripped.casefold() in missing_markers_cf:
        return "marker_missing", None
    is_num, num_val = _is_numeric_value(stripped)
    if is_num:
        return "number", num_val
    return "text", None


@dataclass
class LoadedDataset:
    """Local in-memory representation of any tabular CSV/XLSX dataset."""

    ref: str
    path: Path
    display_name: str
    file_format: str  # "csv" | "xlsx"
    encoding: str
    sha256: str
    headers: tuple[str, ...]
    rows: list[tuple[str, ...]]
    source_row_numbers: list[int]
    missing_markers: tuple[str, ...] = DEFAULT_MISSING_MARKERS
    loaded_at: str = field(default_factory=_iso_now)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.headers)

    @property
    def has_esur_schema(self) -> bool:
        return _ESUR_RAW_SET.issubset(self.headers)

    def column_index(self, name: str) -> int:
        try:
            return self.headers.index(name)
        except ValueError:
            raise ToolOperationError("COLUMN_NOT_FOUND", f"資料集 {self.ref} 找不到欄位：{name}") from None


@dataclass
class SavedQualityCheck:
    ref: str
    dataset_ref: str
    dataset_sha256: str
    created_at: str
    summary: dict[str, Any]
    local_details: dict[str, Any]


@dataclass
class SavedRoleMapping:
    ref: str
    dataset_ref: str
    dataset_sha256: str
    created_at: str
    suggestion: dict[str, Any]


@dataclass
class SavedArtifact:
    ref: str
    kind: str  # "pdf"
    title: str
    dataset_ref: str
    check_ref: str
    markdown_path: Path
    html_path: Path
    pdf_path: Path
    filename: str
    pages: int
    size_bytes: int
    sha256: str
    created_at: str


def load_generic_table(
    path: Path,
    *,
    ref: str,
    missing_markers: tuple[str, ...] = DEFAULT_MISSING_MARKERS,
    parsed=None, digest=None, cancelled=None,
) -> LoadedDataset:
    """Read any CSV or XLSX file generically with zero ESUR-specific header assumptions."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise ToolOperationError("DATASET_READ_ERROR", "找不到指定的本機資料檔。")
    size = resolved.stat().st_size
    if size > MAX_TABLE_BYTES:
        raise ToolOperationError("DATASET_TOO_LARGE", "檔案超過 64 MB 處理上限。")
    suffix = resolved.suffix.lower()
    if suffix not in (".csv", ".xlsx"):
        raise ToolOperationError("UNSUPPORTED_FILE_TYPE", f"僅支援 .csv 或 .xlsx 表格檔（收到 {suffix}）。")

    digest = digest or _file_sha256(resolved)
    encoding_used = "xlsx"
    raw_rows: list[tuple[int, tuple[str, ...]]] = []

    if parsed is not None:
        encoding_used, raw_rows = parsed
        if raw_rows and raw_rows[-1][0] > MAX_TABLE_ROWS + 1:
            raise ToolOperationError("DATASET_TOO_LARGE", "超過表格列數上限。")
    elif suffix == ".csv":
        with resolved.open("rb") as fb:
            bom = fb.read(2)
        encodings = ("utf-16",) if bom in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp950", "latin1")
        parsed_ok = False
        for enc in encodings:
            try:
                with resolved.open("r", encoding=enc, newline="") as stream:
                    reader = csv.reader(stream)
                    raw_rows = []
                    for row_no, rec in enumerate(reader, start=1):
                        if row_no % 128 == 0 and cancelled and cancelled():
                            raise ToolOperationError("CANCELLED", "已取消匯入。")
                        if row_no > MAX_TABLE_ROWS + 1:
                            raise ToolOperationError("DATASET_TOO_LARGE", f"CSV 超過 {MAX_TABLE_ROWS:,} 列上限。")
                        raw_rows.append((row_no, tuple(rec)))
                encoding_used = enc
                parsed_ok = True
                break
            except UnicodeError:
                continue
            except csv.Error as exc:
                raise ToolOperationError("DATASET_READ_ERROR", f"CSV 格式解析失敗：{exc}") from None
        if not parsed_ok:
            raise ToolOperationError("DATASET_READ_ERROR", "CSV 編碼無法辨識，請使用 UTF-8 或 Big5。")
    else:
        try:
            wb = load_workbook(resolved, read_only=True, data_only=True, keep_links=False)
            try:
                ws = wb.worksheets[0]
                for row_no, rec in enumerate(ws.iter_rows(values_only=True), start=1):
                    if row_no % 128 == 0 and cancelled and cancelled():
                        raise ToolOperationError("CANCELLED", "已取消匯入。")
                    if row_no > MAX_TABLE_ROWS + 1:
                        raise ToolOperationError("DATASET_TOO_LARGE", f"Excel 超過 {MAX_TABLE_ROWS:,} 列上限。")
                    if rec and any(v is not None and str(v).strip() != "" for v in rec):
                        raw_rows.append((row_no, tuple(_cell_str(v) for v in rec)))
            finally:
                wb.close()
        except ToolOperationError:
            raise
        except Exception:
            raise ToolOperationError("DATASET_READ_ERROR", "無法以唯讀方式讀取此 Excel 檔案。") from None

    # Drop leading completely blank lines before header
    non_empty_rows = [(no, r) for no, r in raw_rows if any(c.strip() != "" for c in r)]
    if not non_empty_rows:
        raise ToolOperationError("DATASET_EMPTY", "檔案內沒有任何可讀取的標頭或資料列。")

    # Generic header detection: row 1 by default (only shift to row 2 if row 2 matches full ESUR header)
    header_idx = 0
    if len(non_empty_rows) >= 2 and _ESUR_RAW_SET.issubset(non_empty_rows[1][1]) and not _ESUR_RAW_SET.issubset(non_empty_rows[0][1]):
        header_idx = 1

    raw_header = non_empty_rows[header_idx][1]
    width = max(len(raw_header), *(len(r) for _, r in non_empty_rows[header_idx + 1 :])) if len(non_empty_rows) > header_idx + 1 else len(raw_header)
    if width == 0 or width > MAX_TABLE_COLS:
        raise ToolOperationError("DATASET_READ_ERROR", f"欄位數無效（須介於 1 至 {MAX_TABLE_COLS} 欄）。")

    # Normalize header names cleanly (handle unnamed or duplicate headers deterministically without crashing)
    seen_names: dict[str, int] = {}
    headers: list[str] = []
    for idx in range(width):
        base = raw_header[idx].strip() if idx < len(raw_header) else ""
        if not base:
            base = f"unnamed_col_{idx + 1}"
        # Strip control characters from header names
        base = re.sub(r"[\r\n\t]+", " ", base)[:80]
        key = base.casefold()
        count = seen_names.get(key, 0) + 1
        seen_names[key] = count
        headers.append(base if count == 1 else f"{base}_{count}")

    data_rows: list[tuple[str, ...]] = []
    row_numbers: list[int] = []
    for row_no, rec in non_empty_rows[header_idx + 1 :]:
        if len(rec) < width:
            rec = rec + ("",) * (width - len(rec))
        elif len(rec) > width:
            rec = rec[:width]
        data_rows.append(rec)
        row_numbers.append(row_no)

    clean_markers = tuple(dict.fromkeys(m.strip() for m in missing_markers if isinstance(m, str) and m.strip() and not _is_real_zero(m)))

    return LoadedDataset(
        ref=ref,
        path=resolved,
        display_name=resolved.name,
        file_format=suffix.lstrip("."),
        encoding=encoding_used,
        sha256=digest,
        headers=tuple(headers),
        rows=data_rows,
        source_row_numbers=row_numbers,
        missing_markers=clean_markers,
    )


def _find_cjk_font():
    from matplotlib import font_manager

    candidates = (
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msjh.ttc",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "kaiu.ttf",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    )
    for path in candidates:
        if path.is_file():
            return font_manager.FontProperties(fname=str(path))
    return font_manager.FontProperties(family="sans-serif")


def _parse_report_html(html_content: str) -> list[tuple[str, Any]]:
    from html.parser import HTMLParser

    blocks: list[tuple[str, Any]] = []

    class _Parser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self._block_tag: str | None = None
            self._buf: list[str] = []
            self._in_style = False
            self._in_title = False
            self._table: list[tuple[bool, list[str]]] | None = None
            self._row: list[str] | None = None
            self._row_header = False
            self._cell_buf: list[str] | None = None

        def handle_starttag(self, tag, attrs):
            tag = tag.lower()
            if tag == "style":
                self._in_style = True
            elif tag == "title":
                self._in_title = True
            elif tag == "hr":
                blocks.append(("hr", ""))
            elif tag == "table":
                self._table = []
            elif tag == "tr" and self._table is not None:
                self._row = []
                self._row_header = False
            elif tag in ("th", "td") and self._row is not None:
                if tag == "th":
                    self._row_header = True
                self._cell_buf = []
            elif tag in ("h1", "h2", "h3", "p", "li") and self._table is None:
                self._block_tag = tag
                self._buf = []

        def handle_endtag(self, tag):
            tag = tag.lower()
            if tag == "style":
                self._in_style = False
            elif tag == "title":
                self._in_title = False
            elif tag in ("th", "td") and self._cell_buf is not None and self._row is not None:
                self._row.append("".join(self._cell_buf).strip())
                self._cell_buf = None
            elif tag == "tr" and self._row is not None and self._table is not None:
                if self._row:
                    self._table.append((self._row_header, self._row))
                self._row = None
            elif tag == "table" and self._table is not None:
                if self._table:
                    blocks.append(("table", self._table))
                self._table = None
            elif tag == self._block_tag:
                text = "".join(self._buf).strip()
                if text:
                    blocks.append((tag, text))
                self._block_tag = None
                self._buf = []

        def handle_data(self, data):
            if self._in_style or self._in_title:
                return
            if self._cell_buf is not None:
                self._cell_buf.append(data)
            elif self._block_tag is not None:
                self._buf.append(data)

    parser = _Parser()
    parser.feed(html_content)
    parser.close()
    if not blocks:
        plain = re.sub(r"<[^>]+>", " ", html_content)
        plain = html_lib.unescape(re.sub(r"\s+", " ", plain)).strip()
        if plain:
            blocks.append(("p", plain))
    return blocks


def _wrap_cjk_text(text: str, max_units: float) -> list[str]:
    if not text:
        return [""]
    lines: list[str] = []
    current: list[str] = []
    width = 0.0
    for ch in text:
        if ch == "\n":
            lines.append("".join(current))
            current = []
            width = 0.0
            continue
        ch_w = 1.9 if ord(ch) > 127 else 1.0
        if current and width + ch_w > max_units:
            lines.append("".join(current))
            current = [ch]
            width = ch_w
        else:
            current.append(ch)
            width += ch_w
    if current or not lines:
        lines.append("".join(current))
    return lines


def render_html_to_pdf_pure(html_content: str, output_path: Path) -> int:
    """Render styled Traditional Chinese HTML to an A4 PDF via Matplotlib PdfPages."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import lines as mpl_lines, patches as mpl_patches, pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import pypdfium2 as pdfium

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.stem}-{uuid4().hex[:8]}.tmp.pdf")
    try:
        blocks = _parse_report_html(html_content)
        font_prop = _find_cjk_font()
        bold_prop = font_prop.copy()
        bold_prop.set_weight("bold")

        # A4 portrait in inches (8.27 x 11.69), coordinates normalized [0..1]
        page_w, page_h = 8.27, 11.69
        margin_x = 0.075
        content_w = 1.0 - 2 * margin_x
        top_y = 0.945
        bottom_y = 0.055

        pages_figs: list[Any] = []
        fig = None
        y = top_y

        def new_page():
            nonlocal fig, y
            fig = plt.figure(figsize=(page_w, page_h))
            fig.patch.set_facecolor("white")
            pages_figs.append(fig)
            y = top_y

        def ensure_space(needed: float):
            if fig is None or y - needed < bottom_y:
                new_page()

        new_page()
        for kind, payload in blocks:
            if kind == "hr":
                ensure_space(0.022)
                y -= 0.008
                fig.add_artist(mpl_lines.Line2D([margin_x, 1.0 - margin_x], [y, y],
                                                color="#d0dad7", linewidth=0.8, transform=fig.transFigure))
                y -= 0.014
            elif kind == "h1":
                lines = _wrap_cjk_text(payload, 52)
                ensure_space(0.026 * len(lines) + 0.024)
                for line in lines:
                    fig.text(margin_x, y, line, fontproperties=bold_prop, fontsize=14.5, color="#163e37", va="top")
                    y -= 0.025
                y -= 0.003
                fig.add_artist(mpl_lines.Line2D([margin_x, 1.0 - margin_x], [y, y],
                                                color="#25675c", linewidth=1.6, transform=fig.transFigure))
                y -= 0.018
            elif kind == "h2":
                lines = _wrap_cjk_text(payload, 64)
                ensure_space(0.022 * len(lines) + 0.022)
                y -= 0.010
                for line in lines:
                    fig.text(margin_x, y, line, fontproperties=bold_prop, fontsize=11.5, color="#204d45", va="top")
                    y -= 0.021
                y -= 0.006
            elif kind == "h3":
                lines = _wrap_cjk_text(payload, 72)
                ensure_space(0.019 * len(lines) + 0.016)
                y -= 0.006
                for line in lines:
                    fig.text(margin_x, y, line, fontproperties=bold_prop, fontsize=10.2, color="#204d45", va="top")
                    y -= 0.018
                y -= 0.004
            elif kind in ("p", "li"):
                prefix = "• " if kind == "li" else ""
                indent = 0.016 if kind == "li" else 0.0
                lines = _wrap_cjk_text(prefix + payload, 78 if kind == "p" else 74)
                for idx, line in enumerate(lines):
                    ensure_space(0.0175)
                    x = margin_x + (indent if idx == 0 else (indent + 0.012 if kind == "li" else 0.0))
                    fig.text(x, y, line, fontproperties=font_prop, fontsize=9.4, color="#192129", va="top")
                    y -= 0.0165
                y -= 0.004 if kind == "li" else 0.008
            elif kind == "table":
                col_count = max((len(row) for _, row in payload), default=1)
                col_weights = [6.0] * col_count
                for _, row in payload:
                    for c_idx, cell in enumerate(row):
                        units = sum(1.8 if ord(ch) > 127 else 1.0 for ch in cell)
                        col_weights[c_idx] = max(col_weights[c_idx], min(units + 2.0, 34.0))
                total_weight = sum(col_weights) or 1.0
                col_widths = [content_w * (w / total_weight) for w in col_weights]
                col_font = 7.6 if col_count >= 7 else 8.3
                units_per_full_row = 128.0 if col_count >= 7 else 112.0
                for is_header, cells in payload:
                    padded = cells + [""] * (col_count - len(cells))
                    wrapped_cells = [
                        _wrap_cjk_text(cell, max(10.0, (col_widths[c_idx] / content_w) * units_per_full_row))
                        for c_idx, cell in enumerate(padded)
                    ]
                    max_lines = max(len(w) for w in wrapped_cells)
                    row_h = max(0.020, max_lines * 0.0135 + 0.008)
                    ensure_space(row_h + 0.004)
                    bg = "#e8f1ef" if is_header else "#ffffff"
                    cx = margin_x
                    for c_idx, cell_lines in enumerate(wrapped_cells):
                        cw = col_widths[c_idx]
                        rect = mpl_patches.Rectangle(
                            (cx, y - row_h), cw, row_h,
                            facecolor=bg, edgecolor="#b8c6c2", linewidth=0.5, transform=fig.transFigure,
                        )
                        fig.add_artist(rect)
                        cell_y = y - 0.004
                        for cl in cell_lines:
                            fig.text(
                                cx + 0.004, cell_y, cl,
                                fontproperties=bold_prop if is_header else font_prop,
                                fontsize=col_font, color="#163e37" if is_header else "#192129", va="top",
                            )
                            cell_y -= 0.0135
                        cx += cw
                    y -= row_h
                y -= 0.012

        with plt.rc_context({"pdf.fonttype": 42}), PdfPages(str(tmp_path)) as pdf:
            for page_fig in pages_figs:
                pdf.savefig(page_fig)
                plt.close(page_fig)
        pages_figs.clear()

        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise ToolOperationError("PDF_EXPORT_FAILED", "PDF 產生失敗（檔案為空）。")
        pdf_doc = pdfium.PdfDocument(str(tmp_path))
        try:
            pages = len(pdf_doc)
        finally:
            pdf_doc.close()
        if pages < 1:
            raise ToolOperationError("PDF_EXPORT_FAILED", "PDF 產生失敗（頁數為 0）。")
        os.replace(tmp_path, output_path)
        return pages
    except ToolOperationError:
        raise
    except Exception as exc:
        raise ToolOperationError("PDF_EXPORT_FAILED", f"PDF 轉檔失敗：{type(exc).__name__}") from None
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def render_html_to_pdf_qt(html_content: str, output_path: Path) -> int:
    """Backward-compatible entry point delegating to the pure-Python PDF renderer."""
    return render_html_to_pdf_pure(html_content, output_path)


def build_quality_report_markdown(
    dataset: LoadedDataset,
    check: SavedQualityCheck,
    mapping: SavedRoleMapping | None = None,
    *,
    title: str = "",
) -> str:
    """Compose a Traditional Chinese Markdown quality report strictly from structured local diagnostics."""
    s = check.summary
    report_title = title.strip() or f"資料品質健檢報告（{dataset.ref}）"
    lines: list[str] = [
        f"# {report_title}",
        "",
        "## 一、資料集與檢查摘要",
        "",
        f"- **資料集代號**：`{dataset.ref}`（格式：`{dataset.file_format.upper()}`，編碼：`{dataset.encoding}`）",
        f"- **健檢代號**：`{check.ref}`",
        f"- **建立時間（UTC）**：{check.created_at}",
        f"- **資料規模**：共 **{s['rows']:,} 筆**、**{s['column_count']} 欄**",
        f"- **缺值總覽**：缺值儲存格 **{s['total_missing_cells']:,} 格**（空白 {s['total_blank_cells']:,} 格、缺失標記 {s['total_marker_missing_cells']:,} 格），含缺值列數 **{s['rows_with_missing']:,} 筆**",
        f"- **真實零值總計**：**{s['total_real_zero_cells']:,} 格**（與空白及缺失標記嚴格分開計算）",
        f"- **重複列統計**：完全重複列 **{s['exact_duplicate_rows']:,} 筆**（分屬 {s['exact_duplicate_groups']:,} 組）",
    ]
    if s.get("key_columns_checked"):
        lines.append(
            f"- **鍵值重複統計**（欄位 `{', '.join(s['key_columns_checked'])}`）：重複 **{s['key_duplicate_rows']:,} 筆**（{s['key_duplicate_groups']:,} 組）"
        )
    if s["constant_columns"]:
        lines.append(f"- **常數欄**：`{', '.join(s['constant_columns'])}`")
    if s["empty_columns"]:
        lines.append(f"- **全空欄**：`{', '.join(s['empty_columns'])}`")
    if s["suspected_parse_failure_columns"]:
        lines.append(f"- **疑似解析失敗欄位**：`{', '.join(s['suspected_parse_failure_columns'])}`")
    if s["missing_markers_used"]:
        lines.append(f"- **採用缺失標記**：`{', '.join(s['missing_markers_used'])}`")

    lines.extend([
        "",
        "## 二、各欄位品質統計表",
        "",
        "| 欄位名稱 | 推斷型態 | 總缺值 | 空白 | 缺失標記 | 真實零值 | 疑似解析失敗 | 唯一值 | 常數欄 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for col in s["columns"]:
        const_flag = "是" if col["is_constant"] else ("全空" if col["is_all_missing"] else "否")
        lines.append(
            f"| `{col['name']}` | {col['inferred_type']} | {col['total_missing_count']} | "
            f"{col['blank_count']} | {col['marker_missing_count']} | {col['real_zero_count']} | "
            f"{col['parse_failure_count']} | {col['unique_count']} | {const_flag} |"
        )

    # Anomaly row numbers (never raw cell text!)
    parse_rows = check.local_details.get("parse_failure_rows", {})
    dup_groups = check.local_details.get("exact_duplicate_row_groups", [])
    key_dup_groups = check.local_details.get("key_duplicate_row_groups", [])
    if parse_rows or dup_groups or key_dup_groups:
        lines.extend(["", "## 三、異常列位置摘要（僅列來源列號，不含原始儲存格內容）", ""])
        for col_name, row_nums in parse_rows.items():
            preview = ", ".join(str(r) for r in row_nums[:20])
            lines.append(f"- **疑似解析失敗** `{col_name}`：共 {len(row_nums)} 筆，來源列號：`{preview}`")
        if dup_groups:
            group_text = "；".join("[" + ", ".join(str(r) for r in grp[:10]) + "]" for grp in dup_groups[:10])
            lines.append(f"- **完全重複列群組**：{group_text}")
        if key_dup_groups:
            group_text = "；".join("[" + ", ".join(str(r) for r in grp[:10]) + "]" for grp in key_dup_groups[:10])
            lines.append(f"- **鍵值重複群組**：{group_text}")

    if mapping is not None:
        m = mapping.suggestion
        lines.extend([
            "",
            "## 四、欄位角色建議與待確認項目",
            "",
            f"- **建議標籤欄（label）**：`{m['label'] or '未確認'}`（信心：{m['label_confidence']}）",
            f"- **建議分組欄（group）**：`{m['group'] or '未確認'}`（信心：{m['group_confidence']}）",
            f"- **建議識別欄（id）**：`{m['id'] or '未確認'}`（信心：{m['id_confidence']}）",
            f"- **候選特徵欄數**：{len(m['features'])} 欄",
            f"- **訓練就緒狀態**：{'可進一步檢查訓練設定' if m['training_ready'] else '待使用者確認（目前僅完成唯讀資料健檢）'}",
        ])
        if m.get("uncertainties"):
            lines.append("- **尚待確認／不確定項目**：" + "、".join(m["uncertainties"]))

    lines.extend([
        "",
        "---",
        "*本報告由本機資料健檢工具自動產生，僅包含彙總統計與來源列號，不含原始逐筆內容與本機絕對路徑。*",
    ])
    return "\n".join(lines) + "\n"


def markdown_to_report_html(md_text: str, *, title: str = "資料品質健檢報告") -> str:
    """Convert our structured report Markdown (headings, bullets, GFM tables, inline code/bold) to clean escaped HTML."""
    lines = md_text.splitlines()
    body_parts: list[str] = []
    i = 0
    n = len(lines)

    def _inline(text: str) -> str:
        esc = html_lib.escape(text)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
        return esc

    while i < n:
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("# "):
            body_parts.append(f"<h1>{_inline(line[2:])}</h1>")
            i += 1
        elif line.startswith("## "):
            body_parts.append(f"<h2>{_inline(line[3:])}</h2>")
            i += 1
        elif line.startswith("### "):
            body_parts.append(f"<h3>{_inline(line[4:])}</h3>")
            i += 1
        elif line.strip() == "---":
            body_parts.append("<hr/>")
            i += 1
        elif line.startswith("- "):
            items = []
            while i < n and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            body_parts.append("<ul>" + "".join(items) + "</ul>")
        elif line.startswith("|") and i + 1 < n and lines[i + 1].lstrip().startswith("|") and "---" in lines[i + 1]:
            header_cells = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2  # skip header & separator
            rows_html = []
            while i < n and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tds = "".join(f"<td>{_inline(c)}</td>" for c in cells)
                rows_html.append(f"<tr>{tds}</tr>")
                i += 1
            ths = "".join(f"<th>{_inline(c)}</th>" for c in header_cells)
            body_parts.append(f"<table cellpadding='6' cellspacing='0' width='100%'><thead><tr>{ths}</tr></thead><tbody>{''.join(rows_html)}</tbody></table><p style='margin:4pt 0;'></p>")
        else:
            body_parts.append(f"<p>{_inline(line)}</p>")
            i += 1

    css = (
        "body { font-family: 'Microsoft JhengHei', 'Segoe UI', sans-serif; font-size: 10pt; line-height: 1.55; color: #192129; margin: 0; }"
        "h1 { font-size: 15pt; color: #163e37; border-bottom: 2px solid #25675c; padding-bottom: 4pt; margin: 0 0 10pt 0; }"
        "h2 { font-size: 12pt; color: #204d45; margin: 14pt 0 6pt 0; }"
        "p, ul { margin: 4pt 0 8pt 0; }"
        "li { margin: 2pt 0; }"
        "code { font-family: Consolas, 'Microsoft JhengHei', monospace; background: #f0f4f3; padding: 1pt 3pt; border-radius: 2pt; font-size: 9pt; }"
        "table { width: 100%; border-collapse: collapse; margin: 8pt 0 12pt 0; font-size: 8.8pt; }"
        "th, td { border: 1px solid #b8c6c2; padding: 4pt 5pt; text-align: left; vertical-align: top; }"
        "th { background: #e8f1ef; font-weight: bold; color: #163e37; }"
        "hr { border: 0; border-top: 1px solid #d0dad7; margin: 12pt 0 6pt 0; }"
    )
    return (
        f"<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'>"
        f"<title>{html_lib.escape(title)}</title><style>{css}</style></head>"
        f"<body>{''.join(body_parts)}</body></html>"
    )


class WorkspaceArtifactStore:
    """Local state store binding datasets, checks, mappings, and exported PDF artifacts by opaque handles."""

    def __init__(
        self,
        artifacts_dir: Path,
        *,
        pdf_renderer: Callable[[str, Path], int] | None = None,
    ):
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_renderer = pdf_renderer or render_html_to_pdf_pure

        self.staged_files: dict[str, Path] = {}  # att_N -> local Path (never sent to cloud)
        self.datasets: dict[str, LoadedDataset] = {}  # ds_N -> LoadedDataset
        self.checks: dict[str, SavedQualityCheck] = {}  # chk_N -> SavedQualityCheck
        self.mappings: dict[str, SavedRoleMapping] = {}  # map_N -> SavedRoleMapping
        self.artifacts: dict[str, SavedArtifact] = {}  # art_N -> SavedArtifact
        self._value_refs: dict[tuple[str, int, str], str] = {}
        self._category_values: dict[str, tuple[str, int, str]] = {}

        self.active_dataset_ref: str | None = None
        self.active_check_ref: str | None = None
        self.latest_check_by_dataset: dict[str, str] = {}
        self.latest_mapping_by_dataset: dict[str, str] = {}

        self._seq_att = 0
        self._seq_ds = 0
        self._seq_chk = 0
        self._seq_map = 0
        self._seq_art = 0

    def stage_local_file(self, path: Path) -> str:
        """Register a local path and return an opaque file handle (`att_N`) safe to reference in prompts."""
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise ToolOperationError("DATASET_READ_ERROR", "找不到指定的本機檔案。")
        for ref, existing in self.staged_files.items():
            if existing == resolved:
                return ref
        self._seq_att += 1
        ref = f"att_{self._seq_att}"
        self.staged_files[ref] = resolved
        return ref

    def _category_ref(self, dataset: LoadedDataset, column: int, value: str) -> str:
        key = (dataset.ref, column, value)
        ref = self._value_refs.get(key)
        if ref is None:
            ref = f"value_{len(self._category_values) + 1}"
            self._value_refs[key] = ref
            self._category_values[ref] = key
        return ref

    def mentions_identifier(self, text: str) -> bool:
        """Catch pasted IDs from known identifier columns without exposing their values."""
        words = {
            part.strip(".").casefold()
            for part in re.findall(r"[A-Za-z0-9_@.+/=-]+", text)
            if len(part.strip(".")) >= 4
        }
        if not words:
            return False
        for dataset in self.datasets.values():
            columns = [
                index for index, name in enumerate(dataset.headers)
                if name.strip().casefold() in (_ID_NAME_HINTS | _GROUP_NAME_HINTS)
            ]
            if not columns:
                continue
            if any(row[index].strip().casefold() in words for row in dataset.rows for index in columns):
                return True
        return False

    def forbidden_local_strings(self) -> tuple[str, ...]:
        """Collect all local paths & basenames that MUST never leak to cloud prompts."""
        tokens: list[str] = [str(self.artifacts_dir)]
        for p in self.staged_files.values():
            tokens.extend((str(p), str(p.parent), p.name))
        for ds in self.datasets.values():
            tokens.extend((str(ds.path), str(ds.path.parent), ds.display_name))
        for art in self.artifacts.values():
            tokens.extend((str(art.pdf_path), str(art.markdown_path)))
        return tuple(dict.fromkeys(t for t in tokens if len(t) >= 4))

    def workspace_context_summary(self) -> dict[str, Any]:
        """Cloud-safe structured inventory of local handles (ZERO local paths or filenames)."""
        return {
            "active_dataset_ref": self.active_dataset_ref,
            "active_check_ref": self.active_check_ref,
            "staged_file_refs": sorted(self.staged_files.keys()),
            "datasets": [
                {
                    "dataset_ref": ds.ref,
                    "format": ds.file_format,
                    "rows": ds.row_count,
                    "column_count": ds.column_count,
                    "is_active": ds.ref == self.active_dataset_ref,
                    "latest_check_ref": self.latest_check_by_dataset.get(ds.ref),
                }
                for ds in self.datasets.values()
            ],
            "checks": [
                {
                    "check_ref": chk.ref,
                    "dataset_ref": chk.dataset_ref,
                    "is_latest_for_active": (
                        self.active_dataset_ref is not None
                        and chk.ref == self.latest_check_by_dataset.get(self.active_dataset_ref)
                    ),
                }
                for chk in self.checks.values()
            ],
            "artifacts": [
                {
                    "artifact_ref": art.ref,
                    "kind": art.kind,
                    "check_ref": art.check_ref,
                    "dataset_ref": art.dataset_ref,
                    "pages": art.pages,
                }
                for art in self.artifacts.values()
            ],
        }

    def _resolve_dataset(self, dataset_ref: str = "") -> LoadedDataset:
        ref = (dataset_ref or "").strip()
        if not ref:
            if not self.active_dataset_ref or self.active_dataset_ref not in self.datasets:
                raise ToolOperationError("DATASET_NOT_LOADED", "目前尚未匯入任何資料集，請先匯入或附加 CSV／Excel。")
            return self.datasets[self.active_dataset_ref]
        if ref in self.datasets:
            return self.datasets[ref]
        if ref in self.staged_files:
            # Auto-import staged handle if referenced directly
            return self.import_dataset_by_path(self.staged_files[ref])
        raise ToolOperationError("DATASET_REF_NOT_FOUND", f"找不到資料集代號：{ref}")

    def import_dataset_by_path(
        self,
        path: Path,
        *,
        missing_markers: tuple[str, ...] = DEFAULT_MISSING_MARKERS,
    ) -> LoadedDataset:
        resolved = Path(path).resolve()
        return self.activate_dataset(self.prepare_import(resolved, missing_markers=missing_markers))

    def prepare_import(self, resolved, *, missing_markers=DEFAULT_MISSING_MARKERS, parsed=None, cancelled=None):
        # Defer all workspace mutations until the caller has checked the import revision.
        current_digest = _file_sha256(resolved) if resolved.is_file() else ""
        for existing in tuple(self.datasets.values()):
            if existing.path == resolved and existing.sha256 == current_digest and existing.missing_markers == missing_markers:
                return existing
        return load_generic_table(resolved, ref="", missing_markers=missing_markers,
                                  parsed=parsed, digest=current_digest, cancelled=cancelled)

    def activate_dataset(self, ds):
        if ds.ref:
            self.active_dataset_ref = ds.ref
            self.active_check_ref = self.latest_check_by_dataset.get(ds.ref)
            return ds
        self._seq_ds += 1
        ref = f"ds_{self._seq_ds}"
        ds.ref = ref
        self.datasets[ref] = ds
        self.active_dataset_ref = ref
        # Switching to a new dataset clears active_check_ref so "這份" never points to a previous dataset!
        self.active_check_ref = None
        return ds

    # ---- Tool 1: Import or reference dataset ----
    def tool_import_or_reference_dataset(
        self,
        *,
        file_ref: str = "",
        use_active: bool = True,
        missing_markers: list[str] | None = None,
    ) -> dict[str, Any]:
        markers = tuple(missing_markers) if missing_markers is not None else DEFAULT_MISSING_MARKERS
        ref = (file_ref or "").strip()
        if ref:
            if ref in self.staged_files:
                ds = self.import_dataset_by_path(self.staged_files[ref], missing_markers=markers)
            elif ref in self.datasets:
                ds = self.datasets[ref]
                self.active_dataset_ref = ds.ref
                self.active_check_ref = self.latest_check_by_dataset.get(ds.ref)
            else:
                raise ToolOperationError("DATASET_REF_NOT_FOUND", f"找不到檔案或資料集代號：{ref}")
        elif use_active and self.active_dataset_ref and self.active_dataset_ref in self.datasets:
            ds = self.datasets[self.active_dataset_ref]
        elif self.staged_files:
            # Use the most recently staged file
            latest_ref = list(self.staged_files.keys())[-1]
            ds = self.import_dataset_by_path(self.staged_files[latest_ref], missing_markers=markers)
        else:
            raise ToolOperationError("DATASET_NOT_LOADED", "目前沒有已匯入或附加的檔案，請先拖曳、選擇或附加 CSV／Excel。")

        return {
            "ok": True,
            "dataset_ref": ds.ref,
            "format": ds.file_format,
            "encoding": ds.encoding,
            "rows": ds.row_count,
            "column_count": ds.column_count,
            "columns": list(ds.headers),
            "has_esur_schema": ds.has_esur_schema,
            "missing_markers_used": list(ds.missing_markers),
        }

    # ---- Tool 2: Inspect dataset overview ----
    def tool_inspect_dataset_overview(self, *, dataset_ref: str = "") -> dict[str, Any]:
        ds = self._resolve_dataset(dataset_ref)
        markers_cf = frozenset(m.casefold() for m in ds.missing_markers)
        col_summaries: list[dict[str, Any]] = []
        for idx, name in enumerate(ds.headers):
            blank = marker_miss = zeros = nums = texts = 0
            unique_vals: set[str] = set()
            for row in ds.rows:
                raw = row[idx]
                kind, _ = _classify_cell(raw, markers_cf)
                if kind == "blank":
                    blank += 1
                elif kind == "marker_missing":
                    marker_miss += 1
                else:
                    unique_vals.add(raw.strip())
                    if kind == "zero":
                        zeros += 1
                        nums += 1
                    elif kind == "number":
                        nums += 1
                    else:
                        texts += 1
            non_missing = nums + texts
            if non_missing == 0:
                inferred = "empty"
            elif texts == 0:
                inferred = "binary" if unique_vals <= {"0", "1", "0.0", "1.0"} else "numeric"
            elif nums > 0 and nums / non_missing >= 0.6:
                inferred = "numeric_with_text"
            elif len(unique_vals) <= max(20, int(non_missing * 0.2)):
                inferred = "categorical"
            else:
                inferred = "text"
            col_summaries.append({
                "name": name,
                "inferred_type": inferred,
                "non_missing_count": non_missing,
                "blank_count": blank,
                "marker_missing_count": marker_miss,
                "total_missing_count": blank + marker_miss,
                "real_zero_count": zeros,
                "unique_count": len(unique_vals),
            })

        return {
            "ok": True,
            "dataset_ref": ds.ref,
            "rows": ds.row_count,
            "column_count": ds.column_count,
            "has_esur_schema": ds.has_esur_schema,
            "columns": col_summaries,
        }

    # ---- Tool 3: Generic column / conditional statistics ----
    def tool_query_column_stats(
        self,
        *,
        dataset_ref: str = "",
        operation: str = "missing_summary",
        columns: list[str] | None = None,
        condition: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        ds = self._resolve_dataset(dataset_ref)
        markers_cf = frozenset(m.casefold() for m in ds.missing_markers)
        target_cols = list(columns) if columns else list(ds.headers)
        col_indices = [ds.column_index(c) for c in target_cols]
        top_k = max(1, min(int(top_k), 30))

        if operation == "missing_summary":
            per_col = []
            rows_with_missing = 0
            total_blank = total_marker = 0
            for r_idx, row in enumerate(ds.rows):
                if any(_classify_cell(row[ci], markers_cf)[0] in ("blank", "marker_missing") for ci in col_indices):
                    rows_with_missing += 1
            for col_name, ci in zip(target_cols, col_indices, strict=True):
                blank = marker = zeros = 0
                for row in ds.rows:
                    kind, _ = _classify_cell(row[ci], markers_cf)
                    if kind == "blank":
                        blank += 1
                    elif kind == "marker_missing":
                        marker += 1
                    elif kind == "zero":
                        zeros += 1
                total_blank += blank
                total_marker += marker
                per_col.append({
                    "column": col_name,
                    "total_missing": blank + marker,
                    "blank_count": blank,
                    "marker_missing_count": marker,
                    "real_zero_count": zeros,
                    "missing_rate": round((blank + marker) / max(1, ds.row_count), 6),
                })
            per_col.sort(key=lambda item: (-item["total_missing"], item["column"]))
            return {
                "ok": True,
                "dataset_ref": ds.ref,
                "operation": operation,
                "rows": ds.row_count,
                "rows_with_missing": rows_with_missing,
                "total_missing_cells": total_blank + total_marker,
                "total_blank_cells": total_blank,
                "total_marker_missing_cells": total_marker,
                "top_missing_columns": per_col[:top_k],
            }

        if operation == "duplicate_summary":
            buckets: dict[tuple[str, ...], list[int]] = {}
            for pos, row in enumerate(ds.rows):
                key = tuple(row[ci].strip() for ci in col_indices)
                buckets.setdefault(key, []).append(ds.source_row_numbers[pos])
            dup_groups = [rows for rows in buckets.values() if len(rows) > 1]
            extra_rows = sum(len(g) - 1 for g in dup_groups)
            total_in_dup_groups = sum(len(g) for g in dup_groups)
            return {
                "ok": True,
                "dataset_ref": ds.ref,
                "operation": operation,
                "checked_columns": target_cols,
                "rows": ds.row_count,
                "duplicate_groups": len(dup_groups),
                "duplicate_extra_rows": extra_rows,
                "rows_in_duplicate_groups": total_in_dup_groups,
                "example_row_groups": [g[:10] for g in dup_groups[:10]],
            }

        if operation == "value_counts":
            results: dict[str, Any] = {}
            for col_name, ci in zip(target_cols[:5], col_indices[:5], strict=True):
                counter: Counter[str] = Counter()
                missing_cnt = zero_cnt = 0
                for row in ds.rows:
                    raw = row[ci]
                    kind, _ = _classify_cell(raw, markers_cf)
                    if kind in ("blank", "marker_missing"):
                        missing_cnt += 1
                    else:
                        if kind == "zero":
                            zero_cnt += 1
                        counter[raw.strip()] += 1
                top_values = [
                    {"value_ref": self._category_ref(ds, ci, val), "count": cnt}
                    for val, cnt in counter.most_common(top_k)
                ]
                results[col_name] = {
                    "unique_non_missing": len(counter),
                    "missing_count": missing_cnt,
                    "real_zero_count": zero_cnt,
                    "top_values": top_values,
                }
            return {
                "ok": True,
                "dataset_ref": ds.ref,
                "operation": operation,
                "rows": ds.row_count,
                "columns": results,
            }

        if operation == "conditional_count":
            if not isinstance(condition, dict):
                raise ToolOperationError("INVALID_CONDITION", "conditional_count 需要提供結構化 condition 物件。")
            clauses = condition.get("clauses")
            logic = str(condition.get("logic") or "and").lower()
            if clauses is None:
                clauses = [condition]
            if not isinstance(clauses, list) or not clauses or logic not in ("and", "or"):
                raise ToolOperationError("INVALID_CONDITION", "condition.clauses 須為非空清單且 logic 為 and 或 or。")

            parsed_clauses = []
            for cl in clauses:
                if not isinstance(cl, dict) or not isinstance(cl.get("column"), str) or not isinstance(cl.get("op"), str):
                    raise ToolOperationError("INVALID_CONDITION", "每個條件子句須包含 column 與 op。")
                ci = ds.column_index(cl["column"])
                op = cl["op"]
                if op not in ("eq", "ne", "gt", "gte", "lt", "lte", "is_missing", "not_missing", "is_zero"):
                    raise ToolOperationError("INVALID_CONDITION", f"不支援的條件運算子：{op}")
                val = cl.get("value")
                value_ref = cl.get("value_ref")
                if value_ref is not None:
                    category = self._category_values.get(value_ref) if isinstance(value_ref, str) else None
                    if "value" in cl or op not in ("eq", "ne") or category is None or category[:2] != (ds.ref, ci):
                        raise ToolOperationError(
                            "INVALID_VALUE_REFERENCE", "類別代號只能用於原資料集與欄位的相等或不相等條件。"
                        )
                    val = category[2]
                parsed_clauses.append((ci, op, val, value_ref is not None))

            def _eval_clause(row: tuple[str, ...], ci: int, op: str, val: Any, by_reference: bool) -> bool:
                raw = row[ci]
                kind, num_v = _classify_cell(raw, markers_cf)
                if op == "is_missing":
                    return kind in ("blank", "marker_missing")
                if op == "not_missing":
                    return kind not in ("blank", "marker_missing")
                if op == "is_zero":
                    return kind == "zero"
                if kind in ("blank", "marker_missing"):
                    return False
                if by_reference:
                    return (raw.strip() == val) == (op == "eq")
                if op in ("gt", "gte", "lt", "lte"):
                    if num_v is None or val is None:
                        return False
                    try:
                        target_num = float(val)
                    except (TypeError, ValueError):
                        raise ToolOperationError("INVALID_CONDITION", f"數值比較目標無效：{val}") from None
                    if op == "gt":
                        return num_v > target_num
                    if op == "gte":
                        return num_v >= target_num
                    if op == "lt":
                        return num_v < target_num
                    return num_v <= target_num
                # eq / ne: compare numerically if both numeric, else case-sensitive trimmed string
                is_val_num, target_num = _is_numeric_value(str(val)) if val is not None else (False, None)
                if num_v is not None and is_val_num and target_num is not None:
                    matched = math.isclose(num_v, target_num, abs_tol=1e-12)
                else:
                    matched = raw.strip() == str(val).strip()
                return matched if op == "eq" else not matched

            matched_count = 0
            for row in ds.rows:
                outcomes = [_eval_clause(row, ci, op, val, by_reference) for ci, op, val, by_reference in parsed_clauses]
                if (all(outcomes) if logic == "and" else any(outcomes)):
                    matched_count += 1
            return {
                "ok": True,
                "dataset_ref": ds.ref,
                "operation": operation,
                "rows": ds.row_count,
                "matched_rows": matched_count,
                "matched_rate": round(matched_count / max(1, ds.row_count), 6),
            }

        raise ToolOperationError("INVALID_OPERATION", f"不支援的統計操作：{operation}")

    # ---- Tool 4: Run comprehensive data quality report ----
    def tool_run_data_quality_check(
        self,
        *,
        dataset_ref: str = "",
        key_columns: list[str] | None = None,
        missing_markers: list[str] | None = None,
    ) -> dict[str, Any]:
        ds = self._resolve_dataset(dataset_ref)
        markers = (
            tuple(dict.fromkeys(m.strip() for m in missing_markers if isinstance(m, str) and m.strip() and not _is_real_zero(m)))
            if missing_markers is not None
            else ds.missing_markers
        )
        markers_cf = frozenset(m.casefold() for m in markers)

        col_reports: list[dict[str, Any]] = []
        parse_failure_rows: dict[str, list[int]] = {}
        constant_columns: list[str] = []
        empty_columns: list[str] = []
        parse_failure_columns: list[str] = []
        total_blank = total_marker = total_zeros = 0

        for ci, name in enumerate(ds.headers):
            blank = marker = zeros = nums = texts = 0
            text_row_nums: list[int] = []
            unique_non_missing: set[str] = set()
            for r_pos, row in enumerate(ds.rows):
                raw = row[ci]
                kind, _ = _classify_cell(raw, markers_cf)
                if kind == "blank":
                    blank += 1
                elif kind == "marker_missing":
                    marker += 1
                else:
                    unique_non_missing.add(raw.strip())
                    if kind == "zero":
                        zeros += 1
                        nums += 1
                    elif kind == "number":
                        nums += 1
                    else:
                        texts += 1
                        text_row_nums.append(ds.source_row_numbers[r_pos])

            non_missing = nums + texts
            parse_fail_cnt = 0
            if non_missing == 0:
                inferred = "empty"
                empty_columns.append(name)
            elif texts == 0:
                inferred = "binary" if unique_non_missing <= {"0", "1", "0.0", "1.0"} else "numeric"
            elif nums >= 2 and (nums / non_missing) >= 0.6:
                inferred = "numeric"
                parse_fail_cnt = texts
                parse_failure_columns.append(name)
                parse_failure_rows[name] = text_row_nums[:50]
            elif len(unique_non_missing) <= max(20, int(non_missing * 0.25)):
                inferred = "categorical"
            else:
                inferred = "text"

            is_constant = non_missing > 0 and len(unique_non_missing) == 1
            if is_constant:
                constant_columns.append(name)

            total_blank += blank
            total_marker += marker
            total_zeros += zeros
            col_reports.append({
                "name": name,
                "inferred_type": inferred,
                "non_missing_count": non_missing,
                "blank_count": blank,
                "marker_missing_count": marker,
                "total_missing_count": blank + marker,
                "real_zero_count": zeros,
                "parse_failure_count": parse_fail_cnt,
                "unique_count": len(unique_non_missing),
                "is_constant": is_constant,
                "is_all_missing": non_missing == 0,
            })

        rows_with_missing = sum(
            1
            for row in ds.rows
            if any(_classify_cell(cell, markers_cf)[0] in ("blank", "marker_missing") for cell in row)
        )

        # Full-row exact duplicates
        row_buckets: dict[tuple[str, ...], list[int]] = {}
        for pos, row in enumerate(ds.rows):
            norm = tuple(c.strip() for c in row)
            row_buckets.setdefault(norm, []).append(ds.source_row_numbers[pos])
        exact_dup_groups = [g for g in row_buckets.values() if len(g) > 1]
        exact_dup_rows = sum(len(g) - 1 for g in exact_dup_groups)

        # Key-column duplicates (explicit key_columns or auto-detected ID-like column)
        checked_keys: list[str] = []
        if key_columns:
            checked_keys = [c for c in key_columns if c in ds.headers]
            for c in key_columns:
                if c not in ds.headers:
                    raise ToolOperationError("COLUMN_NOT_FOUND", f"找不到鍵值欄位：{c}")
        else:
            for c in ds.headers:
                if c.casefold() in _ID_NAME_HINTS:
                    checked_keys = [c]
                    break

        key_dup_groups: list[list[int]] = []
        key_dup_rows = 0
        if checked_keys:
            k_indices = [ds.column_index(c) for c in checked_keys]
            k_buckets: dict[tuple[str, ...], list[int]] = {}
            for pos, row in enumerate(ds.rows):
                k_val = tuple(row[ci].strip() for ci in k_indices)
                if all(v != "" for v in k_val):
                    k_buckets.setdefault(k_val, []).append(ds.source_row_numbers[pos])
            key_dup_groups = [g for g in k_buckets.values() if len(g) > 1]
            key_dup_rows = sum(len(g) - 1 for g in key_dup_groups)

        has_issues = bool(
            (total_blank + total_marker) > 0
            or exact_dup_rows > 0
            or key_dup_rows > 0
            or parse_failure_columns
            or constant_columns
            or empty_columns
        )

        self._seq_chk += 1
        chk_ref = f"chk_{self._seq_chk}"
        summary = {
            "check_ref": chk_ref,
            "dataset_ref": ds.ref,
            "rows": ds.row_count,
            "column_count": ds.column_count,
            "has_issues": has_issues,
            "total_missing_cells": total_blank + total_marker,
            "total_blank_cells": total_blank,
            "total_marker_missing_cells": total_marker,
            "rows_with_missing": rows_with_missing,
            "total_real_zero_cells": total_zeros,
            "exact_duplicate_rows": exact_dup_rows,
            "exact_duplicate_groups": len(exact_dup_groups),
            "key_columns_checked": checked_keys,
            "key_duplicate_rows": key_dup_rows,
            "key_duplicate_groups": len(key_dup_groups),
            "constant_columns": constant_columns,
            "empty_columns": empty_columns,
            "suspected_parse_failure_columns": parse_failure_columns,
            "missing_markers_used": list(markers),
            "columns": col_reports,
        }
        saved = SavedQualityCheck(
            ref=chk_ref,
            dataset_ref=ds.ref,
            dataset_sha256=ds.sha256,
            created_at=_iso_now(),
            summary=summary,
            local_details={
                "parse_failure_rows": parse_failure_rows,
                "exact_duplicate_row_groups": exact_dup_groups[:20],
                "key_duplicate_row_groups": key_dup_groups[:20],
            },
        )
        self.checks[chk_ref] = saved
        self.latest_check_by_dataset[ds.ref] = chk_ref
        self.active_check_ref = chk_ref
        return {"ok": True, **summary}

    # ---- Tool 5: Suggest role mapping (generic, non-blocking for read-only checks) ----
    def tool_suggest_role_mapping(self, *, dataset_ref: str = "") -> dict[str, Any]:
        ds = self._resolve_dataset(dataset_ref)
        overview = self.tool_inspect_dataset_overview(dataset_ref=ds.ref)["columns"]
        by_name = {c["name"]: c for c in overview}

        label_candidates: list[dict[str, Any]] = []
        group_candidates: list[dict[str, Any]] = []
        id_candidates: list[dict[str, Any]] = []

        for c in overview:
            name = c["name"]
            cf = name.casefold()
            uniq = c["unique_count"]
            non_miss = c["non_missing_count"]

            if cf in _LABEL_NAME_HINTS or cf.endswith("_label") or cf.endswith("_target"):
                conf = "high" if uniq == 2 else "medium"
                label_candidates.append({"column": name, "confidence": conf, "reason_code": "NAME_HINT_MATCH", "unique_count": uniq})
            if cf in _GROUP_NAME_HINTS or cf.endswith("_group") or "patient" in cf or "subject" in cf or "entity" in cf:
                conf = "high" if non_miss > 0 and uniq < non_miss else "medium"
                group_candidates.append({"column": name, "confidence": conf, "reason_code": "GROUP_NAME_HINT", "unique_count": uniq})
            if cf in _ID_NAME_HINTS or cf.endswith("_key") or cf.endswith("_id"):
                ratio = uniq / max(1, non_miss)
                conf = "high" if ratio >= 0.85 else "medium"
                id_candidates.append({"column": name, "confidence": conf, "reason_code": "ID_NAME_HINT", "unique_ratio": round(ratio, 4)})

        uncertainties: list[str] = []
        blocked_reasons: list[str] = []

        label_pick: str | None = None
        label_conf = "none"
        if len(label_candidates) == 1:
            label_pick = label_candidates[0]["column"]
            label_conf = label_candidates[0]["confidence"]
        elif len(label_candidates) > 1:
            uncertainties.append("AMBIGUOUS_LABEL_CANDIDATES")
            blocked_reasons.append("MULTIPLE_POSSIBLE_LABEL_COLUMNS")
        else:
            uncertainties.append("MISSING_LABEL_COLUMN")
            blocked_reasons.append("MISSING_LABEL_COLUMN")

        group_pick: str | None = None
        group_conf = "none"
        if len(group_candidates) == 1:
            group_pick = group_candidates[0]["column"]
            group_conf = group_candidates[0]["confidence"]
        elif len(group_candidates) > 1:
            uncertainties.append("AMBIGUOUS_GROUP_CANDIDATES")
            blocked_reasons.append("MULTIPLE_POSSIBLE_GROUP_COLUMNS")
        else:
            uncertainties.append("MISSING_GROUP_COLUMN")
            blocked_reasons.append("MISSING_GROUP_COLUMN")

        id_pick: str | None = None
        id_conf = "none"
        non_group_ids = [c for c in id_candidates if c["column"] != group_pick and c["column"] != label_pick]
        if len(non_group_ids) == 1:
            id_pick = non_group_ids[0]["column"]
            id_conf = non_group_ids[0]["confidence"]
        elif len(non_group_ids) > 1:
            id_pick = non_group_ids[0]["column"]
            id_conf = "low"
            uncertainties.append("MULTIPLE_ID_CANDIDATES")

        reserved = {x for x in (label_pick, group_pick, id_pick) if x}
        features = [c["name"] for c in overview if c["name"] not in reserved and not by_name[c["name"]]["non_missing_count"] == 0]
        needs_confirmation = bool(uncertainties) or label_pick is None or group_pick is None

        self._seq_map += 1
        map_ref = f"map_{self._seq_map}"
        suggestion = {
            "mapping_ref": map_ref,
            "dataset_ref": ds.ref,
            "label": label_pick,
            "label_confidence": label_conf,
            "label_candidates": label_candidates,
            "group": group_pick,
            "group_confidence": group_conf,
            "group_candidates": group_candidates,
            "id": id_pick,
            "id_confidence": id_conf,
            "id_candidates": non_group_ids,
            "features": features,
            "needs_user_confirmation": needs_confirmation,
            "readonly_check_allowed": True,
            "training_ready": not needs_confirmation,
            "blocked_for_training_reasons": blocked_reasons,
            "uncertainties": uncertainties,
            "has_esur_schema": ds.has_esur_schema,
        }
        saved = SavedRoleMapping(
            ref=map_ref,
            dataset_ref=ds.ref,
            dataset_sha256=ds.sha256,
            created_at=_iso_now(),
            suggestion=suggestion,
        )
        self.mappings[map_ref] = saved
        self.latest_mapping_by_dataset[ds.ref] = map_ref
        return {"ok": True, **suggestion}

    # ---- Tool 6: Export saved quality check as Markdown + PDF ----
    def tool_export_check_report_pdf(
        self,
        *,
        check_ref: str = "",
        title: str = "",
        include_mapping_ref: str = "",
        filename_stem: str = "",
    ) -> dict[str, Any]:
        ref = (check_ref or "").strip()
        if ref:
            if ref not in self.checks:
                raise ToolOperationError("CHECK_NOT_FOUND", f"找不到健檢代號：{ref}")
            check = self.checks[ref]
        else:
            # Resolve unambiguously for the active dataset!
            if not self.active_dataset_ref:
                raise ToolOperationError("CHECK_NOT_FOUND", "尚未有可匯出的資料健檢結果，請先執行資料健檢。")
            active_chk = self.latest_check_by_dataset.get(self.active_dataset_ref)
            if not active_chk:
                other = [{"check_ref": c.ref, "dataset_ref": c.dataset_ref} for c in self.checks.values()]
                raise ToolOperationError(
                    "ACTIVE_DATASET_NOT_CHECKED",
                    f"目前資料集 {self.active_dataset_ref} 尚未執行資料健檢；請先對 {self.active_dataset_ref} 執行健檢，或明確指定既有健檢代號。",
                    details={"active_dataset_ref": self.active_dataset_ref, "other_checks": other},
                )
            check = self.checks[active_chk]

        ds = self.datasets.get(check.dataset_ref)
        if ds is None:
            raise ToolOperationError("DATASET_REF_NOT_FOUND", f"找不到對應資料集 {check.dataset_ref}。")

        mapping: SavedRoleMapping | None = None
        m_ref = (include_mapping_ref or "").strip() or self.latest_mapping_by_dataset.get(ds.ref, "")
        if m_ref and m_ref in self.mappings and self.mappings[m_ref].dataset_ref == ds.ref:
            mapping = self.mappings[m_ref]

        md_text = build_quality_report_markdown(ds, check, mapping, title=title)
        safe_title = title.strip() or f"資料品質健檢報告（{ds.ref}）"
        saved = self.save_pdf_report(
            md_text, title=safe_title, filename_stem=filename_stem or f"quality-report-{ds.ref}-{check.ref}",
            dataset_ref=ds.ref, check_ref=check.ref,
        )
        return {
            "ok": True,
            "artifact_ref": saved.ref,
            "kind": "pdf",
            "title": safe_title,
            "dataset_ref": ds.ref,
            "check_ref": check.ref,
            "mapping_ref": mapping.ref if mapping else None,
            "filename": saved.filename,
            "pages": saved.pages,
            "size_bytes": saved.size_bytes,
        }

    def save_pdf_report(
        self,
        markdown: str,
        *,
        title: str,
        filename_stem: str,
        dataset_ref: str = "",
        check_ref: str = "",
    ) -> SavedArtifact:
        html_text = markdown_to_report_html(markdown, title=title)
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", filename_stem.strip())[:60] or "report"

        # Publish each complete export to its own directory, even when the name is reused.
        destination = self.artifacts_dir / f"report-{uuid4().hex}"
        with TemporaryDirectory(prefix="report-pending-", dir=self.artifacts_dir) as scratch:
            pending = Path(scratch) / "files"
            pending.mkdir()
            (pending / f"{stem}.md").write_text(markdown, encoding="utf-8")
            (pending / f"{stem}.html").write_text(html_text, encoding="utf-8")
            pending_pdf = pending / f"{stem}.pdf"
            pages = self.pdf_renderer(html_text, pending_pdf)
            size_bytes = pending_pdf.stat().st_size
            sha256 = _file_sha256(pending_pdf)
            pending.rename(destination)

        self._seq_art += 1
        art_ref = f"art_{self._seq_art}"
        saved = SavedArtifact(
            ref=art_ref,
            kind="pdf",
            title=title,
            dataset_ref=dataset_ref,
            check_ref=check_ref,
            markdown_path=destination / f"{stem}.md",
            html_path=destination / f"{stem}.html",
            pdf_path=destination / f"{stem}.pdf",
            filename=f"{stem}.pdf",
            pages=pages,
            size_bytes=size_bytes,
            sha256=sha256,
            created_at=_iso_now(),
        )
        self.artifacts[art_ref] = saved
        return saved
