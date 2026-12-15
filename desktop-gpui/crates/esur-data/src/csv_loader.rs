//! Streaming RFC 4180 CSV loader (UTF-8, UTF-8 BOM, UTF-16 LE/BE, Big5/CP950, Latin-1)
//! with cancellation, progress reporting, and exact column/row-ID preserving export.

use crate::table::DataTable;
use esur_platform::diagnostics::decode_codepage;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsvEncoding {
    Auto,
    Utf8,
    Big5,
    Latin1,
}

#[derive(Clone, Debug)]
pub struct CsvLoadOptions {
    pub encoding: CsvEncoding,
    pub header_row_1based: usize,
    pub max_rows: Option<usize>,
}

impl Default for CsvLoadOptions {
    fn default() -> Self {
        Self {
            encoding: CsvEncoding::Auto,
            header_row_1based: 1,
            max_rows: None,
        }
    }
}

fn decode_bytes(raw: &[u8], enc: CsvEncoding) -> String {
    if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(&raw[3..]).into_owned();
    }
    if raw.starts_with(&[0xFF, 0xFE]) && raw.len() >= 2 {
        let u16s: Vec<u16> = raw[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s);
    }
    if raw.starts_with(&[0xFE, 0xFF]) && raw.len() >= 2 {
        let u16s: Vec<u16> = raw[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s);
    }
    match enc {
        CsvEncoding::Utf8 => String::from_utf8_lossy(raw).into_owned(),
        CsvEncoding::Big5 => decode_codepage(raw, 950),
        CsvEncoding::Latin1 => raw.iter().map(|&b| b as char).collect(),
        CsvEncoding::Auto => {
            if let Ok(s) = std::str::from_utf8(raw) {
                s.to_owned()
            } else {
                decode_codepage(raw, 950)
            }
        }
    }
}

/// Parses RFC 4180 CSV text into rows with cancellation & progress checks every 4,096 records.
fn parse_csv_records<F>(
    text: &str,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<Vec<Vec<String>>, String>
where
    F: FnMut(usize, f32),
{
    let bytes = text.as_bytes();
    let total = bytes.len().max(1);
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    field.push('"');
                    i += 2;
                } else {
                    in_quotes = false;
                    i += 1;
                }
            } else {
                // Copy UTF-8 char slice safely
                let ch = text[i..].chars().next().unwrap();
                field.push(ch);
                i += ch.len_utf8();
            }
        } else {
            match b {
                b'"' if field.is_empty() => {
                    in_quotes = true;
                    i += 1;
                }
                b',' => {
                    row.push(std::mem::take(&mut field));
                    i += 1;
                }
                b'\r' => {
                    row.push(std::mem::take(&mut field));
                    if !(row.len() == 1 && row[0].is_empty()) {
                        rows.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                    i += if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                        2
                    } else {
                        1
                    };
                    if rows.len().is_multiple_of(4096) {
                        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                            return Err("已取消 CSV 載入".into());
                        }
                        on_progress(rows.len(), (i as f32) / (total as f32));
                    }
                }
                b'\n' => {
                    row.push(std::mem::take(&mut field));
                    if !(row.len() == 1 && row[0].is_empty()) {
                        rows.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                    i += 1;
                    if rows.len().is_multiple_of(4096) {
                        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                            return Err("已取消 CSV 載入".into());
                        }
                        on_progress(rows.len(), (i as f32) / (total as f32));
                    }
                }
                _ => {
                    let ch = text[i..].chars().next().unwrap();
                    field.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    on_progress(rows.len(), 1.0);
    Ok(rows)
}

pub fn load_csv_file<F>(
    path: &Path,
    options: &CsvLoadOptions,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<DataTable, String>
where
    F: FnMut(usize, f32),
{
    let started = Instant::now();
    let raw = fs::read(path).map_err(|e| format!("讀取 CSV 失敗 ({}): {e}", path.display()))?;
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err("已取消 CSV 載入".into());
    }
    let decoded = decode_bytes(&raw, options.encoding);
    let records = parse_csv_records(&decoded, cancel, &mut on_progress)?;
    if records.is_empty() {
        return Err("CSV 檔案內容為空".into());
    }
    let hdr_idx = options
        .header_row_1based
        .saturating_sub(1)
        .min(records.len() - 1);
    let headers: Vec<String> = records[hdr_idx]
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let trimmed = h.trim();
            if trimmed.is_empty() {
                format!("欄位_{}", i + 1)
            } else {
                trimmed.to_owned()
            }
        })
        .collect();
    let col_count = headers.len();
    let data_slice = &records[hdr_idx + 1..];
    let limit = options
        .max_rows
        .map(|m| m.min(data_slice.len()))
        .unwrap_or(data_slice.len());

    let mut cols: Vec<Vec<String>> = (0..col_count).map(|_| Vec::with_capacity(limit)).collect();
    for rec in &data_slice[..limit] {
        for (c, col) in cols.iter_mut().enumerate().take(col_count) {
            col.push(rec.get(c).cloned().unwrap_or_default());
        }
    }

    let label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("data.csv")
        .to_owned();
    Ok(DataTable::from_raw_columns(
        label,
        headers,
        cols,
        started.elapsed().as_secs_f64() * 1000.0,
    ))
}

fn escape_csv_cell(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

/// Exports either all rows or a filtered/sorted subset (preserving exact column correspondence and edits)
/// with UTF-8 BOM so Microsoft Excel on Windows opens Traditional Chinese cleanly.
pub fn export_csv(
    table: &DataTable,
    row_indices: Option<&[usize]>,
    destination: &Path,
) -> Result<usize, String> {
    export_csv_with_overlay(
        table,
        &std::collections::BTreeMap::new(),
        row_indices,
        destination,
        true,
    )
}

/// Exports `table` applying an external copy-on-write dirty-cell `overlay` keyed by `(stable_row_id, col_idx)`.
/// Never mutates or clones `table`.
pub fn export_csv_with_overlay(
    table: &DataTable,
    overlay: &std::collections::BTreeMap<(u64, usize), String>,
    row_indices: Option<&[usize]>,
    destination: &Path,
    with_bom: bool,
) -> Result<usize, String> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("無法建立匯出目錄: {e}"))?;
    }
    let file = File::create(destination)
        .map_err(|e| format!("無法建立 CSV 檔 ({}): {e}", destination.display()))?;
    let mut w = BufWriter::new(file);
    if with_bom {
        w.write_all(&[0xEF, 0xBB, 0xBF])
            .map_err(|e| format!("寫入 UTF-8 BOM 失敗: {e}"))?;
    }

    let header_line: Vec<String> = table.headers.iter().map(|h| escape_csv_cell(h)).collect();
    writeln!(w, "{}", header_line.join(",")).map_err(|e| format!("寫入表頭失敗: {e}"))?;

    let mut exported = 0usize;
    let indices_storage: Vec<usize>;
    let indices: &[usize] = match row_indices {
        Some(slice) => slice,
        None => {
            indices_storage = (0..table.row_count()).collect();
            &indices_storage
        }
    };

    let mut line_cells = Vec::with_capacity(table.col_count());
    for &r in indices {
        let rid = table.row_ids.get(r).copied().unwrap_or(0);
        line_cells.clear();
        for c in 0..table.col_count() {
            let cell = if !overlay.is_empty() {
                overlay
                    .get(&(rid, c))
                    .cloned()
                    .unwrap_or_else(|| table.cell_string(r, c))
            } else {
                table.cell_string(r, c)
            };
            line_cells.push(escape_csv_cell(&cell));
        }
        writeln!(w, "{}", line_cells.join(",")).map_err(|e| format!("寫入資料列失敗: {e}"))?;
        exported += 1;
    }
    w.flush().map_err(|e| format!("完成寫入失敗: {e}"))?;
    Ok(exported)
}
