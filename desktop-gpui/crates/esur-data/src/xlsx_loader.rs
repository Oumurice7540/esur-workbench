//! Pure-Rust streaming `.xlsx` worksheet loader using `flate2` + `quick-xml` (zero external heavy crates).
//! Reads `xl/sharedStrings.xml` and `xl/worksheets/sheet1.xml` cleanly with cancellation & progress.

use crate::table::DataTable;
use flate2::read::DeflateDecoder;
use quick_xml::{Reader, events::Event};
use std::{
    collections::HashMap,
    fs,
    io::Read,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

fn read_le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn read_le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn extract_zip_entries(bytes: &[u8], wanted: &[&str]) -> Result<HashMap<String, Vec<u8>>, String> {
    // Locate End of Central Directory (EOCD)
    let min_eocd = 22usize;
    if bytes.len() < min_eocd {
        return Err("無效的 XLSX 壓縮檔".into());
    }
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for pos in (search_start..=bytes.len() - min_eocd).rev() {
        if &bytes[pos..pos + 4] == b"PK\x05\x06" {
            eocd_pos = Some(pos);
            break;
        }
    }
    let eocd = eocd_pos.ok_or("找不到 XLSX ZIP 目錄結尾")?;
    let entry_count = read_le_u16(bytes, eocd + 10) as usize;
    let cd_offset = read_le_u32(bytes, eocd + 16) as usize;

    let mut out = HashMap::new();
    let mut pos = cd_offset;
    for _ in 0..entry_count {
        if pos + 46 > bytes.len() || &bytes[pos..pos + 4] != b"PK\x01\x02" {
            break;
        }
        let method = read_le_u16(bytes, pos + 10);
        let comp_size = read_le_u32(bytes, pos + 20) as usize;
        let name_len = read_le_u16(bytes, pos + 28) as usize;
        let extra_len = read_le_u16(bytes, pos + 30) as usize;
        let comment_len = read_le_u16(bytes, pos + 32) as usize;
        let local_off = read_le_u32(bytes, pos + 42) as usize;
        let name = String::from_utf8_lossy(&bytes[pos + 46..pos + 46 + name_len]).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        if !wanted.iter().any(|w| *w == name) {
            continue;
        }
        if local_off + 30 > bytes.len() || &bytes[local_off..local_off + 4] != b"PK\x03\x04" {
            continue;
        }
        let l_name_len = read_le_u16(bytes, local_off + 26) as usize;
        let l_extra_len = read_le_u16(bytes, local_off + 28) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = (data_start + comp_size).min(bytes.len());
        let slice = &bytes[data_start..data_end];
        let unpacked = match method {
            0 => slice.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(slice);
                let mut buf = Vec::new();
                dec.read_to_end(&mut buf)
                    .map_err(|e| format!("解壓 XLSX 內容失敗: {e}"))?;
                buf
            }
            _ => return Err(format!("不支援的 XLSX 壓縮方式: {method}")),
        };
        out.insert(name, unpacked);
    }
    Ok(out)
}

fn decode_general_ref(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        s if s.starts_with("#x") || s.starts_with("#X") => u32::from_str_radix(&s[2..], 16)
            .ok()
            .and_then(char::from_u32),
        s if s.starts_with('#') => s[1..].parse::<u32>().ok().and_then(char::from_u32),
        _ => None,
    }
}

fn parse_shared_strings(xml: &[u8]) -> Vec<String> {
    let mut reader = Reader::from_reader(xml);
    let mut strings = Vec::new();
    let mut in_si = false;
    let mut in_t = false;
    let mut cur = String::new();
    let mut buf = Vec::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "si" => {
                    in_si = true;
                    cur.clear();
                }
                "t" if in_si => in_t = true,
                _ => {}
            },
            Ok(Event::Text(t)) if in_si && in_t => {
                cur.push_str(&t.xml10_content());
            }
            Ok(Event::GeneralRef(r)) if in_si && in_t => {
                if let Some(ch) = decode_general_ref(r.as_ref()) {
                    cur.push(ch);
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                "t" => in_t = false,
                "si" => {
                    in_si = false;
                    strings.push(std::mem::take(&mut cur));
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    strings
}

fn col_ref_to_index(cell_ref: &str) -> Option<usize> {
    let mut col = 0usize;
    let mut any = false;
    for b in cell_ref.bytes() {
        if b.is_ascii_alphabetic() {
            any = true;
            col = col * 26 + ((b.to_ascii_uppercase() - b'A') as usize + 1);
        } else {
            break;
        }
    }
    if any && col > 0 { Some(col - 1) } else { None }
}

pub fn load_xlsx_file<F>(
    path: &Path,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<DataTable, String>
where
    F: FnMut(usize, f32),
{
    let started = Instant::now();
    let raw = fs::read(path).map_err(|e| format!("讀取 XLSX 失敗 ({}): {e}", path.display()))?;
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err("已取消 XLSX 載入".into());
    }
    let entries = extract_zip_entries(&raw, &["xl/sharedStrings.xml", "xl/worksheets/sheet1.xml"])?;
    let shared = entries
        .get("xl/sharedStrings.xml")
        .map(|b| parse_shared_strings(b))
        .unwrap_or_default();
    let sheet_xml = entries
        .get("xl/worksheets/sheet1.xml")
        .ok_or("XLSX 缺少 xl/worksheets/sheet1.xml")?;

    let mut reader = Reader::from_reader(sheet_xml.as_slice());
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut cell_col = 0usize;
    let mut cell_type = String::new();
    let mut in_val = false;
    let mut in_inline_t = false;
    let mut val_buf = String::new();
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "row" => {
                    current_row.clear();
                    cell_col = 0;
                }
                "c" => {
                    cell_type.clear();
                    val_buf.clear();
                    for attr in e.attributes().flatten() {
                        match attr.key.local_name().as_ref() {
                            "r" => {
                                if let Some(idx) = col_ref_to_index(attr.value.as_ref()) {
                                    cell_col = idx;
                                }
                            }
                            "t" => {
                                cell_type = attr.value.into_owned();
                            }
                            _ => {}
                        }
                    }
                }
                "v" => in_val = true,
                "t" => in_inline_t = true,
                _ => {}
            },
            Ok(Event::Text(t)) if in_val || in_inline_t => {
                val_buf.push_str(&t.xml10_content());
            }
            Ok(Event::GeneralRef(r)) if in_val || in_inline_t => {
                if let Some(ch) = decode_general_ref(r.as_ref()) {
                    val_buf.push(ch);
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                "v" => in_val = false,
                "t" => in_inline_t = false,
                "c" => {
                    let resolved = if cell_type == "s" {
                        val_buf
                            .trim()
                            .parse::<usize>()
                            .ok()
                            .and_then(|idx| shared.get(idx).cloned())
                            .unwrap_or_default()
                    } else {
                        std::mem::take(&mut val_buf)
                    };
                    if current_row.len() <= cell_col {
                        current_row.resize(cell_col + 1, String::new());
                    }
                    current_row[cell_col] = resolved;
                    cell_col += 1;
                }
                "row" if !current_row.is_empty() => {
                    rows.push(std::mem::take(&mut current_row));
                    if rows.len().is_multiple_of(1000) {
                        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                            return Err("已取消 XLSX 載入".into());
                        }
                        on_progress(rows.len(), 0.5);
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("解析 XLSX XML 失敗: {e}")),
            _ => {}
        }
        buf.clear();
    }

    on_progress(rows.len(), 1.0);
    if rows.is_empty() {
        return Err("XLSX 工作表內容為空".into());
    }
    let headers = rows.remove(0);
    let col_count = headers.len();
    let mut cols: Vec<Vec<String>> = (0..col_count)
        .map(|_| Vec::with_capacity(rows.len()))
        .collect();
    for r in rows {
        for (c, col) in cols.iter_mut().enumerate().take(col_count) {
            col.push(r.get(c).cloned().unwrap_or_default());
        }
    }
    let label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("data.xlsx")
        .to_owned();
    Ok(DataTable::from_raw_columns(
        label,
        headers,
        cols,
        started.elapsed().as_secs_f64() * 1000.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in entries {
            let off = out.len() as u32;
            let nb = name.as_bytes();
            let c = crc32(data);
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&c.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(data);

            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&c.to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = out.len() as u32;
        let cd_len = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn loads_real_xlsx_with_shared_strings_entities_sparse_cells_and_cjk_path() {
        let shared = r#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="5" uniqueCount="5">
  <si><t>案例編號</t></si>
  <si><t>年齡</t></si>
  <si><t>主訴診斷</t></si>
  <si><t>急性闌尾炎 &amp; 腹痛</t></si>
  <si><t>輕微擦傷</t></si>
</sst>"#
            .as_bytes();
        let sheet = br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="B1" t="s"><v>1</v></c>
      <c r="C1" t="s"><v>2</v></c>
    </row>
    <row r="2">
      <c r="A2" t="inlineStr"><is><t>SIM-X01</t></is></c>
      <c r="B2"><v>42.5</v></c>
      <c r="C2" t="s"><v>3</v></c>
    </row>
    <row r="3">
      <c r="A3" t="inlineStr"><is><t>SIM-X02</t></is></c>
      <c r="C3" t="s"><v>4</v></c>
    </row>
  </sheetData>
</worksheet>"#;
        let zip_bytes = build_stored_zip(&[
            ("xl/sharedStrings.xml", shared),
            ("xl/worksheets/sheet1.xml", sheet),
        ]);
        let dir = std::env::temp_dir().join("esur_xlsx test 中文路徑");
        let _ = fs::create_dir_all(&dir);
        let xlsx_path = dir.join("人工測試 表格.xlsx");
        fs::write(&xlsx_path, &zip_bytes).expect("write synthetic xlsx");

        let tbl = load_xlsx_file(&xlsx_path, None, |_, _| {}).expect("parse synthetic xlsx");
        assert_eq!(tbl.row_count(), 2);
        assert_eq!(tbl.col_count(), 3);
        assert_eq!(tbl.headers[0], "案例編號");
        assert_eq!(tbl.headers[2], "主訴診斷");
        assert_eq!(tbl.cell_string(0, 0), "SIM-X01");
        assert_eq!(tbl.cell_string(0, 1), "42.5");
        assert_eq!(tbl.cell_string(0, 2), "急性闌尾炎 & 腹痛");
        // Sparse missing cell B3 must stay empty while C3 aligns to column index 2
        assert_eq!(tbl.cell_string(1, 0), "SIM-X02");
        assert_eq!(tbl.cell_string(1, 1), "");
        assert_eq!(tbl.cell_string(1, 2), "輕微擦傷");

        // Cancellation honored immediately
        let cancel = AtomicBool::new(true);
        assert!(load_xlsx_file(&xlsx_path, Some(&cancel), |_, _| {}).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
