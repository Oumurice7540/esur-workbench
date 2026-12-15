//! Audited pure-Rust ZIP / ZIP64 reader for `.esurmodel` packages.
//!
//! Enforces EVERY security rule from `esur_desktop/model_runtime/archive.py` BEFORE
//! installing or touching any Python model loader:
//! - Path traversal rejection (`..`, `/`, `\`, `:`, `//`, leading `.`, trailing space/dot,
//!   Windows reserved device names, path > 240 chars, > 16 segments).
//! - Rejects symlinks (Unix S_IFMT != regular / Windows reparse point 0x400), encrypted entries,
//!   unsupported compression methods (only Stored=0 and Deflate=8 allowed), case-insensitive collisions.
//! - Allowlist extensions ONLY: `.json`, `.cbm`, `.safetensors`, `.ubj`, `.txt`.
//! - Rejects embedded `context/` or `context_manifest.json` in exchange archives.
//! - Enforces file count <= 1,024, `esurmodel.json` <= 1 MiB, cumulative unpacked bytes <= 8 GiB
//!   DURING streaming decompression (immune to forged ZIP header sizes / ZIP bombs).
//! - Computes streaming SHA-256 of every entry without executing any code.

use crate::sha256::Sha256;
use flate2::read::DeflateDecoder;
use std::{
    collections::{BTreeMap, HashSet},
    io::Read,
};
use thiserror::Error;

pub const MAX_ARCHIVE_FILES: usize = 1024;
pub const MAX_INDEX_BYTES: u64 = 1024 * 1024; // 1 MiB
pub const MAX_UNPACKED_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB
pub const MAX_PATH_LEN: usize = 240;
pub const MAX_PATH_DEPTH: usize = 16;

const ALLOWED_EXTENSIONS: [&str; 5] = [".json", ".safetensors", ".cbm", ".txt", ".ubj"];
const RESERVED_WINDOWS_NAMES: [&str; 22] = [
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

#[derive(Debug, Error)]
pub enum ArchiveSecurityError {
    #[error("無效的 .esurmodel ZIP 容器：{0}")]
    InvalidZip(String),
    #[error("不安全的套件路徑（拒絕路徑穿越或非法字元）：{0}")]
    UnsafePath(String),
    #[error("套件包含不允許的檔案類型：{0}")]
    ForbiddenExtension(String),
    #[error("套件包含加密、符號連結或不支援的壓縮項目：{0}")]
    ForbiddenEntryFlag(String),
    #[error("套件內發現大小寫衝突重複檔名：{0}")]
    CaseCollision(String),
    #[error("套件超出安全容量或檔案數量上限：{0}")]
    LimitExceeded(String),
    #[error("套件索引 esurmodel.json 缺失或格式錯誤：{0}")]
    InvalidIndex(String),
    #[error("檔案完整性 SHA-256 驗證失敗：{0}")]
    HashMismatch(String),
}

#[derive(Clone, Debug)]
pub struct VerifiedZipEntry {
    pub name: String,
    pub unpacked_size: u64,
    pub sha256_hex: String,
    /// Small JSON metadata files (<= 2 MiB) kept in memory for manifest inspection;
    /// large weight files are streamed & hashed only without retaining bytes in RAM!
    pub small_json_bytes: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct VerifiedArchiveContent {
    pub archive_sha256: String,
    pub total_unpacked_bytes: u64,
    pub entries: BTreeMap<String, VerifiedZipEntry>,
}

fn read_le_u16(b: &[u8], off: usize) -> Result<u16, ArchiveSecurityError> {
    if off + 2 > b.len() {
        return Err(ArchiveSecurityError::InvalidZip(
            "unexpected EOF u16".into(),
        ));
    }
    Ok(u16::from_le_bytes([b[off], b[off + 1]]))
}

fn read_le_u32(b: &[u8], off: usize) -> Result<u32, ArchiveSecurityError> {
    if off + 4 > b.len() {
        return Err(ArchiveSecurityError::InvalidZip(
            "unexpected EOF u32".into(),
        ));
    }
    Ok(u32::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
    ]))
}

fn read_le_u64(b: &[u8], off: usize) -> Result<u64, ArchiveSecurityError> {
    if off + 8 > b.len() {
        return Err(ArchiveSecurityError::InvalidZip(
            "unexpected EOF u64".into(),
        ));
    }
    Ok(u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ]))
}

pub fn validate_entry_path(name: &str) -> Result<(), ArchiveSecurityError> {
    if name.is_empty()
        || name.len() > MAX_PATH_LEN
        || name.starts_with('/')
        || name.ends_with('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains("//")
        || name.contains('\0')
        || name.trim() != name
    {
        return Err(ArchiveSecurityError::UnsafePath(name.to_owned()));
    }
    let parts: Vec<&str> = name.split('/').collect();
    if parts.len() > MAX_PATH_DEPTH {
        return Err(ArchiveSecurityError::UnsafePath(format!(
            "目錄層級超過 {MAX_PATH_DEPTH} 層: {name}"
        )));
    }
    for seg in &parts {
        if seg.is_empty()
            || *seg == "."
            || *seg == ".."
            || seg.starts_with('.')
            || seg.ends_with(' ')
            || seg.ends_with('.')
        {
            return Err(ArchiveSecurityError::UnsafePath(name.to_owned()));
        }
        let lower = seg.to_ascii_lowercase();
        let stem = lower.split('.').next().unwrap_or("");
        if RESERVED_WINDOWS_NAMES.contains(&stem) {
            return Err(ArchiveSecurityError::UnsafePath(format!(
                "Windows 保留裝置名稱: {name}"
            )));
        }
        if lower == "context" || lower == "context_manifest.json" {
            return Err(ArchiveSecurityError::UnsafePath(format!(
                "交換套件不得內嵌 context 私有資料: {name}"
            )));
        }
    }
    let lower_full = name.to_ascii_lowercase();
    if !ALLOWED_EXTENSIONS
        .iter()
        .any(|ext| lower_full.ends_with(ext))
    {
        return Err(ArchiveSecurityError::ForbiddenExtension(name.to_owned()));
    }
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Streams decompression while computing SHA-256 and enforcing an exact byte cap so a ZIP bomb
/// can NEVER exhaust RAM or disk!
fn stream_verify_entry(
    compressed: &[u8],
    method: u16,
    max_allowed_bytes: u64,
    keep_json_bytes: bool,
) -> Result<(u64, String, Option<Vec<u8>>), ArchiveSecurityError> {
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    let mut kept = if keep_json_bytes {
        Some(Vec::new())
    } else {
        None
    };

    let mut process_chunk = |chunk: &[u8]| -> Result<(), ArchiveSecurityError> {
        total = total.saturating_add(chunk.len() as u64);
        if total > max_allowed_bytes {
            return Err(ArchiveSecurityError::LimitExceeded(format!(
                "解壓縮容量超過上限 ({max_allowed_bytes} bytes)"
            )));
        }
        hasher.update(chunk);
        if let Some(buf) = kept.as_mut() {
            if buf.len() + chunk.len() <= 2 * 1024 * 1024 {
                buf.extend_from_slice(chunk);
            } else {
                kept = None;
            }
        }
        Ok(())
    };

    match method {
        0 => {
            process_chunk(compressed)?;
        }
        8 => {
            let mut dec = DeflateDecoder::new(compressed);
            let mut buf = [0u8; 32768];
            loop {
                let n = dec.read(&mut buf).map_err(|e| {
                    ArchiveSecurityError::InvalidZip(format!("Deflate 解壓失敗: {e}"))
                })?;
                if n == 0 {
                    break;
                }
                process_chunk(&buf[..n])?;
            }
        }
        other => {
            return Err(ArchiveSecurityError::ForbiddenEntryFlag(format!(
                "不支援的壓縮方法 {other}"
            )));
        }
    }

    Ok((total, hex_lower(&hasher.finalize()), kept))
}

fn locate_central_directory(bytes: &[u8]) -> Result<(usize, usize), ArchiveSecurityError> {
    if bytes.len() < 22 {
        return Err(ArchiveSecurityError::InvalidZip("檔案過小".into()));
    }
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for pos in (search_start..=bytes.len() - 22).rev() {
        if &bytes[pos..pos + 4] == b"PK\x05\x06" {
            eocd_pos = Some(pos);
            break;
        }
    }
    let eocd =
        eocd_pos.ok_or_else(|| ArchiveSecurityError::InvalidZip("找不到 EOCD 標記".into()))?;
    let mut entry_count = read_le_u16(bytes, eocd + 10)? as usize;
    let mut cd_offset = read_le_u32(bytes, eocd + 16)? as usize;

    // Handle ZIP64 EOCD Locator if present right before EOCD
    if eocd >= 20 && &bytes[eocd - 20..eocd - 16] == b"PK\x06\x07" {
        let z64_off = read_le_u64(bytes, eocd - 12)? as usize;
        if z64_off + 56 <= bytes.len() && &bytes[z64_off..z64_off + 4] == b"PK\x06\x06" {
            entry_count = read_le_u64(bytes, z64_off + 32)? as usize;
            cd_offset = read_le_u64(bytes, z64_off + 48)? as usize;
        }
    }
    Ok((entry_count, cd_offset))
}

pub fn verify_esurmodel_bytes(
    bytes: &[u8],
    max_unpacked_override: Option<u64>,
) -> Result<VerifiedArchiveContent, ArchiveSecurityError> {
    let max_bytes = max_unpacked_override.unwrap_or(MAX_UNPACKED_BYTES);
    let archive_sha256 = hex_lower(&Sha256::digest(bytes));
    let (entry_count, cd_offset) = locate_central_directory(bytes)?;

    if entry_count == 0 {
        return Err(ArchiveSecurityError::InvalidZip(
            "套件不包含任何檔案".into(),
        ));
    }
    if entry_count > MAX_ARCHIVE_FILES {
        return Err(ArchiveSecurityError::LimitExceeded(format!(
            "檔案數 {entry_count} 超過上限 {MAX_ARCHIVE_FILES}"
        )));
    }

    let mut pos = cd_offset;
    let mut seen_lower = HashSet::new();
    let mut entries: BTreeMap<String, VerifiedZipEntry> = BTreeMap::new();
    let mut cumulative_bytes: u64 = 0;

    for _ in 0..entry_count {
        if pos + 46 > bytes.len() || &bytes[pos..pos + 4] != b"PK\x01\x02" {
            return Err(ArchiveSecurityError::InvalidZip("中央目錄損毀".into()));
        }
        let version_made_by = read_le_u16(bytes, pos + 4)?;
        let flags = read_le_u16(bytes, pos + 8)?;
        let method = read_le_u16(bytes, pos + 10)?;
        let mut comp_size = read_le_u32(bytes, pos + 20)? as u64;
        let mut uncomp_size = read_le_u32(bytes, pos + 24)? as u64;
        let name_len = read_le_u16(bytes, pos + 28)? as usize;
        let extra_len = read_le_u16(bytes, pos + 30)? as usize;
        let comment_len = read_le_u16(bytes, pos + 32)? as usize;
        let external_attr = read_le_u32(bytes, pos + 38)?;
        let mut local_off = read_le_u32(bytes, pos + 42)? as u64;

        let name_start = pos + 46;
        let name_end = name_start + name_len;
        let extra_end = name_end + extra_len;
        let next_pos = extra_end + comment_len;
        if next_pos > bytes.len() {
            return Err(ArchiveSecurityError::InvalidZip("目錄項目越界".into()));
        }

        let name = std::str::from_utf8(&bytes[name_start..name_end])
            .map_err(|_| ArchiveSecurityError::UnsafePath("非 UTF-8 檔名".into()))?
            .to_owned();

        // Parse ZIP64 extended information extra field if 0xFFFF_FFFF sentinels present
        if comp_size == 0xFFFF_FFFF || uncomp_size == 0xFFFF_FFFF || local_off == 0xFFFF_FFFF {
            let mut ep = name_end;
            while ep + 4 <= extra_end {
                let header_id = read_le_u16(bytes, ep)?;
                let data_size = read_le_u16(bytes, ep + 2)? as usize;
                let mut dp = ep + 4;
                let dend = (dp + data_size).min(extra_end);
                if header_id == 0x0001 {
                    if uncomp_size == 0xFFFF_FFFF && dp + 8 <= dend {
                        uncomp_size = read_le_u64(bytes, dp)?;
                        dp += 8;
                    }
                    if comp_size == 0xFFFF_FFFF && dp + 8 <= dend {
                        comp_size = read_le_u64(bytes, dp)?;
                        dp += 8;
                    }
                    if local_off == 0xFFFF_FFFF && dp + 8 <= dend {
                        local_off = read_le_u64(bytes, dp)?;
                    }
                    break;
                }
                ep = dend;
            }
        }
        pos = next_pos;

        // Security checks matching archive.py
        validate_entry_path(&name)?;
        if !seen_lower.insert(name.to_ascii_lowercase()) {
            return Err(ArchiveSecurityError::CaseCollision(name));
        }
        if flags & 1 != 0 {
            return Err(ArchiveSecurityError::ForbiddenEntryFlag(format!(
                "不允許加密項目: {name}"
            )));
        }
        // Check Unix symlink/special file mode (S_IFMT = 0o170000, S_IFREG = 0o100000)
        let host_os = version_made_by >> 8;
        let unix_mode = (external_attr >> 16) & 0o170000;
        if host_os == 3 && unix_mode != 0 && unix_mode != 0o100000 {
            return Err(ArchiveSecurityError::ForbiddenEntryFlag(format!(
                "拒絕非常規檔案或符號連結: {name}"
            )));
        }
        // Check Windows reparse point / symlink attribute (0x400)
        if external_attr & 0x0400 != 0 {
            return Err(ArchiveSecurityError::ForbiddenEntryFlag(format!(
                "拒絕 Windows 符號連結/重解析點: {name}"
            )));
        }
        if method != 0 && method != 8 {
            return Err(ArchiveSecurityError::ForbiddenEntryFlag(format!(
                "不支援的壓縮方法 ({method}): {name}"
            )));
        }

        // Locate local file header
        let lo = local_off as usize;
        if lo + 30 > bytes.len() || &bytes[lo..lo + 4] != b"PK\x03\x04" {
            return Err(ArchiveSecurityError::InvalidZip(format!(
                "本地標頭損毀: {name}"
            )));
        }
        let l_name_len = read_le_u16(bytes, lo + 26)? as usize;
        let l_extra_len = read_le_u16(bytes, lo + 28)? as usize;
        let data_start = lo + 30 + l_name_len + l_extra_len;
        let data_end = data_start
            .checked_add(comp_size as usize)
            .ok_or_else(|| ArchiveSecurityError::InvalidZip("壓縮大小溢位".into()))?;
        if data_end > bytes.len() {
            return Err(ArchiveSecurityError::InvalidZip(format!(
                "項目資料越界: {name}"
            )));
        }

        let remaining_budget = max_bytes.saturating_sub(cumulative_bytes);
        let entry_cap = if name == "esurmodel.json" {
            remaining_budget.min(MAX_INDEX_BYTES)
        } else {
            remaining_budget
        };
        let keep_json = name.ends_with(".json");
        let (actual_size, sha_hex, small_json_bytes) =
            stream_verify_entry(&bytes[data_start..data_end], method, entry_cap, keep_json)?;

        if uncomp_size != 0 && uncomp_size != actual_size {
            return Err(ArchiveSecurityError::InvalidZip(format!(
                "解壓長度與標頭不符 ({name}: header={uncomp_size}, actual={actual_size})"
            )));
        }

        cumulative_bytes = cumulative_bytes.saturating_add(actual_size);
        entries.insert(
            name.clone(),
            VerifiedZipEntry {
                name,
                unpacked_size: actual_size,
                sha256_hex: sha_hex,
                small_json_bytes,
            },
        );
    }

    // Verify root esurmodel.json index and 1:1 SHA-256 coverage
    let index_entry = entries
        .get("esurmodel.json")
        .ok_or_else(|| ArchiveSecurityError::InvalidIndex("缺少根目錄 esurmodel.json".into()))?;
    let index_bytes = index_entry
        .small_json_bytes
        .as_ref()
        .ok_or_else(|| ArchiveSecurityError::InvalidIndex("esurmodel.json 過大".into()))?;
    let index_json: serde_json::Value = serde_json::from_slice(index_bytes)
        .map_err(|e| ArchiveSecurityError::InvalidIndex(format!("JSON 格式錯誤: {e}")))?;
    let fmt = index_json
        .get("format")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    if fmt != "esurmodel_v1" {
        return Err(ArchiveSecurityError::InvalidIndex(format!(
            "不支援的交換格式版本: {fmt}"
        )));
    }
    let sha_map = index_json
        .get("sha256")
        .and_then(|v| v.as_object())
        .ok_or_else(|| ArchiveSecurityError::InvalidIndex("缺少 sha256 對應表".into()))?;

    let expected_files: HashSet<&str> = entries
        .keys()
        .filter(|k| k.as_str() != "esurmodel.json")
        .map(String::as_str)
        .collect();
    let indexed_files: HashSet<&str> = sha_map.keys().map(String::as_str).collect();
    if expected_files != indexed_files {
        return Err(ArchiveSecurityError::HashMismatch(
            "esurmodel.json 的檔案清單與壓縮內容不一致".into(),
        ));
    }
    for (fname, expected_val) in sha_map {
        let Some(expected_hex) = expected_val.as_str() else {
            return Err(ArchiveSecurityError::InvalidIndex(format!(
                "雜湊值非字串: {fname}"
            )));
        };
        let actual_hex = &entries[fname].sha256_hex;
        if !actual_hex.eq_ignore_ascii_case(expected_hex) {
            return Err(ArchiveSecurityError::HashMismatch(format!(
                "{fname}（預期 {expected_hex}，實際 {actual_hex}）"
            )));
        }
    }

    Ok(VerifiedArchiveContent {
        archive_sha256,
        total_unpacked_bytes: cumulative_bytes,
        entries,
    })
}
