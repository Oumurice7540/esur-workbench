//! Non-blocking Rayon parallel search, filter, sort, multi-selection, and deterministic
//! 1k / 10k / 100k / 1M synthetic (clean & dirty) dataset generators.

use crate::table::{ColumnData, DataTable};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SortDirection {
    Asc,
    Desc,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TableFilter {
    pub search: String,
    pub only_positive: Option<bool>,
    pub sort_col: Option<usize>,
    pub sort_dir: Option<SortDirection>,
}

#[derive(Clone, Debug)]
pub struct TableQueryResult {
    pub indices: Vec<usize>,
    pub elapsed_us: u64,
    pub cancelled: bool,
}

/// Coherent virtual-table state managing search, filter, sort, single + multi selection,
/// and cache reload invariants (prevents Codex Issues #1 and #2 by construction).
#[derive(Clone, Debug, Default)]
pub struct TableViewState {
    pub filter: TableFilter,
    pub filtered_indices: Vec<usize>,
    pub selected_row_id: Option<u64>,
    pub multi_selected_ids: BTreeSet<u64>,
    pub last_query_us: u64,
}

impl TableViewState {
    pub fn apply(&mut self, table: &DataTable) {
        self.apply_with_overlay(table, &BTreeMap::new());
    }

    pub fn apply_with_overlay(
        &mut self,
        table: &DataTable,
        overlay: &BTreeMap<(u64, usize), String>,
    ) {
        let res = query_table_with_overlay(table, overlay, &self.filter, None);
        self.filtered_indices = res.indices;
        self.last_query_us = res.elapsed_us;
        self.reconcile_selection(table);
    }

    pub fn reconcile_selection(&mut self, table: &DataTable) {
        if self.filtered_indices.is_empty() {
            self.selected_row_id = None;
            self.multi_selected_ids.clear();
            return;
        }
        // Keep only multi-selected IDs that still exist in the filtered set
        if !self.multi_selected_ids.is_empty() {
            let valid: BTreeSet<u64> = self
                .filtered_indices
                .iter()
                .map(|&idx| table.row_ids[idx])
                .collect();
            self.multi_selected_ids.retain(|id| valid.contains(id));
        }
        if let Some(sel_id) = self.selected_row_id {
            let still_present = self
                .filtered_indices
                .iter()
                .any(|&idx| table.row_ids[idx] == sel_id);
            if still_present {
                return;
            }
        }
        self.selected_row_id = self.filtered_indices.first().map(|&idx| table.row_ids[idx]);
    }

    pub fn selected_row_index(&self, table: &DataTable) -> Option<usize> {
        let id = self.selected_row_id?;
        self.filtered_indices
            .iter()
            .copied()
            .find(|&idx| table.row_ids[idx] == id)
    }

    pub fn toggle_sort(&mut self, table: &DataTable, col_idx: usize) {
        self.toggle_sort_with_overlay(table, &BTreeMap::new(), col_idx);
    }

    pub fn toggle_sort_with_overlay(
        &mut self,
        table: &DataTable,
        overlay: &BTreeMap<(u64, usize), String>,
        col_idx: usize,
    ) {
        if self.filter.sort_col == Some(col_idx) {
            self.filter.sort_dir = Some(match self.filter.sort_dir {
                Some(SortDirection::Asc) => SortDirection::Desc,
                _ => SortDirection::Asc,
            });
        } else {
            self.filter.sort_col = Some(col_idx);
            self.filter.sort_dir = Some(SortDirection::Asc);
        }
        self.apply_with_overlay(table, overlay);
    }
}

pub fn query_table(
    table: &DataTable,
    filter: &TableFilter,
    cancel: Option<&AtomicBool>,
) -> TableQueryResult {
    query_table_with_overlay(table, &BTreeMap::new(), filter, cancel)
}

#[inline]
fn overlay_cell_string(
    table: &DataTable,
    overlay: &BTreeMap<(u64, usize), String>,
    r: usize,
    c: usize,
) -> String {
    if !overlay.is_empty()
        && let Some(&rid) = table.row_ids.get(r)
        && let Some(val) = overlay.get(&(rid, c))
    {
        return val.clone();
    }
    table.cell_string(r, c)
}

#[inline]
fn overlay_cell_numeric(
    table: &DataTable,
    overlay: &BTreeMap<(u64, usize), String>,
    r: usize,
    c: usize,
) -> Option<f64> {
    if !overlay.is_empty()
        && let Some(&rid) = table.row_ids.get(r)
        && let Some(val) = overlay.get(&(rid, c))
    {
        return val.trim().parse::<f64>().ok().filter(|x| x.is_finite());
    }
    table.cell_numeric(r, c)
}

pub fn query_table_with_overlay(
    table: &DataTable,
    overlay: &BTreeMap<(u64, usize), String>,
    filter: &TableFilter,
    cancel: Option<&AtomicBool>,
) -> TableQueryResult {
    let started = Instant::now();
    let n = table.row_count();
    let needle = filter.search.trim().to_lowercase();
    let col_count = table.col_count();

    let pos_col = table
        .headers
        .iter()
        .position(|h| h.contains("判定") || h.eq_ignore_ascii_case("positive"));

    let mut indices: Vec<usize> = if needle.is_empty() && filter.only_positive.is_none() {
        (0..n).collect()
    } else if n >= 20_000 {
        (0..n)
            .into_par_iter()
            .filter(|&r| {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return false;
                }
                row_matches(
                    table,
                    overlay,
                    r,
                    col_count,
                    &needle,
                    pos_col,
                    filter.only_positive,
                )
            })
            .collect()
    } else {
        let mut out = Vec::with_capacity(n / 4);
        for r in 0..n {
            if r % 4096 == 0 && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return TableQueryResult {
                    indices: Vec::new(),
                    elapsed_us: started.elapsed().as_micros() as u64,
                    cancelled: true,
                };
            }
            if row_matches(
                table,
                overlay,
                r,
                col_count,
                &needle,
                pos_col,
                filter.only_positive,
            ) {
                out.push(r);
            }
        }
        out
    };

    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return TableQueryResult {
            indices: Vec::new(),
            elapsed_us: started.elapsed().as_micros() as u64,
            cancelled: true,
        };
    }

    if let Some(sort_col) = filter.sort_col
        && sort_col < col_count
    {
        let desc = filter.sort_dir == Some(SortDirection::Desc);
        let is_num = matches!(table.columns.get(sort_col), Some(ColumnData::Numeric(_)));
        let cmp = |&a: &usize, &b: &usize| {
            let ord = if is_num {
                let va =
                    overlay_cell_numeric(table, overlay, a, sort_col).unwrap_or(f64::NEG_INFINITY);
                let vb =
                    overlay_cell_numeric(table, overlay, b, sort_col).unwrap_or(f64::NEG_INFINITY);
                va.total_cmp(&vb)
            } else {
                overlay_cell_string(table, overlay, a, sort_col)
                    .cmp(&overlay_cell_string(table, overlay, b, sort_col))
            };
            let directed = if desc { ord.reverse() } else { ord };
            directed.then_with(|| table.row_ids[a].cmp(&table.row_ids[b]))
        };
        if indices.len() >= 20_000 {
            indices.par_sort_unstable_by(cmp);
        } else {
            indices.sort_by(cmp);
        }
    }

    TableQueryResult {
        indices,
        elapsed_us: started.elapsed().as_micros() as u64,
        cancelled: false,
    }
}

#[inline]
fn row_matches(
    table: &DataTable,
    overlay: &BTreeMap<(u64, usize), String>,
    r: usize,
    col_count: usize,
    needle: &str,
    pos_col: Option<usize>,
    only_positive: Option<bool>,
) -> bool {
    if let Some(want_pos) = only_positive
        && let Some(pc) = pos_col
    {
        let txt = overlay_cell_string(table, overlay, r, pc);
        let is_pos = txt.contains("陽性") || txt == "1" || txt.eq_ignore_ascii_case("true");
        if is_pos != want_pos {
            return false;
        }
    }
    if needle.is_empty() {
        return true;
    }
    if table.row_ids[r].to_string().contains(needle) {
        return true;
    }
    for c in 0..col_count {
        if overlay_cell_string(table, overlay, r, c)
            .to_lowercase()
            .contains(needle)
        {
            return true;
        }
    }
    false
}

/// Deterministic SplitMix64 matching `prototypes/core/src/stress.rs` exactly so Seed=20261213
/// with 10,000 rows reproduces the exact 1,227 `"闌尾"` match count!
struct SplitMix64(u64);
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_range_u32(&mut self, min: u32, max_inclusive: u32) -> u32 {
        let span = (max_inclusive - min + 1) as u64;
        min + (self.next_u64() % span) as u32
    }
}

const SIM_DIAGNOSES: [&str; 8] = [
    "K35.80 模擬闌尾評估",
    "S06.0X 模擬頭部觀察",
    "K80.00 模擬膽道評估",
    "I21.9 模擬胸痛分流",
    "S72.00 模擬骨科評估",
    "Z00.00 模擬一般追蹤",
    "R10.9 模擬腹痛觀察",
    "J18.9 模擬呼吸評估",
];
const SIM_GROUPS: [&str; 4] = ["外科評估", "急診檢傷", "影像優先", "一般觀察"];

/// Generates clean deterministic artificial tabular data (1k / 10k / 100k / 1M rows) with
/// memory guard protection (never exceeds 1,500,000 rows).
pub fn generate_synthetic_table(count: usize, seed: u64) -> DataTable {
    let started = Instant::now();
    let safe_count = count.min(1_500_000);
    let mut rng = SplitMix64::new(seed ^ 0x5441_424c_4531);

    let mut case_codes = Vec::with_capacity(safe_count);
    let mut ages = Vec::with_capacity(safe_count);
    let mut triages = Vec::with_capacity(safe_count);
    let mut wbcs = Vec::with_capacity(safe_count);
    let mut diags = Vec::with_capacity(safe_count);
    let mut groups = Vec::with_capacity(safe_count);
    let mut scores = Vec::with_capacity(safe_count);
    let mut labels = Vec::with_capacity(safe_count);

    for i in 0..safe_count {
        let idx = (i + 1) as u32;
        case_codes.push(format!("SIM-{idx:05}"));
        let age = rng.next_range_u32(18, 92) as f64;
        let triage = rng.next_range_u32(1, 5) as u8;
        let wbc = if rng.next_range_u32(0, 99) < 16 {
            None
        } else {
            let raw = 3.2 + rng.next_f64() * 23.8;
            Some((raw * 10.0).round() / 10.0)
        };
        let dx_idx = rng.next_range_u32(0, (SIM_DIAGNOSES.len() - 1) as u32) as usize;
        let grp_idx = rng.next_range_u32(0, (SIM_GROUPS.len() - 1) as u32) as usize;
        let base = rng.next_f64();
        let triage_boost = (5 - triage) as f64 * 0.08;
        let wbc_boost = wbc
            .map(|v| ((v - 8.0) / 30.0).clamp(-0.1, 0.25))
            .unwrap_or(0.0);
        let score = (((base * 0.72 + triage_boost + wbc_boost).clamp(0.0001, 0.9999))
            * 1_000_000.0)
            .round()
            / 1_000_000.0;
        ages.push(Some(age));
        triages.push(Some(triage as f64));
        wbcs.push(wbc);
        diags.push(SIM_DIAGNOSES[dx_idx].to_owned());
        groups.push(SIM_GROUPS[grp_idx].to_owned());
        scores.push(Some(score));
        labels.push(if score >= 0.55 {
            "陽性".to_owned()
        } else {
            "陰性".to_owned()
        });
    }

    let headers = vec![
        "模擬代號".into(),
        "年齡".into(),
        "檢傷".into(),
        "WBC".into(),
        "模擬診斷碼".into(),
        "分組".into(),
        "模擬分數".into(),
        "模擬判定".into(),
    ];
    let missing_wbc = wbcs.iter().filter(|v| v.is_none()).count();
    let schemas = vec![
        crate::table::ColumnSchema {
            name: "模擬代號".into(),
            kind: crate::table::ColumnKind::Text,
            missing_count: 0,
            unique_sample_count: safe_count.min(128),
            min_value: None,
            max_value: None,
        },
        crate::table::ColumnSchema {
            name: "年齡".into(),
            kind: crate::table::ColumnKind::Numeric,
            missing_count: 0,
            unique_sample_count: 75,
            min_value: Some(18.0),
            max_value: Some(92.0),
        },
        crate::table::ColumnSchema {
            name: "檢傷".into(),
            kind: crate::table::ColumnKind::Numeric,
            missing_count: 0,
            unique_sample_count: 5,
            min_value: Some(1.0),
            max_value: Some(5.0),
        },
        crate::table::ColumnSchema {
            name: "WBC".into(),
            kind: crate::table::ColumnKind::Numeric,
            missing_count: missing_wbc,
            unique_sample_count: 128,
            min_value: Some(3.2),
            max_value: Some(27.0),
        },
        crate::table::ColumnSchema {
            name: "模擬診斷碼".into(),
            kind: crate::table::ColumnKind::Categorical,
            missing_count: 0,
            unique_sample_count: SIM_DIAGNOSES.len(),
            min_value: None,
            max_value: None,
        },
        crate::table::ColumnSchema {
            name: "分組".into(),
            kind: crate::table::ColumnKind::Categorical,
            missing_count: 0,
            unique_sample_count: SIM_GROUPS.len(),
            min_value: None,
            max_value: None,
        },
        crate::table::ColumnSchema {
            name: "模擬分數".into(),
            kind: crate::table::ColumnKind::Numeric,
            missing_count: 0,
            unique_sample_count: 128,
            min_value: Some(0.0001),
            max_value: Some(0.9999),
        },
        crate::table::ColumnSchema {
            name: "模擬判定".into(),
            kind: crate::table::ColumnKind::Categorical,
            missing_count: 0,
            unique_sample_count: 2,
            min_value: None,
            max_value: None,
        },
    ];
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let source_label = format!("人工模擬資料（{} 列 · 種子 {}）", safe_count, seed);
    let anomalies = if missing_wbc > 0 {
        vec![crate::table::ColumnAnomaly {
            column: "WBC".into(),
            missing_count: missing_wbc,
            nan_or_inf_count: 0,
            invalid_numeric_count: 0,
            sample_issue: Some("模擬未檢驗缺值（保留缺失不補 0）".into()),
        }]
    } else {
        Vec::new()
    };

    DataTable {
        source_label: source_label.clone(),
        headers,
        schemas,
        columns: vec![
            ColumnData::Text(case_codes),
            ColumnData::Numeric(ages),
            ColumnData::Numeric(triages),
            ColumnData::Numeric(wbcs),
            ColumnData::Text(diags),
            ColumnData::Text(groups),
            ColumnData::Numeric(scores),
            ColumnData::Text(labels),
        ],
        row_ids: (1..=(safe_count as u64)).collect(),
        edits: Default::default(),
        diagnostics: crate::table::DatasetDiagnostics {
            row_count: safe_count,
            col_count: 8,
            total_missing_cells: missing_wbc,
            nan_or_inf_cells: 0,
            malformed_cells: 0,
            anomalies,
            load_elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
            source_label,
        },
    }
}

/// Generates an intentionally dirty synthetic dataset with missing strings, NaN, Inf,
/// malformed numeric strings, dates, and CJK UTF-8 columns to test validation & anomaly reporting.
pub fn generate_dirty_synthetic_table(count: usize) -> DataTable {
    let headers = vec![
        "人工編號".into(),
        "年齡".into(),
        "白血球_WBC".into(),
        "就診日期".into(),
        "主診斷說明".into(),
    ];
    let mut c0 = Vec::with_capacity(count);
    let mut c1 = Vec::with_capacity(count);
    let mut c2 = Vec::with_capacity(count);
    let mut c3 = Vec::with_capacity(count);
    let mut c4 = Vec::with_capacity(count);
    for i in 0..count {
        c0.push(format!("DIRTY-{:05}", i + 1));
        c1.push(match i % 17 {
            0 => String::new(),
            1 => "NaN".into(),
            2 => "未知年齡".into(),
            _ => format!("{}", 20 + (i % 65)),
        });
        c2.push(match i % 13 {
            0 => String::new(),
            1 => "Inf".into(),
            2 => "N/A".into(),
            3 => "0".into(), // valid zero must remain 0, NOT missing!
            _ => format!("{:.1}", 4.5 + (i % 20) as f64 * 0.7),
        });
        c3.push(format!("2026-{:02}-{:02}", (i % 12) + 1, (i % 28) + 1));
        c4.push(SIM_DIAGNOSES[i % SIM_DIAGNOSES.len()].to_owned());
    }
    DataTable::from_raw_columns(
        format!("人工異常格式測試資料（{count} 列）"),
        headers,
        vec![c0, c1, c2, c3, c4],
        0.5,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv_loader::{CsvLoadOptions, export_csv, load_csv_file};
    use esur_core::{GOLDEN_10K_CJK_MATCHES, GOLDEN_SEED};

    #[test]
    fn synthetic_10k_matches_golden_cjk_1227_and_preserves_stable_ids() {
        let table = generate_synthetic_table(10_000, GOLDEN_SEED);
        assert_eq!(table.row_count(), 10_000);
        let mut st = TableViewState::default();
        st.filter.search = "闌尾".into();
        st.apply(&table);
        assert_eq!(st.filtered_indices.len(), GOLDEN_10K_CJK_MATCHES);

        // Sort descending by score -> stable row_ids stay bound to exact rows
        st.toggle_sort(&table, 6);
        st.toggle_sort(&table, 6);
        let first_idx = st.filtered_indices[0];
        let first_id = table.row_ids[first_idx];
        assert_eq!(
            table.cell_string(first_idx, 0),
            format!("SIM-{first_id:05}")
        );

        // Non-existent search clears selection completely
        st.filter.search = "NO_SUCH_123456789".into();
        st.apply(&table);
        assert!(st.filtered_indices.is_empty());
        assert!(st.selected_row_id.is_none());
    }

    #[test]
    fn dirty_data_detects_missing_nan_inf_and_malformed_while_preserving_valid_zero() {
        let dirty = generate_dirty_synthetic_table(200);
        assert_eq!(dirty.row_count(), 200);
        assert!(dirty.diagnostics.total_missing_cells > 0);
        assert!(dirty.diagnostics.nan_or_inf_cells > 0);
        assert!(dirty.diagnostics.malformed_cells > 0);
        // Row index 3 has WBC = "0" -> MUST parse as Some(0.0), NOT None!
        assert_eq!(dirty.cell_numeric(3, 2), Some(0.0));
    }

    #[test]
    fn csv_roundtrip_with_cjk_filename_and_spaces_preserves_edits() {
        let mut table = generate_synthetic_table(50, GOLDEN_SEED);
        assert!(table.set_cell_edit(2, 4, "自訂繁中備註,含逗號".into()));
        let dir = std::env::temp_dir().join(format!("esur 測試 目錄 {}", std::process::id()));
        let file = dir.join("人工資料 匯出.csv");
        let n = export_csv(&table, Some(&[2, 5, 8]), &file).unwrap();
        assert_eq!(n, 3);
        let reloaded = load_csv_file(&file, &CsvLoadOptions::default(), None, |_, _| {}).unwrap();
        assert_eq!(reloaded.row_count(), 3);
        assert_eq!(reloaded.cell_string(0, 4), "自訂繁中備註,含逗號");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scale_benchmark_1k_10k_100k_1m() {
        for &n in &[1_000usize, 10_000, 100_000, 1_000_000] {
            let t0 = Instant::now();
            let tbl = generate_synthetic_table(n, GOLDEN_SEED);
            let gen_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let q = query_table(
                &tbl,
                &TableFilter {
                    search: "闌尾".into(),
                    only_positive: None,
                    sort_col: Some(6),
                    sort_dir: Some(SortDirection::Desc),
                },
                None,
            );
            assert!(!q.cancelled);
            assert!(q.indices.len() > n / 12);
            println!(
                "DATA_BENCH rows={} gen_ms={:.1} search_sort_ms={:.2} matched={}",
                n,
                gen_ms,
                q.elapsed_us as f64 / 1000.0,
                q.indices.len()
            );
        }
    }
}
