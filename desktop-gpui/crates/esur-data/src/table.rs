//! Columnar tabular data model with stable row IDs, missing/NaN/Inf/datetime/type diagnostics,
//! and copy-on-write cell edits so sorting and filtering never misalign prediction rows.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ColumnKind {
    Numeric,
    Categorical,
    DateTime,
    Text,
}

impl ColumnKind {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Numeric => "數值",
            Self::Categorical => "類別",
            Self::DateTime => "日期時間",
            Self::Text => "文字",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColumnAnomaly {
    pub column: String,
    pub missing_count: usize,
    pub nan_or_inf_count: usize,
    pub invalid_numeric_count: usize,
    pub sample_issue: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColumnSchema {
    pub name: String,
    pub kind: ColumnKind,
    pub missing_count: usize,
    pub unique_sample_count: usize,
    pub min_value: Option<f64>,
    pub max_value: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetDiagnostics {
    pub row_count: usize,
    pub col_count: usize,
    pub total_missing_cells: usize,
    pub nan_or_inf_cells: usize,
    pub malformed_cells: usize,
    pub anomalies: Vec<ColumnAnomaly>,
    pub load_elapsed_ms: f64,
    pub source_label: String,
}

#[derive(Clone, Debug)]
pub enum ColumnData {
    Numeric(Vec<Option<f64>>),
    Text(Vec<String>),
}

impl ColumnData {
    pub fn len(&self) -> usize {
        match self {
            Self::Numeric(v) => v.len(),
            Self::Text(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn display_cell(&self, row: usize) -> String {
        match self {
            Self::Numeric(v) => match v.get(row).copied().flatten() {
                Some(x) if x.is_finite() => {
                    if (x - x.round()).abs() < 1e-9 && x.abs() < 1e12 {
                        format!("{}", x.round() as i64)
                    } else {
                        format!("{x:.4}")
                            .trim_end_matches('0')
                            .trim_end_matches('.')
                            .to_owned()
                    }
                }
                _ => String::new(),
            },
            Self::Text(v) => v.get(row).cloned().unwrap_or_default(),
        }
    }

    pub fn numeric_cell(&self, row: usize) -> Option<f64> {
        match self {
            Self::Numeric(v) => v.get(row).copied().flatten().filter(|x| x.is_finite()),
            Self::Text(v) => v
                .get(row)
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|x| x.is_finite()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DataTable {
    pub source_label: String,
    pub headers: Vec<String>,
    pub schemas: Vec<ColumnSchema>,
    pub columns: Vec<ColumnData>,
    /// Stable 1-based row identifiers preserved across all sorts, filters, and exports.
    pub row_ids: Vec<u64>,
    /// Copy-on-write cell edits keyed by (stable_row_id, col_index).
    pub edits: BTreeMap<(u64, usize), String>,
    pub diagnostics: DatasetDiagnostics,
}

impl DataTable {
    pub fn row_count(&self) -> usize {
        self.row_ids.len()
    }

    pub fn col_count(&self) -> usize {
        self.headers.len()
    }

    pub fn cell_string(&self, row_idx: usize, col_idx: usize) -> String {
        if let Some(&rid) = self.row_ids.get(row_idx)
            && let Some(edited) = self.edits.get(&(rid, col_idx))
        {
            return edited.clone();
        }
        self.columns
            .get(col_idx)
            .map(|c| c.display_cell(row_idx))
            .unwrap_or_default()
    }

    pub fn cell_numeric(&self, row_idx: usize, col_idx: usize) -> Option<f64> {
        if let Some(&rid) = self.row_ids.get(row_idx)
            && let Some(edited) = self.edits.get(&(rid, col_idx))
        {
            return edited.trim().parse::<f64>().ok().filter(|x| x.is_finite());
        }
        self.columns
            .get(col_idx)
            .and_then(|c| c.numeric_cell(row_idx))
    }

    pub fn set_cell_edit(&mut self, row_idx: usize, col_idx: usize, value: String) -> bool {
        let Some(&rid) = self.row_ids.get(row_idx) else {
            return false;
        };
        if col_idx >= self.headers.len() {
            return false;
        }
        self.edits.insert((rid, col_idx), value);
        true
    }

    pub fn row_as_map(&self, row_idx: usize) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        for (c_idx, name) in self.headers.iter().enumerate() {
            map.insert(name.clone(), self.cell_string(row_idx, c_idx));
        }
        map
    }

    pub fn from_raw_columns(
        source_label: String,
        headers: Vec<String>,
        raw_cols: Vec<Vec<String>>,
        load_elapsed_ms: f64,
    ) -> Self {
        let row_count = raw_cols.first().map(Vec::len).unwrap_or(0);
        let col_count = headers.len();
        let row_ids: Vec<u64> = (1..=(row_count as u64)).collect();

        let mut schemas = Vec::with_capacity(col_count);
        let mut columns = Vec::with_capacity(col_count);
        let mut anomalies = Vec::new();
        let mut total_missing = 0usize;
        let mut total_nan_inf = 0usize;
        let mut total_malformed = 0usize;

        for (c_idx, raw) in raw_cols.into_iter().enumerate() {
            let name = headers
                .get(c_idx)
                .cloned()
                .unwrap_or_else(|| format!("col_{c_idx}"));

            let mut non_empty = 0usize;
            let mut numeric_ok = 0usize;
            let mut date_like = 0usize;
            let mut missing = 0usize;
            let mut nan_inf = 0usize;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut sample_uniques = std::collections::HashSet::new();

            for cell in &raw {
                let s = cell.trim();
                if s.is_empty() || s.eq_ignore_ascii_case("null") || s.eq_ignore_ascii_case("none")
                {
                    missing += 1;
                    continue;
                }
                non_empty += 1;
                if sample_uniques.len() < 128 {
                    sample_uniques.insert(s.to_owned());
                }
                if s.eq_ignore_ascii_case("nan")
                    || s.eq_ignore_ascii_case("inf")
                    || s.eq_ignore_ascii_case("-inf")
                    || s.eq_ignore_ascii_case("infinity")
                {
                    nan_inf += 1;
                    continue;
                }
                if let Ok(v) = s.parse::<f64>() {
                    if v.is_finite() {
                        numeric_ok += 1;
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    } else {
                        nan_inf += 1;
                    }
                } else if looks_like_datetime(s) {
                    date_like += 1;
                }
            }

            let is_numeric_col = non_empty > 0 && (numeric_ok as f64 / non_empty as f64) >= 0.85;
            let is_date_col =
                !is_numeric_col && non_empty > 0 && (date_like as f64 / non_empty as f64) >= 0.85;

            let kind = if is_numeric_col {
                ColumnKind::Numeric
            } else if is_date_col {
                ColumnKind::DateTime
            } else if sample_uniques.len() <= 24 && non_empty > 0 {
                ColumnKind::Categorical
            } else {
                ColumnKind::Text
            };

            let mut invalid_num = 0usize;
            let mut sample_issue = None;
            let col_data = if is_numeric_col {
                let mut vals = Vec::with_capacity(row_count);
                for (r_idx, cell) in raw.iter().enumerate() {
                    let s = cell.trim();
                    if s.is_empty()
                        || s.eq_ignore_ascii_case("null")
                        || s.eq_ignore_ascii_case("none")
                    {
                        vals.push(None);
                    } else if let Ok(v) = s.parse::<f64>() {
                        if v.is_finite() {
                            vals.push(Some(v));
                        } else {
                            vals.push(None);
                            if sample_issue.is_none() {
                                sample_issue =
                                    Some(format!("第 {} 列含非有限數值 '{}'", r_idx + 1, s));
                            }
                        }
                    } else {
                        vals.push(None);
                        invalid_num += 1;
                        if sample_issue.is_none() {
                            sample_issue =
                                Some(format!("第 {} 列無法解析為數值 '{}'", r_idx + 1, s));
                        }
                    }
                }
                ColumnData::Numeric(vals)
            } else {
                ColumnData::Text(raw)
            };

            total_missing += missing;
            total_nan_inf += nan_inf;
            total_malformed += invalid_num;

            if missing > 0 || nan_inf > 0 || invalid_num > 0 {
                anomalies.push(ColumnAnomaly {
                    column: name.clone(),
                    missing_count: missing,
                    nan_or_inf_count: nan_inf,
                    invalid_numeric_count: invalid_num,
                    sample_issue,
                });
            }

            schemas.push(ColumnSchema {
                name,
                kind,
                missing_count: missing,
                unique_sample_count: sample_uniques.len(),
                min_value: if min_v.is_finite() { Some(min_v) } else { None },
                max_value: if max_v.is_finite() { Some(max_v) } else { None },
            });
            columns.push(col_data);
        }

        let diagnostics = DatasetDiagnostics {
            row_count,
            col_count,
            total_missing_cells: total_missing,
            nan_or_inf_cells: total_nan_inf,
            malformed_cells: total_malformed,
            anomalies,
            load_elapsed_ms: (load_elapsed_ms * 100.0).round() / 100.0,
            source_label: source_label.clone(),
        };

        Self {
            source_label,
            headers,
            schemas,
            columns,
            row_ids,
            edits: BTreeMap::new(),
            diagnostics,
        }
    }
}

fn looks_like_datetime(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 8 || b.len() > 32 {
        return false;
    }
    let has_sep = (b.contains(&b'-') || b.contains(&b'/')) && b[0].is_ascii_digit();
    let digits = b.iter().filter(|c| c.is_ascii_digit()).count();
    has_sep && digits >= 6
}
