//! Single source of truth for dataset lifecycle, copy-on-write cell edits,
//! StableRowId selection, undo/redo, revision tracking, and managed snapshots.
//!
//! Guarantees:
//! - Editing a cell NEVER clones the underlying columnar `DataTable` (`Arc<DataTable>`).
//! - Sorting, searching, and filtering always read through the dirty-cell overlay and
//!   preserve exact `StableRowId` bindings (NEVER confusing visual indices for raw rows).
//! - Single-row and batch predictions always receive the exact edited cell values along with
//!   `(dataset_id, dataset_revision, stable_row_id)` so stale async responses can be discarded.
//! - Dirty state tracks unsaved cell edits & column mappings for Save / Save As / Discard / Undo / Redo.

use crate::{
    csv_loader::export_csv_with_overlay,
    query::{SortDirection, TableViewState},
    table::{ColumnSchema, DataTable, DatasetDiagnostics},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

static NEXT_DATASET_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DatasetSourceKind {
    FileCsv,
    FileXlsx,
    SyntheticSample,
    SyntheticBenchmark,
}

impl DatasetSourceKind {
    pub fn is_synthetic(self) -> bool {
        matches!(self, Self::SyntheticSample | Self::SyntheticBenchmark)
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::FileCsv => "本機 CSV",
            Self::FileXlsx => "本機 Excel",
            Self::SyntheticSample => "人工範例資料",
            Self::SyntheticBenchmark => "人工壓力資料",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetSourceMetadata {
    pub label: String,
    pub path: Option<PathBuf>,
    pub kind: DatasetSourceKind,
    pub loaded_epoch_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellEditOp {
    pub stable_row_id: u64,
    pub col_idx: usize,
    /// Previous overlay entry (`None` means cell came from immutable `original_table`).
    pub prev_overlay: Option<String>,
    /// New overlay entry (`None` reverts to `original_table`).
    pub next_overlay: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetValidationState {
    pub total_missing_cells: usize,
    pub nan_or_inf_cells: usize,
    pub malformed_cells: usize,
    pub edited_cell_count: usize,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetPredictionSnapshot {
    pub dataset_id: String,
    pub dataset_revision: u64,
    pub model_id: String,
    pub model_version: String,
    pub total_rows: usize,
    pub positive_count: usize,
    pub negative_count: usize,
    pub timestamp_epoch_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetExportSnapshot {
    pub dataset_id: String,
    pub dataset_revision: u64,
    pub destination: PathBuf,
    pub row_count: usize,
    pub timestamp_epoch_ms: u64,
}

#[derive(Clone, Debug)]
pub struct ManagedBatchSnapshot {
    pub csv_path: PathBuf,
    pub temporary: bool,
    pub dataset_id: String,
    pub dataset_revision: u64,
    pub stable_row_ids: Vec<u64>,
    pub filename: String,
    pub synthetic: bool,
}

fn epoch_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Clone, Debug)]
pub struct DatasetStore {
    pub dataset_id: String,
    pub revision: u64,
    pub saved_revision: u64,
    pub source: DatasetSourceMetadata,
    /// Immutable columnar backing buffer. Never cloned on cell edit!
    pub original_table: Arc<DataTable>,
    /// Optional model feature name -> dataset column name mapping.
    pub column_mapping: BTreeMap<String, String>,
    saved_column_mapping: BTreeMap<String, String>,
    /// Copy-on-write dirty cell overlay keyed by `(stable_row_id, col_idx)`.
    pub edited_values: BTreeMap<(u64, usize), String>,
    saved_edits: BTreeMap<(u64, usize), String>,
    undo_stack: Vec<CellEditOp>,
    redo_stack: Vec<CellEditOp>,
    pub view: TableViewState,
    pub validation: DatasetValidationState,
    pub prediction_snapshot: Option<DatasetPredictionSnapshot>,
    pub export_snapshot: Option<DatasetExportSnapshot>,
}

impl DatasetStore {
    pub fn from_table(table: DataTable, path: Option<PathBuf>, kind: DatasetSourceKind) -> Self {
        let seq = NEXT_DATASET_SEQ.fetch_add(1, Ordering::Relaxed);
        let now = epoch_ms_now();
        let dataset_id = format!("ds-{now}-{seq}");
        let label = table.source_label.clone();
        let validation = DatasetValidationState {
            total_missing_cells: table.diagnostics.total_missing_cells,
            nan_or_inf_cells: table.diagnostics.nan_or_inf_cells,
            malformed_cells: table.diagnostics.malformed_cells,
            edited_cell_count: 0,
            warnings: Vec::new(),
        };
        let table = Arc::new(table);
        let mut view = TableViewState::default();
        view.apply(&table);

        Self {
            dataset_id,
            revision: 1,
            saved_revision: 1,
            source: DatasetSourceMetadata {
                label,
                path,
                kind,
                loaded_epoch_ms: now,
            },
            original_table: table,
            column_mapping: BTreeMap::new(),
            saved_column_mapping: BTreeMap::new(),
            edited_values: BTreeMap::new(),
            saved_edits: BTreeMap::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            view,
            validation,
            prediction_snapshot: None,
            export_snapshot: None,
        }
    }

    pub fn headers(&self) -> &[String] {
        &self.original_table.headers
    }

    pub fn schemas(&self) -> &[ColumnSchema] {
        &self.original_table.schemas
    }

    pub fn diagnostics(&self) -> &DatasetDiagnostics {
        &self.original_table.diagnostics
    }

    pub fn row_count(&self) -> usize {
        self.original_table.row_count()
    }

    pub fn col_count(&self) -> usize {
        self.original_table.col_count()
    }

    pub fn is_dirty(&self) -> bool {
        self.edited_values != self.saved_edits || self.column_mapping != self.saved_column_mapping
    }

    pub fn edited_cell_count(&self) -> usize {
        self.edited_values.len()
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn selected_stable_row_id(&self) -> Option<u64> {
        self.view.selected_row_id
    }

    pub fn multi_selected_ids(&self) -> &BTreeSet<u64> {
        &self.view.multi_selected_ids
    }

    pub fn filtered_indices(&self) -> &[usize] {
        &self.view.filtered_indices
    }

    /// Resolves a `StableRowId` to its backing index in `original_table` without ever confusing
    /// visual sorted/filtered position for underlying row storage.
    pub fn row_index_by_stable_id(&self, stable_row_id: u64) -> Option<usize> {
        if stable_row_id >= 1 {
            let guess = (stable_row_id - 1) as usize;
            if self.original_table.row_ids.get(guess).copied() == Some(stable_row_id) {
                return Some(guess);
            }
        }
        self.original_table
            .row_ids
            .iter()
            .position(|&rid| rid == stable_row_id)
    }

    pub fn stable_row_id_at(&self, backing_row_idx: usize) -> Option<u64> {
        self.original_table.row_ids.get(backing_row_idx).copied()
    }

    /// Reads cell text through the copy-on-write dirty overlay.
    pub fn cell_string(&self, backing_row_idx: usize, col_idx: usize) -> String {
        if let Some(rid) = self.stable_row_id_at(backing_row_idx)
            && let Some(val) = self.edited_values.get(&(rid, col_idx))
        {
            return val.clone();
        }
        self.original_table.cell_string(backing_row_idx, col_idx)
    }

    pub fn cell_string_by_stable_id(&self, stable_row_id: u64, col_idx: usize) -> Option<String> {
        let idx = self.row_index_by_stable_id(stable_row_id)?;
        Some(self.cell_string(idx, col_idx))
    }

    pub fn cell_numeric(&self, backing_row_idx: usize, col_idx: usize) -> Option<f64> {
        if let Some(rid) = self.stable_row_id_at(backing_row_idx)
            && let Some(val) = self.edited_values.get(&(rid, col_idx))
        {
            return val.trim().parse::<f64>().ok().filter(|x| x.is_finite());
        }
        self.original_table.cell_numeric(backing_row_idx, col_idx)
    }

    pub fn is_cell_edited(&self, stable_row_id: u64, col_idx: usize) -> bool {
        self.edited_values.contains_key(&(stable_row_id, col_idx))
    }

    /// Edits a cell by `StableRowId` and column index without cloning `original_table`.
    /// Increments `revision`, records undo history, and re-applies active sort/filter if needed.
    pub fn edit_cell_by_stable_id(
        &mut self,
        stable_row_id: u64,
        col_idx: usize,
        new_value: String,
    ) -> Result<bool, String> {
        let Some(row_idx) = self.row_index_by_stable_id(stable_row_id) else {
            return Err(format!("找不到資料列 #{stable_row_id}"));
        };
        if col_idx >= self.col_count() {
            return Err(format!("欄位索引 {col_idx} 超出範圍"));
        }
        let original = self.original_table.cell_string(row_idx, col_idx);
        let prev_overlay = self.edited_values.get(&(stable_row_id, col_idx)).cloned();
        let current = prev_overlay.as_deref().unwrap_or(&original);
        if current == new_value {
            return Ok(false);
        }

        let next_overlay = if new_value == original {
            self.edited_values.remove(&(stable_row_id, col_idx));
            None
        } else {
            self.edited_values
                .insert((stable_row_id, col_idx), new_value.clone());
            Some(new_value)
        };

        self.undo_stack.push(CellEditOp {
            stable_row_id,
            col_idx,
            prev_overlay,
            next_overlay,
        });
        if self.undo_stack.len() > 2000 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        self.bump_revision_after_edit(col_idx);
        Ok(true)
    }

    pub fn edit_cell_by_column_name(
        &mut self,
        stable_row_id: u64,
        column_name: &str,
        new_value: String,
    ) -> Result<bool, String> {
        let Some(col_idx) = self
            .original_table
            .headers
            .iter()
            .position(|h| h == column_name)
        else {
            return Err(format!("資料表缺少欄位：{column_name}"));
        };
        self.edit_cell_by_stable_id(stable_row_id, col_idx, new_value)
    }

    pub fn undo(&mut self) -> Option<CellEditOp> {
        let op = self.undo_stack.pop()?;
        match &op.prev_overlay {
            Some(v) => {
                self.edited_values
                    .insert((op.stable_row_id, op.col_idx), v.clone());
            }
            None => {
                self.edited_values.remove(&(op.stable_row_id, op.col_idx));
            }
        }
        self.redo_stack.push(op.clone());
        self.bump_revision_after_edit(op.col_idx);
        Some(op)
    }

    pub fn redo(&mut self) -> Option<CellEditOp> {
        let op = self.redo_stack.pop()?;
        match &op.next_overlay {
            Some(v) => {
                self.edited_values
                    .insert((op.stable_row_id, op.col_idx), v.clone());
            }
            None => {
                self.edited_values.remove(&(op.stable_row_id, op.col_idx));
            }
        }
        self.undo_stack.push(op.clone());
        self.bump_revision_after_edit(op.col_idx);
        Some(op)
    }

    pub fn set_column_mapping(&mut self, feature_name: String, dataset_col: Option<String>) {
        match dataset_col {
            Some(col) if !col.trim().is_empty() => {
                self.column_mapping.insert(feature_name, col);
            }
            _ => {
                self.column_mapping.remove(&feature_name);
            }
        }
        self.revision = self.revision.saturating_add(1);
    }

    /// Reverts all unsaved edits back to the last saved state (or original load).
    pub fn discard_unsaved_changes(&mut self) {
        self.edited_values = self.saved_edits.clone();
        self.column_mapping = self.saved_column_mapping.clone();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.revision = self.revision.saturating_add(1);
        self.validation.edited_cell_count = self.edited_values.len();
        self.apply_view();
    }

    fn bump_revision_after_edit(&mut self, edited_col_idx: usize) {
        self.revision = self.revision.saturating_add(1);
        self.validation.edited_cell_count = self.edited_values.len();
        // Re-apply sort/filter when filter is active or the edited column is the active sort column
        let needs_requery = !self.view.filter.search.trim().is_empty()
            || self.view.filter.only_positive.is_some()
            || self.view.filter.sort_col == Some(edited_col_idx);
        if needs_requery {
            self.apply_view();
        }
    }

    pub fn apply_view(&mut self) {
        self.view
            .apply_with_overlay(&self.original_table, &self.edited_values);
    }

    pub fn set_search(&mut self, search: String) {
        self.view.filter.search = search;
        self.apply_view();
    }

    pub fn set_only_positive(&mut self, only_positive: Option<bool>) {
        self.view.filter.only_positive = only_positive;
        self.apply_view();
    }

    pub fn toggle_sort(&mut self, col_idx: usize) {
        self.view
            .toggle_sort_with_overlay(&self.original_table, &self.edited_values, col_idx);
    }

    pub fn set_sort(&mut self, col_idx: Option<usize>, dir: Option<SortDirection>) {
        self.view.filter.sort_col = col_idx;
        self.view.filter.sort_dir = dir;
        self.apply_view();
    }

    pub fn select_stable_row(&mut self, stable_row_id: Option<u64>) -> bool {
        match stable_row_id {
            None => {
                self.view.selected_row_id = None;
                true
            }
            Some(rid) => {
                if self.row_index_by_stable_id(rid).is_some() {
                    self.view.selected_row_id = Some(rid);
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn toggle_multi_select(&mut self, stable_row_id: u64) {
        if self.view.multi_selected_ids.contains(&stable_row_id) {
            self.view.multi_selected_ids.remove(&stable_row_id);
        } else if self.row_index_by_stable_id(stable_row_id).is_some() {
            self.view.multi_selected_ids.insert(stable_row_id);
        }
    }

    pub fn clear_selection(&mut self) {
        self.view.selected_row_id = None;
        self.view.multi_selected_ids.clear();
    }

    /// Returns the complete edited feature map for a specific `StableRowId`,
    /// applying any user `column_mapping` aliases.
    pub fn row_as_map_by_stable_id(&self, stable_row_id: u64) -> Option<BTreeMap<String, String>> {
        let row_idx = self.row_index_by_stable_id(stable_row_id)?;
        let mut map = BTreeMap::new();
        for (c_idx, name) in self.original_table.headers.iter().enumerate() {
            map.insert(name.clone(), self.cell_string(row_idx, c_idx));
        }
        // Apply column_mapping: feature_name -> source_column_name
        for (feature_name, src_col) in &self.column_mapping {
            if let Some(val) = map.get(src_col).cloned() {
                map.insert(feature_name.clone(), val);
            }
        }
        Some(map)
    }

    /// Returns the currently selected row's `(stable_row_id, edited_field_map)`.
    pub fn selected_row_map(&self) -> Option<(u64, BTreeMap<String, String>)> {
        let rid = self.selected_stable_row_id()?;
        let map = self.row_as_map_by_stable_id(rid)?;
        Some((rid, map))
    }

    /// Saves the dataset (including all copy-on-write edits) to `destination` and marks
    /// the current revision as saved.
    pub fn save_as_csv(
        &mut self,
        destination: &Path,
        filtered_only: bool,
    ) -> Result<usize, String> {
        let slice = if filtered_only {
            Some(self.view.filtered_indices.as_slice())
        } else {
            None
        };
        let n = export_csv_with_overlay(
            &self.original_table,
            &self.edited_values,
            slice,
            destination,
            true,
        )?;
        if !filtered_only {
            self.saved_edits = self.edited_values.clone();
            self.saved_column_mapping = self.column_mapping.clone();
            self.saved_revision = self.revision;
            self.source.path = Some(destination.to_path_buf());
            if let Some(name) = destination.file_name().and_then(|s| s.to_str()) {
                self.source.label = name.to_owned();
            }
        }
        self.export_snapshot = Some(DatasetExportSnapshot {
            dataset_id: self.dataset_id.clone(),
            dataset_revision: self.revision,
            destination: destination.to_path_buf(),
            row_count: n,
            timestamp_epoch_ms: epoch_ms_now(),
        });
        Ok(n)
    }

    /// Materializes a managed snapshot CSV inside `private_snapshot_dir` for Python batch inference
    /// whenever edits, active filters, or synthetic/unsaved datasets are present.
    /// Returns exact `stable_row_ids` matching row order 1:1.
    pub fn prepare_managed_batch_snapshot(
        &self,
        private_snapshot_dir: &Path,
        filtered_only: bool,
    ) -> Result<ManagedBatchSnapshot, String> {
        let backing_indices: Vec<usize> = if filtered_only {
            self.view.filtered_indices.clone()
        } else {
            (0..self.row_count()).collect()
        };
        if backing_indices.is_empty() {
            return Err("目前沒有可預測的資料列（篩選結果為 0 筆）。".into());
        }
        let stable_row_ids: Vec<u64> = backing_indices
            .iter()
            .map(|&idx| self.original_table.row_ids[idx])
            .collect();

        // Reuse the source CSV directly ONLY when: not dirty, not filtered, no column mapping,
        // and source file is a real existing CSV on disk.
        let can_reuse_source = !filtered_only
            && self.edited_values.is_empty()
            && self.column_mapping.is_empty()
            && matches!(
                self.source.kind,
                DatasetSourceKind::FileCsv | DatasetSourceKind::FileXlsx
            )
            && self.source.path.as_ref().is_some_and(|p| p.is_file());

        if can_reuse_source {
            let path = self.source.path.clone().unwrap();
            return Ok(ManagedBatchSnapshot {
                csv_path: path,
                temporary: false,
                dataset_id: self.dataset_id.clone(),
                dataset_revision: self.revision,
                stable_row_ids,
                filename: self.source.label.clone(),
                synthetic: self.source.kind.is_synthetic(),
            });
        }

        std::fs::create_dir_all(private_snapshot_dir)
            .map_err(|e| format!("無法建立工作區暫存快照目錄: {e}"))?;
        let snap_name = format!(
            "snapshot-{}-rev{}-{}.csv",
            self.dataset_id,
            self.revision,
            epoch_ms_now()
        );
        let snap_path = private_snapshot_dir.join(snap_name);
        export_csv_with_overlay(
            &self.original_table,
            &self.edited_values,
            Some(&backing_indices),
            &snap_path,
            true,
        )?;
        Ok(ManagedBatchSnapshot {
            csv_path: snap_path,
            temporary: true,
            dataset_id: self.dataset_id.clone(),
            dataset_revision: self.revision,
            stable_row_ids,
            filename: self.source.label.clone(),
            synthetic: self.source.kind.is_synthetic(),
        })
    }

    pub fn record_prediction_snapshot(
        &mut self,
        model_id: String,
        model_version: String,
        total_rows: usize,
        positive_count: usize,
        negative_count: usize,
    ) {
        self.prediction_snapshot = Some(DatasetPredictionSnapshot {
            dataset_id: self.dataset_id.clone(),
            dataset_revision: self.revision,
            model_id,
            model_version,
            total_rows,
            positive_count,
            negative_count,
            timestamp_epoch_ms: epoch_ms_now(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        csv_loader::{CsvLoadOptions, load_csv_file},
        query::generate_synthetic_table,
    };

    #[test]
    fn edit_sort_filter_undo_redo_preserves_stable_row_id_and_dirty_state() {
        let table = generate_synthetic_table(200, 20261213);
        let original_ptr = Arc::as_ptr(&Arc::new(table.clone()));
        let _ = original_ptr;
        let mut store = DatasetStore::from_table(table, None, DatasetSourceKind::SyntheticSample);
        let backing_ptr_before = Arc::as_ptr(&store.original_table);

        assert!(!store.is_dirty());
        assert!(store.select_stable_row(Some(80)));
        assert_eq!(store.selected_stable_row_id(), Some(80));

        // Edit row #80's age (col 1) and WBC (col 3) without cloning original_table!
        let changed = store.edit_cell_by_stable_id(80, 3, "29.5".into()).unwrap();
        assert!(changed);
        assert_eq!(
            Arc::as_ptr(&store.original_table),
            backing_ptr_before,
            "edit MUST NOT clone underlying columnar DataTable"
        );
        assert!(store.is_dirty());
        assert_eq!(store.revision, 2);

        // Verify row map by StableRowId contains the edited WBC
        let map = store.row_as_map_by_stable_id(80).unwrap();
        assert_eq!(map.get("WBC").map(String::as_str), Some("29.5"));

        // Re-sort descending by WBC (col 3) -> row #80 should now move near the top visually,
        // yet StableRowId remains 80 and still resolves to the exact edited row!
        store.set_sort(Some(3), Some(SortDirection::Desc));
        assert_eq!(store.selected_stable_row_id(), Some(80));
        let top_backing_idx = store.filtered_indices()[0];
        assert_eq!(store.stable_row_id_at(top_backing_idx), Some(80));
        assert_eq!(store.cell_string(top_backing_idx, 3), "29.5");

        // Search for edited value -> row #80 matches!
        store.set_search("29.5".into());
        assert!(
            store
                .filtered_indices()
                .iter()
                .any(|&idx| store.stable_row_id_at(idx) == Some(80))
        );

        // Managed batch snapshot contains the edited value & exact stable_row_ids
        let snap_dir = std::env::temp_dir().join(format!("esur-store-test-{}", std::process::id()));
        let snap = store
            .prepare_managed_batch_snapshot(&snap_dir, true)
            .unwrap();
        assert!(snap.temporary);
        assert!(snap.stable_row_ids.contains(&80));
        let reloaded =
            load_csv_file(&snap.csv_path, &CsvLoadOptions::default(), None, |_, _| {}).unwrap();
        let pos_in_snap = snap
            .stable_row_ids
            .iter()
            .position(|&rid| rid == 80)
            .unwrap();
        assert_eq!(reloaded.cell_string(pos_in_snap, 3), "29.5");

        // Undo reverts edit AND clears dirty flag cleanly
        assert!(store.undo().is_some());
        assert!(!store.is_dirty());
        assert!(store.can_redo());

        // Redo restores edit and dirty state
        assert!(store.redo().is_some());
        assert!(store.is_dirty());

        // Save As clears dirty flag and writes edited CSV
        let out_csv = snap_dir.join("saved.csv");
        let saved_rows = store.save_as_csv(&out_csv, false).unwrap();
        assert_eq!(saved_rows, 200);
        assert!(!store.is_dirty());

        let _ = std::fs::remove_dir_all(&snap_dir);
    }
}
