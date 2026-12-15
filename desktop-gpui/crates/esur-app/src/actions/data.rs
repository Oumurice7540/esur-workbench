//! Unified `DatasetStore` actions (Phase 4 P0-4 & P0-5):
//! CSV/XLSX/synthetic load, copy-on-write cell editing by StableRowId, Undo/Redo,
//! Save / Save As, Discard unsaved edits, filtered CSV export, and unified backend
//! `PredictionEligibility` re-verification whenever the dataset changes!

use crate::state::{PendingProtectedAction, WorkbenchApp};
use esur_core::{
    GOLDEN_SEED, StructuredTaskError, TaskCompletionDisposition, TaskContextCheck, TaskKind,
    ToastLevel,
};
use esur_data::{
    CsvLoadOptions, DatasetSourceKind, DatasetStore, generate_dirty_synthetic_table,
    generate_synthetic_table, load_csv_file, load_xlsx_file,
};
use esur_platform::dialogs::{FileFilter, pick_open_file, pick_save_file};
use gpui::{AppContext, Context, ScrollStrategy};
use std::path::PathBuf;

impl WorkbenchApp {
    pub fn pick_and_import_data_file(&mut self, cx: &mut Context<Self>) {
        let Some(path) = pick_open_file(
            "選擇 CSV 或 Excel 資料檔",
            &[FileFilter {
                label: "表格資料 (*.csv;*.xlsx)",
                pattern: "*.csv;*.xlsx",
            }],
        ) else {
            return;
        };
        self.load_data_file_path(path, cx);
    }

    pub fn load_data_file_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.request_protected_action(PendingProtectedAction::LoadNewDataset(path), cx);
    }

    pub fn load_data_file_path_unchecked(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let handle = self.tasks.start_task(
            TaskKind::DatasetLoad,
            "正在背景載入資料檔…",
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        let p_clone = path.clone();
        cx.notify();

        let task = cx.background_spawn(async move {
            let is_xlsx = p_clone
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("xlsx"));
            let table = if is_xlsx {
                load_xlsx_file(&p_clone, None, |_, _| {})?
            } else {
                load_csv_file(&p_clone, &CsvLoadOptions::default(), None, |_, _| {})?
            };
            let kind = if is_xlsx {
                DatasetSourceKind::FileXlsx
            } else {
                DatasetSourceKind::FileCsv
            };
            Ok::<_, String>((table, p_clone, kind))
        });

        cx.spawn(async move |this, cx| {
            let res = task.await;
            let _ = this.update(cx, |app, cx| {
                let err_obj = res
                    .as_ref()
                    .err()
                    .map(|e| StructuredTaskError::new("DATASET_LOAD_ERR", e.clone(), true));
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::NONE,
                    err_obj,
                    false,
                );
                app.sync_busy_from_tasks();
                app.worker_status = app.worker.status();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                match res {
                    Ok((table, loaded_path, kind)) => {
                        let rc = table.row_count();
                        let cc = table.col_count();
                        let label = table.source_label.clone();
                        let mut store = DatasetStore::from_table(table, Some(loaded_path), kind);
                        let existing_q = app.table_search_input.read(cx).text().to_owned();
                        if !existing_q.is_empty() {
                            store.set_search(existing_q);
                        }
                        // Invalidate any in-flight predictions tied to the previous dataset!
                        app.tasks.invalidate_kind(TaskKind::BatchPredict);
                        app.tasks.invalidate_kind(TaskKind::EligibilityCheck);
                        app.dataset = Some(store);
                        app.table_edit_col = 0;
                        app.batch_result = None;
                        app.batch_eligibility = None;
                        app.single_result = None;
                        app.table_scroll.scroll_to_item(0, ScrollStrategy::Top);
                        app.sync_busy_from_tasks();

                        app.push_toast(
                            ToastLevel::Success,
                            "資料載入完成",
                            format!("{label}（{rc} 列 × {cc} 欄），正在驗證模型相容性…"),
                        );
                        // Run unified authoritative backend eligibility check (P0-4)!
                        app.refresh_batch_eligibility(cx);
                    }
                    Err(e) => {
                        app.push_toast(ToastLevel::Error, "資料載入失敗", e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn load_synthetic_table_rows(&mut self, rows: usize, dirty: bool, cx: &mut Context<Self>) {
        let handle = self.tasks.start_task(
            TaskKind::DatasetLoad,
            format!("正在產生 {rows} 列人工示範資料…"),
            self.current_task_context(),
        );
        self.sync_busy_from_tasks();
        cx.notify();
        let task = cx.background_spawn(async move {
            if dirty {
                generate_dirty_synthetic_table(rows)
            } else {
                generate_synthetic_table(rows, GOLDEN_SEED)
            }
        });
        cx.spawn(async move |this, cx| {
            let table = task.await;
            let _ = this.update(cx, |app, cx| {
                let disp = app.tasks.finish_task(
                    handle.task_id,
                    &app.current_task_context(),
                    TaskContextCheck::NONE,
                    None,
                    false,
                );
                app.sync_busy_from_tasks();
                if disp != TaskCompletionDisposition::Accept {
                    cx.notify();
                    return;
                }
                let kind = if rows >= 10_000 {
                    DatasetSourceKind::SyntheticBenchmark
                } else {
                    DatasetSourceKind::SyntheticSample
                };
                let mut store = DatasetStore::from_table(table, None, kind);
                let q = app.table_search_input.read(cx).text().to_owned();
                if !q.is_empty() {
                    store.set_search(q);
                }
                app.tasks.invalidate_kind(TaskKind::BatchPredict);
                app.tasks.invalidate_kind(TaskKind::EligibilityCheck);
                app.dataset = Some(store);
                app.table_edit_col = 0;
                app.batch_result = None;
                app.batch_eligibility = None;
                app.table_scroll.scroll_to_item(0, ScrollStrategy::Top);
                app.sync_busy_from_tasks();
                app.refresh_batch_eligibility(cx);
                cx.notify();
            });
        })
        .detach();
    }

    pub fn select_dataset_row_and_sync_editor(
        &mut self,
        stable_row_id: u64,
        cx: &mut Context<Self>,
    ) {
        let edit_col = self.table_edit_col;
        if let Some(ds) = self.dataset.as_mut()
            && ds.select_stable_row(Some(stable_row_id))
        {
            let col = edit_col.min(ds.col_count().saturating_sub(1));
            let cur = ds
                .cell_string_by_stable_id(stable_row_id, col)
                .unwrap_or_default();
            self.table_edit_input
                .update(cx, |inp, cx| inp.set_text(cur, cx));
        }
        cx.notify();
    }

    pub fn select_dataset_edit_column(&mut self, col_idx: usize, cx: &mut Context<Self>) {
        if let Some(ds) = &self.dataset
            && col_idx < ds.col_count()
        {
            self.table_edit_col = col_idx;
            if let Some(rid) = ds.selected_stable_row_id() {
                let cur = ds
                    .cell_string_by_stable_id(rid, col_idx)
                    .unwrap_or_default();
                self.table_edit_input
                    .update(cx, |inp, cx| inp.set_text(cur, cx));
            }
        }
        cx.notify();
    }

    pub fn apply_selected_cell_edit(&mut self, new_value: String, cx: &mut Context<Self>) {
        let col_idx = self.table_edit_col;
        let Some(ds) = self.dataset.as_mut() else {
            return;
        };
        let Some(rid) = ds.selected_stable_row_id() else {
            self.push_toast(
                ToastLevel::Warning,
                "尚未選取資料列",
                "請先點選一筆資料列再修改儲存格。",
            );
            return;
        };
        let col_name = ds
            .headers()
            .get(col_idx)
            .cloned()
            .unwrap_or_else(|| format!("欄位 {}", col_idx + 1));
        let edit_res = ds
            .edit_cell_by_stable_id(rid, col_idx, new_value)
            .map(|changed| (changed, ds.revision));
        match edit_res {
            Ok((true, rev)) => {
                // Invalidate in-flight & displayed predictions bound to earlier dataset revision!
                self.tasks.invalidate_kind(TaskKind::SinglePredict);
                self.tasks.invalidate_kind(TaskKind::BatchPredict);
                self.single_result = None;
                self.batch_result = None;
                self.sync_busy_from_tasks();
                self.push_toast(
                    ToastLevel::Success,
                    "已更新儲存格（Copy-on-Write）",
                    format!(
                        "資料列 #{rid} · {col_name} 已修改（版本 rev {rev}），下次單筆或批次預測將自動使用最新數值。"
                    ),
                );
            }
            Ok((false, _)) => {}
            Err(e) => {
                self.push_toast(ToastLevel::Error, "修改儲存格失敗", e);
            }
        }
        cx.notify();
    }

    pub fn undo_dataset_edit(&mut self, cx: &mut Context<Self>) {
        let undone = self.dataset.as_mut().and_then(|ds| {
            let op = ds.undo()?;
            let cur = ds
                .cell_string_by_stable_id(op.stable_row_id, self.table_edit_col)
                .unwrap_or_default();
            Some((op.stable_row_id, ds.revision, cur))
        });
        if let Some((rid, rev, cur)) = undone {
            self.tasks.invalidate_kind(TaskKind::SinglePredict);
            self.tasks.invalidate_kind(TaskKind::BatchPredict);
            self.single_result = None;
            self.batch_result = None;
            self.sync_busy_from_tasks();
            self.table_edit_input
                .update(cx, |inp, cx| inp.set_text(cur, cx));
            self.push_toast(
                ToastLevel::Info,
                "已復原儲存格修改",
                format!("資料列 #{rid} 已還原（rev {rev}）。"),
            );
        }
        cx.notify();
    }

    pub fn redo_dataset_edit(&mut self, cx: &mut Context<Self>) {
        let redone = self.dataset.as_mut().and_then(|ds| {
            let op = ds.redo()?;
            let cur = ds
                .cell_string_by_stable_id(op.stable_row_id, self.table_edit_col)
                .unwrap_or_default();
            Some((op.stable_row_id, ds.revision, cur))
        });
        if let Some((rid, rev, cur)) = redone {
            self.tasks.invalidate_kind(TaskKind::SinglePredict);
            self.tasks.invalidate_kind(TaskKind::BatchPredict);
            self.single_result = None;
            self.batch_result = None;
            self.sync_busy_from_tasks();
            self.table_edit_input
                .update(cx, |inp, cx| inp.set_text(cur, cx));
            self.push_toast(
                ToastLevel::Info,
                "已重做儲存格修改",
                format!("資料列 #{rid} 已套用修改（rev {rev}）。"),
            );
        }
        cx.notify();
    }

    pub fn discard_dataset_edits(&mut self, cx: &mut Context<Self>) {
        if let Some(ds) = self.dataset.as_mut() {
            ds.discard_unsaved_changes();
            self.tasks.invalidate_kind(TaskKind::SinglePredict);
            self.tasks.invalidate_kind(TaskKind::BatchPredict);
            self.single_result = None;
            self.batch_result = None;
            self.sync_busy_from_tasks();
            self.push_toast(
                ToastLevel::Info,
                "已放棄未儲存修改",
                "所有儲存格已還原至上次儲存狀態。",
            );
        }
        cx.notify();
    }

    /// Safe Save As (NEVER silently overwrites original file without user selecting destination).
    pub fn save_dataset_as_csv(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(ds) = self.dataset.as_mut() else {
            return false;
        };
        let suggested = format!(
            "{}_edited.csv",
            ds.source
                .label
                .trim_end_matches(".csv")
                .trim_end_matches(".xlsx")
        );
        let Some(dest) = pick_save_file(
            "另存修改後的資料集 CSV",
            &suggested,
            &[FileFilter {
                label: "CSV 檔案 (*.csv)",
                pattern: "*.csv",
            }],
        ) else {
            return false;
        };
        match ds.save_as_csv(&dest, false) {
            Ok(n) => {
                self.push_toast(
                    ToastLevel::Success,
                    "已儲存資料集",
                    format!("已儲存 {n} 列（含全部修改內容）至 {}。", dest.display()),
                );
                cx.notify();
                true
            }
            Err(e) => {
                self.push_toast(ToastLevel::Error, "儲存資料集失敗", e);
                cx.notify();
                false
            }
        }
    }

    pub fn export_current_table_csv(&mut self, cx: &mut Context<Self>) {
        let Some(ds) = self.dataset.as_mut() else {
            return;
        };
        let Some(dest) = pick_save_file(
            "匯出目前篩選結果為 CSV",
            "esur_filtered_export.csv",
            &[FileFilter {
                label: "CSV 檔案 (*.csv)",
                pattern: "*.csv",
            }],
        ) else {
            return;
        };
        match ds.save_as_csv(&dest, true) {
            Ok(n) => self.push_toast(
                ToastLevel::Success,
                "CSV 匯出完成",
                format!("已匯出 {n} 列（含最新儲存格修改與正確欄位順序）。"),
            ),
            Err(e) => self.push_toast(ToastLevel::Error, "CSV 匯出失敗", e),
        }
        cx.notify();
    }
}
