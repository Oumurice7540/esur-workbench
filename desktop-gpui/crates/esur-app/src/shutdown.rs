//! Global Application Shutdown Coordinator (Phase 4 P0-2).
//!
//! Intercepts ALL exit paths BEFORE the OS window is destroyed:
//! - Window titlebar X button / `WM_CLOSE`
//! - `Alt+F4` / `Ctrl+Q`
//! - File menu -> 離開
//! - Closing the last window
//!
//! Guarantees:
//! - Never drops unsaved dataset edits, manual form edits, flow documents, threshold calibration,
//!   or unsaved trained models silently.
//! - Prevents duplicate prompts on rapid repeated X clicks (`shutdown_prompt_open`).
//! - Cancel leaves worker, dataset, flow, and running jobs 100% untouched.
//! - Save failure (or user cancelling Save As dialog) aborts shutdown cleanly.
//! - Saves ALL selected dirty items (e.g. BOTH dataset AND flow) before exiting.
//! - Only performs final Worker shutdown & temp session cleanup AFTER exit is confirmed.

use crate::state::{ActiveModal, WorkbenchApp};
use esur_core::ToastLevel;
use gpui::{Context, Window};

#[derive(Clone, Debug)]
pub struct ShutdownDirtyReport {
    pub dirty_items: Vec<String>,
    pub active_jobs: Vec<String>,
    pub has_dirty_dataset: bool,
    pub has_dirty_flow: bool,
}

impl ShutdownDirtyReport {
    pub fn requires_confirmation(&self) -> bool {
        !self.dirty_items.is_empty() || !self.active_jobs.is_empty()
    }
}

impl WorkbenchApp {
    pub fn collect_shutdown_report(&self, cx: &Context<Self>) -> ShutdownDirtyReport {
        let mut dirty_items = Vec::new();
        let has_dirty_dataset = self.has_unsaved_dataset();
        let has_dirty_flow = self.has_unsaved_flow(cx);

        if let Some(ds) = &self.dataset
            && ds.is_dirty()
        {
            dirty_items.push(format!(
                "資料表「{}」有 {} 筆未儲存儲存格或欄位映射修改",
                ds.source.label,
                ds.edited_cell_count()
            ));
        }
        if has_dirty_flow {
            let fc = self.flow_canvas.read(cx);
            dirty_items.push(format!(
                "流程編輯器「{}」有未儲存修改（共 {} 個節點）",
                fc.document.name,
                fc.draft.nodes.len()
            ));
        }
        if self.cal_dirty {
            dirty_items.push(format!(
                "門檻最佳化有尚未另存的新門檻調整（{:.3}）",
                self.threshold_value
            ));
        }
        if self.manual_dirty {
            dirty_items.push("手動預測表單有尚未預測或保存的欄位輸入".into());
        }
        if self.manual_train.train_f1.is_some() && self.manual_train.saved_model_id.is_none() {
            dirty_items.push("手動訓練已完成模型評估但尚未儲存至本機模型目錄".into());
        }

        let mut active_jobs = self.tasks.active_shutdown_blockers();
        if self.predict_busy && active_jobs.is_empty() {
            active_jobs.push("單筆模型推論正在執行中".into());
        }
        if self.batch_busy && !active_jobs.iter().any(|s| s.contains("批次")) {
            active_jobs.push("批次模型推論正在執行中".into());
        }
        if self.train_busy && !active_jobs.iter().any(|s| s.contains("訓練")) {
            active_jobs.push("模型訓練工作正在執行中".into());
        }

        ShutdownDirtyReport {
            dirty_items,
            active_jobs,
            has_dirty_dataset,
            has_dirty_flow,
        }
    }

    /// Invoked synchronously by GPUI's `Window::on_window_should_close` (X button, Alt+F4, WM_CLOSE).
    /// Returns `true` ONLY when safe/confirmed to close; returns `false` to veto window destruction
    /// and show the ShutdownGuard modal instead.
    pub fn handle_window_should_close(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.shutdown_confirmed {
            self.finalize_clean_shutdown();
            return true;
        }

        // Prevent duplicate dialogs on rapid repeated X clicks or WM_CLOSE events!
        if self.shutdown_prompt_open {
            cx.notify();
            return false;
        }

        let report = self.collect_shutdown_report(cx);
        if !report.requires_confirmation() {
            self.shutdown_confirmed = true;
            self.finalize_clean_shutdown();
            return true;
        }

        self.shutdown_prompt_open = true;
        self.active_modal = Some(ActiveModal::ShutdownGuard {
            dirty_items: report.dirty_items,
            active_jobs: report.active_jobs,
            has_dirty_dataset: report.has_dirty_dataset,
            has_dirty_flow: report.has_dirty_flow,
            save_dataset: report.has_dirty_dataset,
            save_flow: report.has_dirty_flow,
        });
        cx.notify();
        false
    }

    /// Invoked from menu ("檔案 → 離開") or `Ctrl+Q`.
    pub fn request_application_exit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.handle_window_should_close(window, cx) {
            window.remove_window();
            cx.quit();
        }
    }

    /// User clicked "取消離開" — leaves worker, dataset, flow, and active jobs completely intact.
    pub fn cancel_shutdown_prompt(&mut self, cx: &mut Context<Self>) {
        self.shutdown_prompt_open = false;
        if matches!(self.active_modal, Some(ActiveModal::ShutdownGuard { .. })) {
            self.active_modal = None;
        }
        cx.notify();
    }

    /// User clicked "儲存並離開" (saves ALL selected dirty items; aborts exit if ANY save fails!).
    pub fn confirm_shutdown_save_and_exit(
        &mut self,
        save_dataset: bool,
        save_flow: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // 1. Save dataset first if selected & dirty
        if save_dataset && self.has_unsaved_dataset() && !self.save_dataset_as_csv(cx) {
            // Save failed or cancelled -> ABORT exit, preserve everything!
            self.push_toast(
                ToastLevel::Warning,
                "已取消離開程式",
                "資料集尚未完成儲存，為保護資料已阻止關閉視窗。",
            );
            cx.notify();
            return;
        }

        // 2. Save flow document atomically if selected & dirty
        if save_flow && self.has_unsaved_flow(cx) && !self.save_flow_document(false, cx) {
            // Save failed -> ABORT exit, preserve edits & dirty state!
            self.push_toast(
                ToastLevel::Error,
                "流程儲存失敗，已阻止離開",
                "為避免遺失流程編輯內容，程式保持開啟。",
            );
            cx.notify();
            return;
        }

        // 3. All selected saves succeeded! Now safely terminate background work and exit.
        self.confirm_shutdown_discard_and_exit(window, cx);
    }

    /// User explicitly chose "放棄變更並離開" or "取消工作並離開" (or all saves succeeded above).
    pub fn confirm_shutdown_discard_and_exit(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.shutdown_prompt_open = false;
        self.active_modal = None;
        self.shutdown_confirmed = true;
        self.finalize_clean_shutdown();
        window.remove_window();
        cx.quit();
    }

    /// Runs ONLY after exit is definitively confirmed!
    /// Never called on cancelled close!
    pub fn finalize_clean_shutdown(&mut self) {
        self.tasks.cancel_all();
        // Clean transient crash-recovery file on clean user-approved shutdown
        // (NEVER touches any User Saved Document in `flows/documents/`!).
        let _ = self.flow_store.clear_recovery_snapshot();
        // Persist latest settings safely
        self.settings.sanitize();
        let _ = self.settings.save_atomic(&self.paths.settings_file);
        // Cleanly shut down Python Worker & managed session snapshots (0 orphan Python)
        let _ = self.worker.shutdown();
        esur_platform::job::terminate_all_jobs();
        let snap_dir = self.paths.sessions_dir.join("batch-snapshots");
        if snap_dir.is_dir() {
            let _ = std::fs::remove_dir_all(&snap_dir);
        }
    }
}
